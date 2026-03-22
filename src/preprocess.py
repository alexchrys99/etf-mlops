import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import os
import yaml
from tqdm import tqdm
import numpy as np

# 1. Setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load_config():
    with open(os.path.join(BASE_DIR, "config.yaml"), "r") as f:
        return yaml.safe_load(f)

config = load_config()

# 2. Load FinBERT
print("--- 🧠 Loading FinBERT Model ---")
tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
model = AutoModel.from_pretrained("yiyanghkust/finbert-tone")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- ⚙️ Running on: {device} ---")
model.to(device)
model.eval()

def process_news_embeddings():
    input_path = os.path.join(BASE_DIR, "data", "historical", "news_filtered.csv")
    save_folder = os.path.join(BASE_DIR, "data", "historical", "embeddings_chunks")
    os.makedirs(save_folder, exist_ok=True)
    
    print(f"--- 📖 Reading 15GB file in small chunks... ---")
    
    # --- PHASE 1: ROBUST SAMPLING (RAM Safe) ---
    chunk_size = 100000 
    sampled_dfs = []
    SAMPLES_PER_DAY = 50
    
    with pd.read_csv(input_path, chunksize=chunk_size, low_memory=False) as reader:
        for i, chunk in enumerate(reader):
            print(f"Sampling raw chunk {i}...", end="\r")
            
            # 1. Basic cleaning
            if 'THEMES' not in chunk.columns or 'DATE' not in chunk.columns:
                continue
            chunk = chunk.dropna(subset=['THEMES'])
            
            # 2. THE "NUCLEAR" FIX: Shuffle + Head
            # Instead of groupby().apply() which messes up indexes, we:
            # A. Shuffle the whole chunk randomly
            chunk = chunk.sample(frac=1, random_state=42)
            
            # B. Group by DATE and take the top 50 rows
            # This preserves the DataFrame structure perfectly (DATE stays a column)
            chunk_sample = chunk.groupby('DATE', as_index=False).head(SAMPLES_PER_DAY)
            
            # C. Keep only what we need
            chunk_sample = chunk_sample[['DATE', 'THEMES']]
            sampled_dfs.append(chunk_sample)

    print("\n--- 🧩 Combining samples... ---")
    df_sampled = pd.concat(sampled_dfs)
    
    print("--- ✂️ Final deduplication... ---")
    # Same trick: Shuffle and take top 50 again to ensure exact limit per day
    df_sampled = df_sampled.sample(frac=1, random_state=42)
    df_sampled = df_sampled.groupby('DATE', as_index=False).head(SAMPLES_PER_DAY)
    
    # Sort for neatness
    df_sampled = df_sampled.sort_values('DATE').reset_index(drop=True)
    
    print(f"✅ Final Dataset Size: {len(df_sampled)} articles.")

    # --- PHASE 2: INFERENCE ---
    print(f"--- 🚀 Starting FinBERT Inference ---")
    
    inf_chunk_size = 5000 
    total_chunks = (len(df_sampled) // inf_chunk_size) + 1
    
    text_inputs = ("Themes: " + df_sampled['THEMES'].astype(str).str.slice(0, 256)).tolist()
    dates = df_sampled['DATE'].values

    for i in range(total_chunks):
        start_idx = i * inf_chunk_size
        end_idx = min((i + 1) * inf_chunk_size, len(df_sampled))
        
        if start_idx >= end_idx: break

        chunk_file = os.path.join(save_folder, f"chunk_{i}.parquet")
        if os.path.exists(chunk_file):
            print(f"Skipping chunk {i} (already done)...")
            continue

        batch_texts = text_inputs[start_idx:end_idx]
        batch_dates = dates[start_idx:end_idx]
        
        embeddings = []
        batch_size = 32
        
        for j in tqdm(range(0, len(batch_texts), batch_size), desc=f"Chunk {i+1}/{total_chunks}"):
            sub_batch = batch_texts[j : j + batch_size]
            with torch.no_grad():
                inputs = tokenizer(sub_batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = model(**inputs)
                batch_embeds = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeds)
        
        if embeddings:
            final_embeddings = np.vstack(embeddings)
            result_df = pd.DataFrame(final_embeddings)
            result_df['DATE'] = batch_dates
            result_df.columns = result_df.columns.astype(str)
            result_df.to_parquet(chunk_file)

    print("\n✅ All processing complete!")

if __name__ == "__main__":
    process_news_embeddings()