import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import os
import yaml
import numpy as np
from tqdm import tqdm

# Import your modules
from dataset import ETFDataset
from models import NewsAggregator, FusionTransformer

# 1. Setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load_config():
    with open(os.path.join(BASE_DIR, "config.yaml"), "r") as f:
        return yaml.safe_load(f)

config = load_config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- 🚀 Ensemble Training on: {device} ---")

def train_one_model(ticker, model_id, epochs=8):
    """Trains a single instance of the model."""
    print(f"\nTraining {ticker} | Model Version {model_id}...")
    
    # Load Data
    dataset = ETFDataset(ticker=ticker)
    if len(dataset) == 0:
        print(f"⚠️ Skipping {ticker}: No data found.")
        return

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_data, val_data = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_data, batch_size=config['training']['batch_size'], shuffle=True)
    
    # Initialize Models (Fresh random weights every time!)
    news_agg = NewsAggregator(input_dim=768, hidden_dim=256).to(device)
    fusion_model = FusionTransformer(news_dim=256, price_features=4).to(device)
    
    optimizer = optim.Adam(list(news_agg.parameters()) + list(fusion_model.parameters()), lr=1e-4)
    criterion = nn.MSELoss()

    # Training Loop
    for epoch in range(epochs):
        news_agg.train()
        fusion_model.train()
        total_loss = 0
        
        for batch in train_loader:
            news_input = batch['news'].to(device)
            price_input = batch['prices'].to(device)
            target = batch['target'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            bs, sl, na, ed = news_input.shape
            flat_news = news_input.view(-1, na, ed)
            daily_vectors = news_agg(flat_news)
            daily_vectors_seq = daily_vectors.view(bs, sl, -1)
            
            prediction = fusion_model(daily_vectors_seq, price_input).squeeze()
            loss = criterion(prediction, target)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Optional: Print loss every few epochs to keep log clean
        if (epoch+1) % 4 == 0:
            print(f"   Epoch {epoch+1}: Loss {total_loss / len(train_loader):.4f}")

    # Save this specific version
    save_dir = os.path.join(BASE_DIR, "models", "ensemble")
    os.makedirs(save_dir, exist_ok=True)
    
    torch.save(news_agg.state_dict(), os.path.join(save_dir, f"news_agg_{ticker}_{model_id}.pth"))
    torch.save(fusion_model.state_dict(), os.path.join(save_dir, f"fusion_{ticker}_{model_id}.pth"))
    print(f"✅ Saved Model {model_id} for {ticker}")

def run_ensemble_training():
    # 1. Define targets
    # We manually list them to ensure we process both
    etf_list = ["XDWT.DE", "IWDA.AS"] 
    num_models = 3  # How many models to train per ETF (The "Ensemble")
    
    for etf in etf_list:
        print(f"\n================================")
        print(f"   STARTING ENSEMBLE FOR {etf}")
        print(f"================================")
        
        for i in range(num_models):
            train_one_model(etf, model_id=i+1)

if __name__ == "__main__":
    run_ensemble_training()