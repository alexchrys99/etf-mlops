import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
import yaml
import numpy as np
from dataset import ETFDataset
from models import NewsAggregator, FusionTransformer

# Setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(BASE_DIR, "config.yaml")
with open(config_path, "r") as f:
    config = yaml.safe_load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_ensemble(ticker, num_models=3):
    print(f"\n--- 🔮 Evaluating Ensemble (3 Models) for {ticker} ---")
    
    dataset = ETFDataset(ticker=ticker)
    if len(dataset) == 0:
        print("No data found.")
        return

    # Use the last 100 days for visualization/test
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    model_dir = os.path.join(BASE_DIR, "models", "ensemble")
    
    # Store predictions from all models
    all_model_preds = []
    actuals = []
    
    # 1. Loop through each model in the ensemble
    for i in range(1, num_models + 1):
        # Load Model
        news_agg = NewsAggregator(input_dim=768, hidden_dim=256).to(device)
        fusion_model = FusionTransformer(news_dim=256, price_features=4).to(device)
        
        agg_path = os.path.join(model_dir, f"news_agg_{ticker}_{i}.pth")
        fusion_path = os.path.join(model_dir, f"fusion_{ticker}_{i}.pth")
        
        if not os.path.exists(agg_path):
            print(f"Skipping model {i} (files missing)")
            continue
            
        news_agg.load_state_dict(torch.load(agg_path, map_location=device))
        fusion_model.load_state_dict(torch.load(fusion_path, map_location=device))
        
        news_agg.eval()
        fusion_model.eval()
        
        model_preds = []
        model_actuals = []
        
        with torch.no_grad():
            for batch in loader:
                news_input = batch['news'].to(device)
                price_input = batch['prices'].to(device)
                target = batch['target'].to(device)
                
                bs, sl, na, ed = news_input.shape
                flat_news = news_input.view(-1, na, ed)
                daily_vectors = news_agg(flat_news)
                daily_vectors_seq = daily_vectors.view(bs, sl, -1)
                
                pred = fusion_model(daily_vectors_seq, price_input).squeeze()
                model_preds.extend(pred.cpu().numpy())
                
                if i == 1: # Only collect actuals once
                    model_actuals.extend(target.cpu().numpy())
        
        all_model_preds.append(np.array(model_preds))
        if i == 1:
            actuals = np.array(model_actuals)

    # 2. Average the predictions (The "Ensemble" Step)
    if not all_model_preds:
        return

    avg_preds = np.mean(all_model_preds, axis=0)
    
    # 3. Calculate Accuracy
    correct_direction = np.sign(avg_preds) == np.sign(actuals)
    accuracy = np.mean(correct_direction) * 100
    print(f"📊 {ticker} Ensemble Accuracy: {accuracy:.2f}%")
    
    # 4. Plot
    plt.figure(figsize=(12, 6))
    plt.plot(actuals[:100], label="Actual Market Move", color='black', alpha=0.5, linewidth=1.5)
    
    # Plot individual models faintly
    for idx, p in enumerate(all_model_preds):
        plt.plot(p[:100], alpha=0.2, linestyle='--', label=f"Model {idx+1}")
        
    # Plot the ensemble average strongly
    plt.plot(avg_preds[:100], label="Ensemble Consensus", color='orange', linewidth=2.5)
    
    plt.axhline(0, color='gray', linewidth=0.5, linestyle='--')
    plt.legend()
    plt.title(f"{ticker}: Ensemble AI vs Reality (Acc: {accuracy:.1f}%)")
    plt.xlabel("Time Steps")
    plt.ylabel("Normalized Return")
    
    save_path = os.path.join(BASE_DIR, f"chart_{ticker}_ensemble.png")
    plt.savefig(save_path)
    print(f"📈 Chart saved to: {save_path}")

if __name__ == "__main__":
    for t in ["XDWT.DE", "IWDA.AS"]:
        evaluate_ensemble(t)