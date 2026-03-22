import sys
import os

# --- 1. SYSTEM PATH FIX (The Critical Line) ---
# This adds the main project folder to Python's visible list
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import pandas as pd
import numpy as np
import yaml
from src.models import ETFPredictor

# 2. Setup & Config
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load_config():
    with open(os.path.join(BASE_DIR, "config.yaml"), "r") as f:
        return yaml.safe_load(f)

config = load_config()

# 3. Define the Experts (Must match train.py exactly)
EXPERIMENTS = {
    "Model_A_Light":        {"fusion_layers": 2, "fusion_dim": 128, "dropout": 0.2},
    "Model_B_Deep":         {"fusion_layers": 6, "fusion_dim": 256, "dropout": 0.3},
    "Model_C_Wide":         {"fusion_layers": 4, "fusion_dim": 512, "dropout": 0.3},
    "Model_D_Robust":       {"fusion_layers": 4, "fusion_dim": 128, "dropout": 0.5},
    "Model_E_Experimental": {"fusion_layers": 8, "fusion_dim": 64,  "dropout": 0.2}
}

# 4. Data Helper (Get ONLY the latest window)
def get_latest_data(ticker):
    print(f"--- 📊 Fetching latest context for {ticker} ---")
    
    # Load Price
    price_path = os.path.join(BASE_DIR, "data", "historical", "prices.csv")
    try:
        df_price = pd.read_csv(price_path, header=[0, 1], index_col=0, parse_dates=True)
        if isinstance(df_price.columns, pd.MultiIndex):
            df_price.columns = ['_'.join(col).strip() for col in df_price.columns.values]
        
        # Find close col
        col = [c for c in df_price.columns if ticker in c and 'Close' in c]
        if not col: col = [c for c in df_price.columns if c == ticker]
        series = df_price[col[0]].pct_change().dropna()
    except:
        # Fallback
        series = pd.read_csv(price_path, index_col=0, parse_dates=True)['Close'].pct_change().dropna()

    # Load News
    emb_path = os.path.join(BASE_DIR, "data", "historical", "daily_embeddings.parquet")
    df_emb = pd.read_parquet(emb_path)
    
    # Date Fixing
    if 'DATE' in df_emb.columns:
        df_emb['DATE'] = pd.to_datetime(df_emb['DATE'])
        df_emb = df_emb.set_index('DATE')
    if not isinstance(df_emb.index, pd.DatetimeIndex):
         df_emb.index = pd.to_datetime(df_emb.index)
    df_emb = df_emb.sort_index()

    # Timezone Strip (Crucial for merging)
    if series.index.tz is not None: series.index = series.index.tz_localize(None)
    if df_emb.index.tz is not None: df_emb.index = df_emb.index.tz_localize(None)

    # Align & Take Last 30 Days
    common_idx = series.index.intersection(df_emb.index)
    if len(common_idx) < 30:
        print("❌ Not enough data to predict.")
        return None, None, None

    # Get the VERY LAST 30 days available
    last_30_dates = common_idx[-30:]
    
    recent_price = series.loc[last_30_dates].values
    recent_emb = df_emb.loc[last_30_dates].values
    last_date = last_30_dates[-1]

    # Return as tensors (Batch size 1)
    return (
        torch.FloatTensor(recent_emb).unsqueeze(0),    # [1, 30, 768]
        torch.FloatTensor(recent_price).unsqueeze(0).unsqueeze(-1), # [1, 30, 1]
        last_date
    )

# 5. Prediction Engine
def predict_future():
    print(f"==================================================")
    print(f"🔮 AI HEDGE FUND: MONTHLY FORECAST (FEB 2026)")
    print(f"==================================================\n")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    for ticker in config['etfs']:
        print(f"Analyzing {ticker}...")
        
        # Get Data
        X_txt, X_prc, last_date = get_latest_data(ticker)
        if X_txt is None: continue
        
        print(f"   📅 Based on data ending: {last_date.date()}")
        X_txt, X_prc = X_txt.to(device), X_prc.to(device)
        
        # Collect Votes
        votes = []
        print(f"   🤖 Consulting 5 AI Models:")
        
        for name, params in EXPERIMENTS.items():
            # Load Model
            model = ETFPredictor(
                d_model=768, n_head=4, 
                num_layers=params['fusion_layers'], 
                fusion_dim=params['fusion_dim'],
                dropout=params['dropout']
            )
            model.to(device)
            
            # Load Weights
            weight_path = os.path.join(config['project']['save_dir'], f"{ticker}_{name}.pth")
            if os.path.exists(weight_path):
                model.load_state_dict(torch.load(weight_path, map_location=device))
                model.eval()
                
                # Predict
                with torch.no_grad():
                    pred_pct = model(X_txt, X_prc).item()
                
                # Convert to readable format
                direction = "🟢 BULL" if pred_pct > 0 else "🔴 BEAR"
                votes.append(pred_pct)
                print(f"      - {name:20s}: {direction} ({pred_pct*100:+.2f}%)")
            else:
                print(f"      - {name}: (Weight file missing)")

        # Consensus
        avg_vote = np.mean(votes)
        
        # Smart Thresholds
        if avg_vote > 0.005: 
            consensus = "STRONG BUY"
        elif avg_vote > 0: 
            consensus = "WEAK BUY"
        elif avg_vote > -0.005: 
            consensus = "WEAK SELL"
        else: 
            consensus = "STRONG SELL"
        
        print(f"\n   🎯 {ticker} CONSENSUS: {consensus}")
        print(f"   📈 Predicted Monthly Return: {avg_vote*100:+.2f}%")
        print("-" * 50 + "\n")

if __name__ == "__main__":
    predict_future()