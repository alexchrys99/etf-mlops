import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import yaml
import mlflow
import mlflow.pytorch

# --- SYSTEM PATH FIX ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models import ETFPredictor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load_config():
    with open(os.path.join(BASE_DIR, "config.yaml"), "r") as f:
        return yaml.safe_load(f)

config = load_config()

EXPERIMENTS = {
    "Model_A_Light": {"fusion_layers": 2, "fusion_dim": 128, "epochs": 5, "lr": 0.001, "dropout": 0.2},
    "Model_B_Deep": {"fusion_layers": 6, "fusion_dim": 256, "epochs": 5, "lr": 0.0005, "dropout": 0.3}
}

def load_and_align_data(ticker):
    price_path = os.path.join(BASE_DIR, "data", "historical", "prices.csv")
    try:
        df_price = pd.read_csv(price_path, header=[0, 1], index_col=0, parse_dates=True)
        if isinstance(df_price.columns, pd.MultiIndex):
            df_price.columns = ['_'.join(col).strip() for col in df_price.columns.values]
        possible_cols = [c for c in df_price.columns if ticker in c and 'Close' in c]
        if not possible_cols: possible_cols = [c for c in df_price.columns if c == ticker]
        series = df_price[possible_cols[0]]
    except:
        series = pd.read_csv(price_path, index_col=0, parse_dates=True)['Close']

    series = series.pct_change().dropna() 
    
    emb_path = os.path.join(BASE_DIR, "data", "historical", "daily_embeddings.parquet")
    df_emb = pd.read_parquet(emb_path)
    
    if 'DATE' in df_emb.columns:
        df_emb['DATE'] = pd.to_datetime(df_emb['DATE'])
        df_emb = df_emb.set_index('DATE')
    df_emb.index = pd.to_datetime(df_emb.index)
    df_emb = df_emb.sort_index()

    if series.index.tz is not None: series.index = series.index.tz_localize(None)
    if df_emb.index.tz is not None: df_emb.index = df_emb.index.tz_localize(None)

    common_idx = series.index.intersection(df_emb.index)
    aligned_price = series.loc[common_idx]
    aligned_emb = df_emb.loc[common_idx]
    
    X_text, X_price, Y = [], [], []
    WINDOW = config['data']['window_days']
    price_vals = aligned_price.values
    emb_vals = aligned_emb.values
    
    for i in range(len(price_vals) - WINDOW):
        X_text.append(emb_vals[i : i+WINDOW])
        X_price.append(price_vals[i : i+WINDOW])
        Y.append(price_vals[i+WINDOW])
        
    return np.array(X_text), np.array(X_price), np.array(Y)

def train_experiment(ticker, exp_name, params):
    print(f"\n🧪 {ticker} | MLflow Experiment: {exp_name}")
    X_txt, X_prc, Y = load_and_align_data(ticker)
    
    split_idx = int(len(X_txt) * 0.85)
    train_data = TensorDataset(torch.FloatTensor(X_txt[:split_idx]), torch.FloatTensor(X_prc[:split_idx]).unsqueeze(-1), torch.FloatTensor(Y[:split_idx]))
    val_data = TensorDataset(torch.FloatTensor(X_txt[split_idx:]), torch.FloatTensor(X_prc[split_idx:]).unsqueeze(-1), torch.FloatTensor(Y[split_idx:]))
    
    train_loader = DataLoader(train_data, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=config['training']['batch_size'])
    
    device = torch.device("cpu")
    model = ETFPredictor(d_model=768, n_head=4, num_layers=params['fusion_layers'], fusion_dim=params['fusion_dim'], dropout=params['dropout']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=params['lr'])
    criterion = nn.MSELoss()
    
    # --- MLFLOW TRACKING STARTS HERE ---
    mlflow.set_experiment(f"ETF_Forecast_{ticker}")
    with mlflow.start_run(run_name=exp_name):
        mlflow.log_params(params) # Log hyperparams
        
        for epoch in range(params['epochs']):
            model.train()
            for txt, prc, y in train_loader:
                optimizer.zero_grad()
                pred = model(txt, prc)
                loss = criterion(pred.view(-1), y.view(-1))
                loss.backward()
                optimizer.step()
            
            model.eval()
            val_losses = []
            with torch.no_grad():
                for txt, prc, y in val_loader:
                    pred = model(txt, prc)
                    val_losses.append(criterion(pred.view(-1), y.view(-1)).item())
            
            avg_val = np.mean(val_losses)
            mlflow.log_metric("val_loss", avg_val, step=epoch) # Log metrics per epoch
            print(f"   Ep {epoch+1} | Val Loss: {avg_val:.6f}")

        # Save model to MLflow
        mlflow.pytorch.log_model(model, "pytorch_model")
        
if __name__ == "__main__":
    for ticker in config['etfs']:
        for exp_name, params in EXPERIMENTS.items():
            train_experiment(ticker, exp_name, params)
    print("\n✅ Training Complete. Models logged to MLflow!")
