import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
import os
import glob
import yaml

# Load Config Helper
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load_config():
    with open(os.path.join(BASE_DIR, "config.yaml"), "r") as f:
        return yaml.safe_load(f)

config = load_config()

class ETFDataset(Dataset):
    def __init__(self, ticker, mode='train'):
        self.ticker = ticker
        self.mode = mode
        self.window_days = config['data']['window_days']  # 30 days
        self.predict_horizon = 20 # ~1 month
        
        # 1. Load Prices
        self.prices = self.load_prices()
        
        # 2. Load News
        self.news_map = self.load_news_embeddings()
        
        # --- FIX: NORMALIZE DATES FOR ALIGNMENT ---
        # Ensure prices index is string 'YYYY-MM-DD'
        self.prices.index = self.prices.index.strftime('%Y-%m-%d')
        
        # Debugging: Print sample dates to verify matching works
        # print(f"DEBUG: Price Date Sample: {self.prices.index[0]}")
        # if self.news_map:
        #     print(f"DEBUG: News Date Sample: {list(self.news_map.keys())[0]}")
        
        # Find common dates
        price_dates = set(self.prices.index)
        news_dates = set(self.news_map.keys())
        self.valid_dates = sorted(list(price_dates & news_dates))
        
        # Filter prices to valid dates only
        self.prices = self.prices.loc[self.valid_dates]
        
        print(f"[{ticker}] Aligned Data: {len(self.valid_dates)} trading days found.")

    def load_prices(self):
        path = os.path.join(BASE_DIR, "data", "historical", "prices.csv")
        try:
            df = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
            df = df[self.ticker].copy() 
        except:
            df = pd.read_csv(path, index_col=0, parse_dates=True)

        if df.empty:
            raise ValueError(f"Price data for {self.ticker} is empty!")

        # Features
        df['Return'] = df['Close'].pct_change()
        df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
        df['Vol_20'] = df['Log_Return'].rolling(window=20).std()
        
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        df = df.dropna()
        
        # Normalize
        cols = ['Log_Return', 'Vol_20', 'RSI', 'Volume']
        for col in cols:
            if col in df.columns:
                df[col] = (df[col] - df[col].mean()) / (df[col].std() + 1e-6)
            
        features = df[['Log_Return', 'Vol_20', 'RSI', 'Volume']].fillna(0)
        return features

    def load_news_embeddings(self):
        # print("--- 📂 Loading News Vectors... ---")
        folder = os.path.join(BASE_DIR, "data", "historical", "embeddings_chunks")
        
        try:
            all_news = pd.read_parquet(folder)
        except Exception as e:
            print(f"Error loading parquet: {e}")
            return {}

        news_map = {}
        grouped = all_news.groupby('DATE')
        
        for date, group in grouped:
            # --- FIX: ROBUST DATE PARSING ---
            # GDELT usually gives integers like 20220105
            # We convert everything to standard 'YYYY-MM-DD'
            try:
                dt = pd.to_datetime(str(date), format='%Y%m%d', errors='coerce')
                # If that failed, try standard parser
                if pd.isnull(dt):
                    dt = pd.to_datetime(str(date), errors='coerce')
                
                if pd.isnull(dt):
                    continue # Skip bad dates
                    
                date_str = dt.strftime('%Y-%m-%d')
            except:
                continue

            # Extract Vectors
            vectors = group.drop(columns=['DATE']).values.astype(np.float32)
            
            fixed_size = np.zeros((50, 768), dtype=np.float32)
            count = min(len(vectors), 50)
            fixed_size[:count] = vectors[:count]
            
            news_map[date_str] = fixed_size
            
        return news_map

    def __len__(self):
        length = len(self.prices) - self.window_days - self.predict_horizon
        return max(0, length)

    def __getitem__(self, idx):
        start_idx = idx
        end_idx = idx + self.window_days
        target_idx = end_idx + self.predict_horizon
        
        window_dates = self.prices.index[start_idx:end_idx]
        
        # Price Tensor
        price_seq = self.prices.iloc[start_idx:end_idx].values.astype(np.float32)
        
        # News Tensor
        news_seq = []
        for d_str in window_dates:
            if d_str in self.news_map:
                news_seq.append(self.news_map[d_str])
            else:
                news_seq.append(np.zeros((50, 768), dtype=np.float32))
        
        news_seq = np.array(news_seq)
        
        # Target
        future_log_returns = self.prices['Log_Return'].iloc[end_idx:target_idx].values
        target_return = future_log_returns.sum()
        
        return {
            'news': torch.tensor(news_seq),
            'prices': torch.tensor(price_seq),
            'target': torch.tensor(target_return, dtype=torch.float32)
        }

if __name__ == "__main__":
    print("--- Testing Dataset ---")
    ds = ETFDataset(ticker="XDWT.DE")
    
    if len(ds) > 0:
        sample = ds[0]
        print("\n✅ Sample Shapes:")
        print(f"News: {sample['news'].shape} (Should be [30, 50, 768])")
        print(f"Prices: {sample['prices'].shape} (Should be [30, 4])")
        print(f"Target: {sample['target']} (Next month return)")
    else:
        print("\n⚠️ Still 0 aligned days. Debug info:")
        print("Check if your config.yaml 'historical_start' is before 2026.")