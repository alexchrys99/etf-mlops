import yfinance as yf
import pandas as pd
import yaml
import os

# 1. Load Configuration
def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

config = load_config()

# 2. Function to Fetch Prices
def fetch_etf_prices(tickers, start_date, end_date=None):
    print(f"--- Fetching Price Data for: {tickers} ---")
    
    # Download data from Yahoo Finance
    data = yf.download(tickers, start=start_date, end=end_date, group_by='ticker')
    
    # Save raw data
    save_path = os.path.join("data", "historical", "prices.csv")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    data.to_csv(save_path)
    print(f"✅ Success! Prices saved to {save_path}")
    return data

# 3. Main Execution Block
if __name__ == "__main__":
    etf_list = config['etfs']
    start = config['data']['historical_start']
    
    # Run the fetch
    df = fetch_etf_prices(etf_list, start)
    
    # simple check to see what we got
    print("\nFirst 5 rows of data:")
    print(df.head())