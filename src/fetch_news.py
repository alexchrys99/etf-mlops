import requests
import os
import pandas as pd
import zipfile
import io
from datetime import timedelta, datetime
import yaml
import time

# 1. Load Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load_config():
    config_path = os.path.join(BASE_DIR, "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

# 2. Keywords
KEYWORDS = [
    "SEMICONDUCTOR", "CHIPS", "TSMC", "NVIDIA", "ASML",     
    "SANCTION", "EXPORT_CONTROL", "TRADE_WAR",              
    "INFLATION", "FED", "INTEREST_RATE", "ECB", "RECESSION",
    "TAIWAN", "UKRAINE", "CHINA"
]

# 3. Helper: Download one day
def download_gdelt_day(date_obj):
    date_str = date_obj.strftime("%Y%m%d")
    url = f"http://data.gdeltproject.org/gkg/{date_str}.gkg.csv.zip"
    
    try:
        r = requests.get(url, timeout=20) # Increased timeout to 20s
        if r.status_code != 200:
            return None

        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            file_name = z.namelist()[0]
            with z.open(file_name) as f:
                # Read without header
                df = pd.read_csv(f, sep='\t', header=None, on_bad_lines='skip', encoding='latin1', low_memory=False)
                
                # --- FIX IS HERE: Correct Column Mapping for GDELT 1.0 ---
                # 0:DATE, 3:THEMES, 4:LOCATIONS, 7:TONE, 9:SOURCES, 10:URL
                if len(df.columns) > 10:
                    df.rename(columns={
                        0: 'DATE', 
                        3: 'THEMES', 
                        4: 'LOCATIONS', 
                        7: 'TONE', 
                        9: 'SOURCES', 
                        10: 'URL'
                    }, inplace=True)
                
                    # Filter
                    pattern = '|'.join(KEYWORDS)
                    mask = df['THEMES'].astype(str).str.contains(pattern, case=False, na=False)
                    return df[mask][['DATE', 'THEMES', 'LOCATIONS', 'TONE', 'SOURCES', 'URL']].copy()
                
                return None
                
    except Exception as e:
        # We print a small dot '.' for errors to keep the terminal clean
        print(f"!", end="") 
        return None

# 4. Main Loop
def fetch_news_history():
    start_str = config['data']['historical_start']
    end_date = datetime.now() # Until today (Jan 2026)
    current_date = datetime.strptime(start_str, "%Y-%m-%d")
    
    save_path = os.path.join(BASE_DIR, "data", "historical", "news_filtered.csv")
    
    # Check if we are resuming (append mode)
    file_exists = os.path.isfile(save_path)
    
    print(f"--- 🚀 Starting GDELT Download from {start_str} to Today ---")
    print(f"--- Saving to: {save_path} ---")

    total_articles = 0
    days_processed = 0

    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        
        # Friendly progress log every 5 days
        if days_processed % 5 == 0:
            print(f"Processing {date_str} (Found so far: {total_articles})...")
        
        df_day = download_gdelt_day(current_date)
        
        if df_day is not None and not df_day.empty:
            df_day.to_csv(save_path, mode='a', header=not file_exists, index=False)
            file_exists = True
            total_articles += len(df_day)
        
        current_date += timedelta(days=1)
        days_processed += 1
        
        # Small sleep to prevent timeouts
        if days_processed % 50 == 0:
            time.sleep(1)

    print(f"\n\n✅ COMPLETED! Processed {days_processed} days.")
    print(f"📚 Total relevant articles saved: {total_articles}")

if __name__ == "__main__":
    fetch_news_history()