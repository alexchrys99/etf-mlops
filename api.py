from fastapi import FastAPI, HTTPException
import torch
import os
import sys

# Ensure Python can find your 'src' folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import your existing prediction logic
from src.predict import get_latest_data, EXPERIMENTS
from src.predict import config as etf_config
from src.models import ETFPredictor

app = FastAPI(title="ETF Hedge Fund AI", version="1.0")

# Force CPU since we didn't install the heavy Nvidia drivers
device = torch.device("cpu") 

@app.get("/")
def home():
    return {"message": "Welcome to the ETF Hedge Fund API. Go to /docs to test the models."}

@app.get("/forecast/{ticker}")
def forecast_etf(ticker: str):
    """
    Get the AI ensemble forecast for a specific ETF (e.g., XDWT.DE)
    """
    if ticker not in etf_config['etfs']:
        raise HTTPException(status_code=404, detail="ETF not supported in config.")
        
    X_txt, X_prc, last_date = get_latest_data(ticker)
    
    if X_txt is None:
        raise HTTPException(status_code=400, detail="Not enough recent data to predict.")
        
    X_txt, X_prc = X_txt.to(device), X_prc.to(device)
    
    votes = []
    model_breakdown = {}
    
    # Run the 5-model ensemble
    for name, params in EXPERIMENTS.items():
        model = ETFPredictor(
            d_model=768, n_head=4, 
            num_layers=params['fusion_layers'], 
            fusion_dim=params['fusion_dim'],
            dropout=params['dropout']
        )
        model.to(device)
        
        # Look for the weights in the models folder
        weight_path = os.path.join("models", f"{ticker}_{name}.pth")
        
        if os.path.exists(weight_path):
            model.load_state_dict(torch.load(weight_path, map_location=device))
            model.eval()
            with torch.no_grad():
                pred_pct = model(X_txt, X_prc).item()
            
            direction = "BULL" if pred_pct > 0 else "BEAR"
            votes.append(pred_pct)
            model_breakdown[name] = {"direction": direction, "predicted_return": round(pred_pct * 100, 2)}
        else:
            model_breakdown[name] = {"error": "Weights missing on server"}

    if not votes:
        raise HTTPException(status_code=500, detail="No models were able to load.")

    avg_vote = sum(votes) / len(votes)
    
    if avg_vote > 0.005: consensus = "STRONG BUY"
    elif avg_vote > 0: consensus = "WEAK BUY"
    elif avg_vote > -0.005: consensus = "WEAK SELL"
    else: consensus = "STRONG SELL"
    
    return {
        "ticker": ticker,
        "last_data_date": last_date.strftime("%Y-%m-%d"),
        "consensus": consensus,
        "average_predicted_return_pct": round(avg_vote * 100, 2),
        "models": model_breakdown
    }
