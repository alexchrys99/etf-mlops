
# 📈 ETF Hedge Fund AI: End-to-End MLOps Pipeline



## Overview

This project is a production-ready Machine Learning system that predicts ETF market movements (e.g., IWDA.AS, XDWT.DE) by combining historical price action with live financial news sentiment. 



Rather than deploying a single model, this architecture utilizes an **Ensemble of PyTorch Transformers**, aggregating the predictions of 5 distinct neural networks to form a unified, risk-adjusted market consensus (Strong Buy / Weak Sell).



## 🛠️ Tech Stack & Architecture

* **Data Engineering:** Automated scraping of Yahoo Finance and financial news, stored in highly compressed Apache **Parquet** format.

* **NLP / Sentiment Analysis:** HuggingFace **FinBERT** compresses raw news text into dense vector embeddings.

* **Deep Learning Engine:** Custom **PyTorch** Multi-Head Attention neural networks.

* **Experiment Tracking:** **MLflow** integrated into the training loop for hyperparameter logging and model registry.

* **Model Serving:** **FastAPI** & Uvicorn provide a RESTful API endpoint for real-time inference.

* **Deployment:** Fully containerized using **Docker** for isolated, CPU-optimized execution on any Linux server.



## 🚀 How the API Works

The serving layer separates the "Brain" from the "Eyes". 

1. The API receives a request (e.g., `GET /forecast/XDWT.DE`).

2. It loads the latest daily context (prices + FinBERT embeddings).

3. It loads the pre-trained weights of the 5-model PyTorch ensemble.

4. It returns a JSON response containing the individual model votes and the final aggregated consensus.



## 💻 Local Quickstart (Docker)

Ensure Docker is installed, then build and run the container:

```bash

docker build -t etf-hedge-fund-api:v1 .

docker run -d -p 8000:8000 --name etf-api-server etf-hedge-fund-api:v1

