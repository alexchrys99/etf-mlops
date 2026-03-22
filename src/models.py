import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class ETFPredictor(nn.Module):
    def __init__(self, d_model=768, n_head=4, num_layers=2, fusion_dim=128, dropout=0.1):
        super(ETFPredictor, self).__init__()
        
        # 1. Encoders
        self.text_encoder = nn.Linear(d_model, fusion_dim)
        self.price_encoder = nn.Linear(1, fusion_dim)
        
        # Added Dropout here to stabilize inputs
        self.input_dropout = nn.Dropout(dropout)
        self.pos_encoder = PositionalEncoding(fusion_dim, dropout=dropout)
        
        # 2. Transformer
        # We now pass the dropout rate to the Transformer layers too
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim, 
            nhead=n_head, 
            batch_first=True,
            dropout=dropout,
            dim_feedforward=fusion_dim*4
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 3. Head
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout), # Dropout in the final decision layer
            nn.Linear(64, 1)
        )
        
    def forward(self, text_emb, price_seq):
        # text_emb: [Batch, Window, 768] -> [Batch, Window, fusion_dim]
        t_vec = self.text_encoder(text_emb)
        
        # price_seq: [Batch, Window, 1] -> [Batch, Window, fusion_dim]
        p_vec = self.price_encoder(price_seq)
        
        # Fuse & Regularize
        fused = t_vec + p_vec 
        fused = self.input_dropout(fused) # <--- New stabilization
        fused = self.pos_encoder(fused)
        
        # Transform
        output = self.transformer(fused)
        
        # Predict on last step
        last_hidden_state = output[:, -1, :]
        prediction = self.head(last_hidden_state)
        return prediction.squeeze(-1)