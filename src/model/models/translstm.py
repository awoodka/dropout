"""
Transformer -> LSTM -> Dense forecasting model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .posenc import PositionalEncoding


class TransLSTM(nn.Module):
    """
    Transformer -> LSTM -> Dense model for sequence forecasting.
    
    Architecture:
    1. Linear projection: [T, 2F] -> [T, d_model]
    2. Positional encoding + dropout
    3. Transformer encoder (multi-layer, multi-head attention)
    4. LSTM (bidirectional=False for causal modeling)
    5. Take last valid timestep (mask-aware)
    6. LayerNorm + Linear -> scalar output
    """
    
    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        enc_layers: int = 2,
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        self.lstm_hidden = lstm_hidden
        
        # Input projection: [T, 2F] -> [T, d_model]
        self.input_projection = nn.Linear(in_dim, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,  # Standard 4x expansion
            dropout=dropout,
            activation='gelu',  # GELU activation as specified
            batch_first=True,  # [batch, seq, feature] format
            norm_first=False   # Post-norm (standard)
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=enc_layers
        )
        
        # LSTM
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False  # Causal modeling
        )
        
        # Output layers
        self.layer_norm = nn.LayerNorm(lstm_hidden)
        self.output_head = nn.Linear(lstm_hidden, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        # Xavier uniform for linear layers
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(
        self, 
        x: torch.Tensor, 
        time_pad: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch_size, seq_len, 2F]
            time_pad: Time padding mask [batch_size, seq_len] (True = pad)
            
        Returns:
            Predictions [batch_size, 1] (scalar forecasts)
        """
        batch_size, seq_len, _ = x.shape
        
        # 1. Input projection: [B, T, 2F] -> [B, T, d_model]
        x = self.input_projection(x)
        
        # 2. Positional encoding
        x = self.pos_encoding(x)
        
        # 3. Transformer encoder
        # Create attention mask if time_pad is provided
        src_key_padding_mask = None
        if time_pad is not None:
            src_key_padding_mask = time_pad  # [B, T], True = pad
            # Skip attention masking on MPS due to compatibility issues
            if x.device.type == 'mps':
                src_key_padding_mask = None
        
        x = self.transformer(
            x, 
            src_key_padding_mask=src_key_padding_mask
        )  # [B, T, d_model]
        
        # 4. LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)  # [B, T, lstm_hidden]
        
        # 5. Take last valid timestep (mask-aware)
        if time_pad is not None:
            # Find last non-padded timestep for each sequence
            valid_lengths = (~time_pad).sum(dim=1)  # [B]
            valid_lengths = torch.clamp(valid_lengths, min=1)  # Ensure at least 1
            
            # Gather last valid outputs
            batch_indices = torch.arange(batch_size, device=x.device)
            last_indices = (valid_lengths - 1).long()
            last_outputs = lstm_out[batch_indices, last_indices]  # [B, lstm_hidden]
        else:
            # Use last timestep
            last_outputs = lstm_out[:, -1, :]  # [B, lstm_hidden]
        
        # 6. LayerNorm + Linear
        last_outputs = self.layer_norm(last_outputs)
        predictions = self.output_head(last_outputs)  # [B, 1]
        
        return predictions.squeeze(-1)  # [B] scalar outputs
