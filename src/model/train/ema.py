"""Exponential Moving Average utilities."""

import torch
import torch.nn as nn
from copy import deepcopy


class EMA:
    """
    Exponential Moving Average for model weights.
    
    Args:
        model: PyTorch model
        decay: EMA decay factor (default: 0.999)
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema_model = deepcopy(model)
        self.ema_model.eval()
        
        # Disable gradients for EMA model
        for param in self.ema_model.parameters():
            param.requires_grad_(False)
    
    def update(self, model: nn.Module):
        """Update EMA weights with current model weights."""
        with torch.no_grad():
            for ema_param, model_param in zip(self.ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(model_param.data, alpha=1 - self.decay)
    
    def load_ema(self, model: nn.Module):
        """Load EMA weights into the given model."""
        with torch.no_grad():
            for model_param, ema_param in zip(model.parameters(), self.ema_model.parameters()):
                model_param.data.copy_(ema_param.data)
    
    def state_dict(self):
        """Get EMA model state dict."""
        return self.ema_model.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load EMA model state dict."""
        self.ema_model.load_state_dict(state_dict)
