"""Learning rate scheduler utilities."""

import math
import torch
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_with_warmup_lr_lambda(
    warmup_steps: int,
    total_steps: int
):
    """
    Create learning rate lambda function for cosine decay with warmup.
    
    Args:
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        
    Returns:
        Lambda function for LambdaLR scheduler
    """
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        
        # Cosine decay
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    return lr_lambda


def create_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int
) -> LambdaLR:
    """
    Create cosine learning rate scheduler with warmup.
    
    Args:
        optimizer: PyTorch optimizer
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        
    Returns:
        LambdaLR scheduler
    """
    
    lr_lambda = get_cosine_with_warmup_lr_lambda(warmup_steps, total_steps)
    
    scheduler = LambdaLR(optimizer, lr_lambda)
    
    return scheduler
