"""Optimizer utilities for training."""

import torch
import torch.nn as nn
from typing import List, Dict, Any


def create_param_groups(model: nn.Module, weight_decay: float = 1e-4) -> List[Dict[str, Any]]:
    """Create parameter groups for optimizer. Excludes biases and LayerNorm parameters from weight decay."""
    
    # Parameters that should have weight decay
    decay_params = []
    # Parameters that should NOT have weight decay (biases, norms)
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        # Check if parameter should be excluded from weight decay
        if (
            'bias' in name or 
            'norm' in name.lower() or
            'bn' in name.lower() or
            'ln' in name.lower() or
            'layernorm' in name.lower() or
            'batchnorm' in name.lower() or
            'groupnorm' in name.lower()
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    param_groups = [
        {
            'params': decay_params,
            'weight_decay': weight_decay,
            'name': 'decay'
        },
        {
            'params': no_decay_params, 
            'weight_decay': 0.0,
            'name': 'no_decay'
        }
    ]
    
    print(f"Optimizer groups: {len(decay_params)} decay params, {len(no_decay_params)} no-decay params")
    
    return param_groups


def create_adamw_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    betas: tuple = (0.9, 0.999),
    eps: float = 1e-8
) -> torch.optim.AdamW:
    """Create AdamW optimizer with proper parameter groups."""
    
    param_groups = create_param_groups(model, weight_decay)
    
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=betas,
        eps=eps
    )
    
    return optimizer
