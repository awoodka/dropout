#!/usr/bin/env python3
"""Evaluation script for trained models."""

import os
import sys
import json
import torch
import argparse

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import Config, get_device
from data.dataset_npz import SequenceDatasetNPZ, create_dataloader
from models.translstm import TransLSTM
from src.model.train.trainer import Trainer
from src.model.train.metrics import format_metrics


def main():
    """Main evaluation function."""
    
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("checkpoint_path", type=str, help="Path to model checkpoint")
    parser.add_argument("data_dir", type=str, help="Directory containing NPZ files")
    parser.add_argument("--config_path", type=str, help="Path to config.json (optional)")
    parser.add_argument("--use_ema", action="store_true", help="Use EMA weights if available")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    parser.add_argument("--device", type=str, default="auto", help="Device to use")
    parser.add_argument("--output", type=str, help="Output file for metrics")
    
    args = parser.parse_args()
    
    # Load config if provided
    if args.config_path and os.path.exists(args.config_path):
        with open(args.config_path, 'r') as f:
            config_dict = json.load(f)
        config = Config()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
    else:
        # Use defaults
        config = Config()
    
    # Set device
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"Loading dataset from {args.data_dir}...")
    dataset = SequenceDatasetNPZ(
        args.data_dir,
        already_normalized=config.already_normalized,
        time_mask_threshold=config.time_mask_threshold,
        compute_return_from=config.compute_return_from
    )
    
    dataloader = create_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False
    )
    
    print(f"Dataset: {len(dataset)} sequences")
    
    # Get input dimension
    sample_batch = next(iter(dataloader))
    input_dim = sample_batch['x'].shape[-1]
    
    # Create model
    model = TransLSTM(
        in_dim=input_dim,
        d_model=config.d_model,
        nhead=config.nhead,
        enc_layers=config.enc_layers,
        lstm_hidden=config.lstm_hidden,
        lstm_layers=config.lstm_layers,
        dropout=config.dropout
    ).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint_path}...")
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create dummy trainer for evaluation
    trainer = Trainer(
        model=model,
        optimizer=None,
        scheduler=None,
        loss_fn=torch.nn.HuberLoss(delta=config.huber_delta),
        device=device,
        amp=False  # Disable AMP for evaluation
    )
    
    # Load EMA if requested and available
    if args.use_ema and 'ema_state_dict' in checkpoint:
        from src.model.train.ema import EMA
        ema = EMA(model)
        ema.load_state_dict(checkpoint['ema_state_dict'])
        ema.load_ema(model)
        print("Using EMA weights")
    elif args.use_ema:
        print("Warning: EMA weights requested but not found in checkpoint")
    
    # Evaluate
    print("Evaluating...")
    metrics = trainer.evaluate(dataloader, use_ema=False, split_name="test")
    
    print("\nEvaluation Results:")
    print(format_metrics(metrics))
    
    # Save results if output path specified
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Results saved to {args.output}")
    
    return metrics


if __name__ == "__main__":
    main()
