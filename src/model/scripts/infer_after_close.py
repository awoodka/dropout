#!/usr/bin/env python3
"""Inference script for after-market-close predictions."""

import os
import sys
import json
import torch
import pandas as pd
import numpy as np
import argparse
from datetime import datetime

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import Config, get_device
from data.dataset_npz import SequenceDatasetNPZ
from models.translstm import TransLSTM


def main():
    """Main inference function."""
    
    parser = argparse.ArgumentParser(description="Run inference after market close")
    parser.add_argument("checkpoint_path", type=str, help="Path to model checkpoint")
    parser.add_argument("data_dir", type=str, help="Directory containing today's NPZ files")
    parser.add_argument("--config_path", type=str, help="Path to config.json (optional)")
    parser.add_argument("--use_ema", action="store_true", help="Use EMA weights if available")
    parser.add_argument("--device", type=str, default="auto", help="Device to use")
    parser.add_argument("--output", type=str, default="predictions.csv", help="Output CSV file")
    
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
    try:
        dataset = SequenceDatasetNPZ(
            args.data_dir,
            already_normalized=config.already_normalized,
            time_mask_threshold=config.time_mask_threshold,
            compute_return_from=config.compute_return_from
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    print(f"Dataset: {len(dataset)} sequences")
    
    if len(dataset) == 0:
        print("No data found for inference")
        return
    
    # Get input dimension from first sample
    sample = dataset[0]
    input_dim = sample['x'].shape[-1]
    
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
    
    # Load EMA if requested and available
    if args.use_ema and 'ema_state_dict' in checkpoint:
        from src.model.train.ema import EMA
        ema = EMA(model)
        ema.load_state_dict(checkpoint['ema_state_dict'])
        ema.load_ema(model)
        print("Using EMA weights")
    elif args.use_ema:
        print("Warning: EMA weights requested but not found in checkpoint")
    
    # Run inference
    model.eval()
    predictions = []
    
    print("Running inference...")
    with torch.no_grad():
        for i in range(len(dataset)):
            sample = dataset[i]
            
            # Prepare inputs
            x = sample['x'].unsqueeze(0).to(device)  # [1, T, 2F]
            time_pad = sample['time_pad'].unsqueeze(0).to(device)  # [1, T]
            
            # Get prediction
            pred = model(x, time_pad)
            pred_return = pred.item()
            
            # Extract metadata
            file_path = sample['file_path']
            end_date = sample['end_date']
            
            # Try to extract current SPX price if available
            current_spx = None
            predicted_close = None
            
            try:
                data = np.load(file_path)
                if 'spx_t' in data:
                    current_spx = float(data['spx_t'])
                    predicted_close = current_spx * np.exp(pred_return)
            except:
                pass
            
            predictions.append({
                'file_path': file_path,
                'end_date': end_date.isoformat() if end_date else None,
                'predicted_log_return': pred_return,
                'current_spx_close': current_spx,
                'predicted_next_close': predicted_close,
                'timestamp': datetime.now().isoformat()
            })
    
    # Convert to DataFrame and save
    df = pd.DataFrame(predictions)
    df.to_csv(args.output, index=False)
    
    print(f"\nInference completed!")
    print(f"Processed {len(predictions)} sequences")
    print(f"Results saved to {args.output}")
    
    # Print summary statistics
    pred_returns = df['predicted_log_return'].values
    print(f"\nPrediction Summary:")
    print(f"  Mean predicted return: {np.mean(pred_returns):.4f}")
    print(f"  Std predicted return:  {np.std(pred_returns):.4f}")
    print(f"  Min predicted return:  {np.min(pred_returns):.4f}")
    print(f"  Max predicted return:  {np.max(pred_returns):.4f}")
    
    if df['predicted_next_close'].notna().any():
        pred_closes = df['predicted_next_close'].dropna().values
        print(f"  Mean predicted close:  {np.mean(pred_closes):.2f}")
        print(f"  Std predicted close:   {np.std(pred_closes):.2f}")


if __name__ == "__main__":
    main()
