#!/usr/bin/env python3
"""
Training script that integrates with the ML Model Dashboard.

This script trains the TransLSTM model and saves all necessary files
in the format expected by the dashboard.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add model directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from models.translstm import TransLSTM
from data.dataset_real import RealSequenceDatasetNPZ, create_real_dataloader, custom_collate_fn
from src.model.train.trainer import Trainer
from src.model.train.optim import create_adamw_optimizer
from src.model.train.sched import create_cosine_warmup_scheduler
from src.model.train.earlystop import EarlyStopper


def create_experiment_directory(experiment_id: str) -> str:
    """Create experiment directory with timestamp-based run ID."""
    
    # Create experiments directory structure
    experiments_dir = Path("experiments") / experiment_id
    experiments_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate timestamp-based run ID
    timestamp = int(time.time() * 1000)  # milliseconds
    run_id = f"run_{timestamp}"
    run_dir = experiments_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Created experiment directory: {run_dir}")
    return str(run_dir)


def save_metadata(save_dir: str, config: Dict[str, Any], training_results: Dict[str, Any]):
    """Save training metadata for dashboard."""
    
    metadata = {
        "experiment_config": config,
        "training_results": training_results,
        "timestamp": int(time.time() * 1000),
        "framework": "pytorch",
        "model_type": "TransLSTM"
    }
    
    metadata_path = os.path.join(save_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved metadata to {metadata_path}")


def create_sample_daily_metrics(save_dir: str):
    """Create sample daily metrics for dashboard demonstration."""
    
    import pandas as pd
    from datetime import datetime, timedelta
    
    # Generate sample daily metrics (replace with real data in production)
    start_date = datetime.now() - timedelta(days=30)
    dates = [start_date + timedelta(days=i) for i in range(30)]
    
    daily_metrics = []
    cumulative_return = 0.0
    benchmark_return = 0.0
    
    for i, date in enumerate(dates):
        # Simulate daily performance
        daily_return = (torch.randn(1).item() * 0.02)  # 2% daily volatility
        benchmark_daily = (torch.randn(1).item() * 0.015)  # 1.5% benchmark volatility
        
        cumulative_return += daily_return
        benchmark_return += benchmark_daily
        
        mae = abs(torch.randn(1).item() * 0.01)  # Random MAE
        directional_accuracy = 0.5 + torch.randn(1).item() * 0.1  # Around 50% accuracy
        
        daily_metrics.append({
            'date': date.strftime('%Y-%m-%d'),
            'mae': round(mae, 4),
            'directional_accuracy': round(max(0, min(1, directional_accuracy)), 3),
            'cumulative_return': round(cumulative_return, 4),
            'benchmark_return': round(benchmark_return, 4),
            'daily_return': round(daily_return, 4)
        })
    
    # Save daily metrics
    daily_path = os.path.join(save_dir, "daily_metrics.csv")
    df = pd.DataFrame(daily_metrics)
    df.to_csv(daily_path, index=False)
    
    print(f"Created sample daily metrics: {daily_path}")
    
    return daily_metrics


def main():
    parser = argparse.ArgumentParser(description="Train TransLSTM model with dashboard integration")
    parser.add_argument("--experiment-id", type=str, default="v1", help="Experiment ID")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda)")
    parser.add_argument("--train-dir", type=str, 
                       default="data/normalized_sequences_70_15_15/train",
                       help="Training data directory")
    parser.add_argument("--val-dir", type=str,
                       default="data/normalized_sequences_70_15_15/val", 
                       help="Validation data directory")
    parser.add_argument("--early-stopping-patience", type=int, default=5,
                       help="Early stopping patience")
    parser.add_argument("--create-sample-daily", action="store_true",
                       help="Create sample daily metrics for dashboard demo")
    
    args = parser.parse_args()
    
    # Device setup
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create experiment directory
    save_dir = create_experiment_directory(args.experiment_id)
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = RealSequenceDatasetNPZ(args.train_dir, target_is_price=False)
    val_dataset = RealSequenceDatasetNPZ(args.val_dir, target_is_price=False)
    
    train_loader = create_real_dataloader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        collate_fn=custom_collate_fn
    )
    val_loader = create_real_dataloader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        collate_fn=custom_collate_fn
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Get input dimension from first batch
    sample_batch = next(iter(train_loader))
    input_dim = sample_batch['x'].shape[-1]  # [B, T, 2F]
    
    print(f"Input dimension: {input_dim}")
    
    # Create model
    model = TransLSTM(
        in_dim=input_dim,
        d_model=128,
        nhead=4,
        enc_layers=2,
        lstm_hidden=128,
        lstm_layers=1,
        dropout=0.1
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create optimizer and scheduler
    optimizer = create_adamw_optimizer(model, lr=args.lr, weight_decay=1e-4)
    scheduler = create_cosine_warmup_scheduler(
        optimizer, 
        warmup_epochs=2, 
        total_epochs=args.epochs
    )
    
    # Loss function
    loss_fn = nn.MSELoss()
    
    # Create trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=device,
        grad_clip=1.0,
        amp=True,
        ema_decay=0.999,
        log_interval=50
    )
    
    # Early stopping
    early_stopper = EarlyStopper(patience=args.early_stopping_patience, min_delta=1e-4)
    
    # Training configuration
    config = {
        "experiment_id": args.experiment_id,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "device": str(device),
        "model_config": {
            "in_dim": input_dim,
            "d_model": 128,
            "nhead": 4,
            "enc_layers": 2,
            "lstm_hidden": 128,
            "lstm_layers": 1,
            "dropout": 0.1
        },
        "data_paths": {
            "train_dir": args.train_dir,
            "val_dir": args.val_dir
        }
    }
    
    print(f"\nStarting training...")
    print(f"Configuration: {json.dumps(config, indent=2)}")
    
    # Train model
    training_results = trainer.train(
        train_loader=train_loader,
        eval_loader=val_loader,
        max_epochs=args.epochs,
        early_stopper=early_stopper,
        save_dir=save_dir
    )
    
    print(f"\nTraining completed!")
    print(f"Best epoch: {training_results['best_epoch']}")
    print(f"Best validation loss: {training_results['best_val_loss']:.4f}")
    
    # Save metadata
    save_metadata(save_dir, config, training_results)
    
    # Create sample daily metrics if requested
    if args.create_sample_daily:
        create_sample_daily_metrics(save_dir)
    
    print(f"\n✅ All files saved to: {save_dir}")
    print(f"📊 Dashboard files created:")
    print(f"   - history.csv (training progress)")
    print(f"   - eval_predictions.csv (model predictions)")
    print(f"   - metadata.json (experiment info)")
    if args.create_sample_daily:
        print(f"   - daily_metrics.csv (sample daily performance)")
    
    print(f"\n🌐 View your results at: http://localhost:5173")
    print(f"   (Make sure the dashboard is running)")


if __name__ == "__main__":
    main()
