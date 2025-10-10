"""Training loop with AMP support."""

import os
import csv
import json
import time
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Any, Optional
from tqdm import tqdm

from .metrics import compute_all_metrics, format_metrics
from .ema import EMA
from .earlystop import EarlyStopper


class Trainer:
    """
    Training loop with AMP, gradient clipping, and EMA support.
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        loss_fn: nn.Module,
        device: torch.device,
        grad_clip: float = 1.0,
        amp: bool = True,
        ema_decay: float = 0.999,
        log_interval: int = 100
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.device = device
        self.grad_clip = grad_clip
        self.amp = amp
        self.log_interval = log_interval
        
        # AMP scaler
        self.scaler = torch.cuda.amp.GradScaler() if amp else None
        
        # EMA
        self.ema = EMA(model, decay=ema_decay) if ema_decay > 0 else None
        
        # Training history
        self.history = []
        self.step = 0
    
    def train_epoch(
        self, 
        train_loader: torch.utils.data.DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch."""
        
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} Training")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            x = batch['x'].to(self.device)  # [B, T, 2F]
            time_pad = batch['time_pad'].to(self.device)  # [B, T]
            y = batch['y'].to(self.device)  # [B]
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.amp and self.scaler is not None:
                with torch.cuda.amp.autocast():
                    predictions = self.model(x, time_pad)
                    loss = self.loss_fn(predictions, y)
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(x, time_pad)
                loss = self.loss_fn(predictions, y)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
                self.optimizer.step()
            
            # Update EMA
            if self.ema is not None:
                self.ema.update(self.model)
            
            # Update scheduler (per batch for LambdaLR)
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Logging
            total_loss += loss.item()
            num_batches += 1
            self.step += 1
            
            if batch_idx % self.log_interval == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'lr': f"{current_lr:.2e}"
                })
        
        return {'loss': total_loss / num_batches}
    
    def evaluate(
        self, 
        eval_loader: torch.utils.data.DataLoader,
        use_ema: bool = False,
        split_name: str = "eval"
    ) -> Dict[str, float]:
        """Evaluate model on validation or test set."""
        
        # Temporarily load EMA weights if requested
        if use_ema and self.ema is not None:
            # Save current weights
            original_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            # Load EMA weights
            self.ema.load_ema(self.model)
            print(f"📊 Using EMA weights for {split_name} evaluation")
        
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            pbar = tqdm(eval_loader, desc=f"{split_name.title()} Evaluation")
            
            for batch in pbar:
                x = batch['x'].to(self.device)
                time_pad = batch['time_pad'].to(self.device)
                y = batch['y'].to(self.device)
                
                if self.amp and self.scaler is not None:
                    with torch.cuda.amp.autocast():
                        predictions = self.model(x, time_pad)
                        loss = self.loss_fn(predictions, y)
                else:
                    predictions = self.model(x, time_pad)
                    loss = self.loss_fn(predictions, y)
                
                total_loss += loss.item()
                all_predictions.append(predictions.cpu())
                all_targets.append(y.cpu())
        
        # Restore original weights if EMA was used
        if use_ema and self.ema is not None:
            self.model.load_state_dict(original_state)
            print(f"📊 Restored original weights after {split_name} evaluation")
        
        # Compute metrics
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        
        metrics = compute_all_metrics(all_targets, all_predictions)
        metrics['loss'] = total_loss / len(eval_loader)
        
        # Add baseline metrics for sanity checking
        zero_pred = np.zeros_like(all_targets)
        mean_pred = np.full_like(all_targets, np.mean(all_targets))
        
        baseline_metrics = compute_all_metrics(all_targets, zero_pred)
        mean_baseline_metrics = compute_all_metrics(all_targets, mean_pred)
        
        metrics['zero_baseline_mae'] = baseline_metrics['mae']
        metrics['mean_baseline_mae'] = mean_baseline_metrics['mae']
        
        # Log baseline comparison
        print(f"📊 {split_name.title()} baselines: Zero MAE={baseline_metrics['mae']:.4f}, Mean MAE={mean_baseline_metrics['mae']:.4f}, Model MAE={metrics['mae']:.4f}")
        
        # Log distribution checks for train/val drift detection
        print(f"📊 {split_name.title()} target stats: mean={np.mean(all_targets):.4f}, std={np.std(all_targets):.4f}, range=[{np.min(all_targets):.4f}, {np.max(all_targets):.4f}]")
        print(f"📊 {split_name.title()} prediction stats: mean={np.mean(all_predictions):.4f}, std={np.std(all_predictions):.4f}, range=[{np.min(all_predictions):.4f}, {np.max(all_predictions):.4f}]")
        
        return metrics
    
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        eval_loader: torch.utils.data.DataLoader,
        max_epochs: int,
        early_stopper: Optional[EarlyStopper] = None,
        save_dir: str = "src/model/runs/exp1"
    ) -> Dict[str, Any]:
        """Full training loop with validation and early stopping."""
        
        os.makedirs(save_dir, exist_ok=True)
        best_val_loss = float('inf')
        best_epoch = 0
        
        print(f"Starting training for {max_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"AMP: {self.amp}")
        print(f"EMA: {self.ema is not None}")
        
        for epoch in range(max_epochs):
            # Training
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validation
            val_metrics = self.evaluate(eval_loader, use_ema=True, split_name="val")
            
            # Log metrics
            current_lr = self.optimizer.param_groups[0]['lr']
            
            print(f"\nEpoch {epoch+1}/{max_epochs}")
            print(f"LR: {current_lr:.2e}")
            print(f"Train - {format_metrics(train_metrics, 'train')}")
            print(f"Val   - {format_metrics(val_metrics, 'val')}")
            
            # Save to history
            history_entry = {
                'epoch': epoch + 1,
                'lr': current_lr,
                **{f'train_{k}': v for k, v in train_metrics.items()},
                **{f'val_{k}': v for k, v in val_metrics.items()}
            }
            self.history.append(history_entry)
            
            # Save best model
            val_loss = val_metrics['loss']
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                
                # Save best checkpoint
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'val_loss': val_loss,
                    'step': self.step
                }
                
                if self.ema is not None:
                    checkpoint['ema_state_dict'] = self.ema.state_dict()
                
                torch.save(checkpoint, os.path.join(save_dir, 'best.pt'))
                print(f"Saved best model (val_loss: {val_loss:.4f})")
            
            # Early stopping
            if early_stopper is not None:
                if early_stopper(val_loss, epoch):
                    print(f"Early stopping triggered at epoch {epoch+1}")
                    print(f"Best epoch: {best_epoch} (val_loss: {best_val_loss:.4f})")
                    break
        
        # Save training history
        self.save_history(save_dir)
        
        # Save evaluation predictions for dashboard
        print("Saving evaluation predictions...")
        eval_predictions = self.save_eval_predictions(save_dir, eval_loader)
        
        return {
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'total_epochs': epoch + 1,
            'early_stopped': early_stopper is not None and early_stopper.counter >= early_stopper.patience,
            'eval_predictions': eval_predictions
        }
    
    def save_history(self, save_dir: str):
        """Save training history to CSV file in dashboard-compatible format."""
        
        history_path = os.path.join(save_dir, 'history.csv')
        
        if self.history:
            # Convert to dashboard format: epoch, train_loss, val_loss
            dashboard_history = []
            for entry in self.history:
                dashboard_entry = {
                    'epoch': entry['epoch'],
                    'train_loss': entry.get('train_loss', None),
                    'val_loss': entry.get('val_loss', None)
                }
                dashboard_history.append(dashboard_entry)
            
            with open(history_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'val_loss'])
                writer.writeheader()
                writer.writerows(dashboard_history)
            
            print(f"Saved training history to {history_path} (dashboard format)")
            
            # Also save detailed history for debugging
            detailed_path = os.path.join(save_dir, 'detailed_history.csv')
            if self.history:
                fieldnames = self.history[0].keys()
                with open(detailed_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(self.history)
                print(f"Saved detailed history to {detailed_path}")
    
    def save_eval_predictions(self, save_dir: str, eval_loader: torch.utils.data.DataLoader):
        """Save evaluation predictions for dashboard visualization."""
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in eval_loader:
                x = batch['x'].to(self.device)
                time_pad = batch['time_pad'].to(self.device)
                y = batch['y'].to(self.device)
                
                predictions = self.model(x, time_pad)
                all_predictions.append(predictions.cpu())
                all_targets.append(y.cpu())
        
        # Concatenate all predictions and targets
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        
        # Save in dashboard format
        eval_path = os.path.join(save_dir, 'eval_predictions.csv')
        with open(eval_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['actual', 'predicted'])
            writer.writeheader()
            for actual, predicted in zip(all_targets, all_predictions):
                writer.writerow({
                    'actual': float(actual),
                    'predicted': float(predicted)
                })
        
        print(f"Saved evaluation predictions to {eval_path}")
        
        return {
            'actual': all_targets,
            'predicted': all_predictions
        }
