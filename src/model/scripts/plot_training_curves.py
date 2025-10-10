#!/usr/bin/env python3
"""Plot training curves from history.csv."""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def plot_training_curves(history_path: str, output_path: str = None):
    """
    Plot training curves from history CSV.
    
    Args:
        history_path: Path to history.csv file
        output_path: Output path for plot (default: same dir as history)
    """
    
    # Load history
    df = pd.read_csv(history_path)
    
    if output_path is None:
        output_dir = os.path.dirname(history_path)
        output_path = os.path.join(output_dir, 'training_curves.png')
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Curves', fontsize=16)
    
    epochs = df['epoch']
    
    # 1. Loss curves
    ax1 = axes[0, 0]
    ax1.plot(epochs, df['train_loss'], label='Train Loss', color='blue', alpha=0.7)
    ax1.plot(epochs, df['val_loss'], label='Val Loss', color='red', alpha=0.7)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (Huber)')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Directional Accuracy
    ax2 = axes[0, 1]
    if 'val_directional_accuracy' in df.columns:
        ax2.plot(epochs, df['val_directional_accuracy'], label='Val DA', color='green', alpha=0.7)
        ax2.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Random (0.5)')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Directional Accuracy')
        ax2.set_title('Validation Directional Accuracy')
        ax2.set_ylim(0, 1)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'Directional Accuracy\nnot available', 
                ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Directional Accuracy (N/A)')
    
    # 3. Correlation metrics
    ax3 = axes[1, 0]
    if 'val_pearson' in df.columns and 'val_spearman' in df.columns:
        ax3.plot(epochs, df['val_pearson'], label='Pearson', color='purple', alpha=0.7)
        ax3.plot(epochs, df['val_spearman'], label='Spearman', color='orange', alpha=0.7)
        ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Correlation')
        ax3.set_title('Validation Correlations')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Correlation metrics\nnot available', 
                ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Correlations (N/A)')
    
    # 4. Learning rate and MAE
    ax4 = axes[1, 1]
    
    # Plot MAE on left y-axis
    if 'val_mae' in df.columns:
        color = 'tab:red'
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Validation MAE', color=color)
        ax4.plot(epochs, df['val_mae'], color=color, alpha=0.7)
        ax4.tick_params(axis='y', labelcolor=color)
        ax4.grid(True, alpha=0.3)
        
        # Plot LR on right y-axis
        if 'lr' in df.columns:
            ax4_twin = ax4.twinx()
            color = 'tab:blue'
            ax4_twin.set_ylabel('Learning Rate', color=color)
            ax4_twin.plot(epochs, df['lr'], color=color, alpha=0.7, linestyle='--')
            ax4_twin.tick_params(axis='y', labelcolor=color)
            ax4_twin.set_yscale('log')
        
        ax4.set_title('Validation MAE & Learning Rate')
    else:
        ax4.text(0.5, 0.5, 'MAE not available', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('MAE & LR (N/A)')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved to {output_path}")


def plot_calibration(history_path: str, predictions_path: str = None, output_path: str = None):
    """
    Plot calibration curve if predictions are available.
    This is a placeholder - would need actual predictions vs targets.
    """
    
    # This would require loading actual predictions and targets
    # For now, just create a placeholder
    
    if output_path is None:
        output_dir = os.path.dirname(history_path)
        output_path = os.path.join(output_dir, 'calibration.png')
    
    # Create simple calibration plot placeholder
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Generate dummy calibration data for demonstration
    # In real use, this would come from saved predictions
    np.random.seed(42)
    n_bins = 10
    bin_centers = np.linspace(-0.05, 0.05, n_bins)
    bin_means = bin_centers + np.random.normal(0, 0.005, n_bins)
    
    ax.scatter(bin_centers, bin_means, alpha=0.7, s=50)
    ax.plot([-0.05, 0.05], [-0.05, 0.05], 'r--', alpha=0.5, label='Perfect Calibration')
    ax.set_xlabel('Predicted Return (binned)')
    ax.set_ylabel('Actual Return (mean)')
    ax.set_title('Calibration Plot (Placeholder)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Calibration plot (placeholder) saved to {output_path}")


def main():
    """Main plotting function."""
    
    parser = argparse.ArgumentParser(description="Plot training curves")
    parser.add_argument("history_path", type=str, help="Path to history.csv file")
    parser.add_argument("--output_dir", type=str, help="Output directory (default: same as history)")
    parser.add_argument("--predictions", type=str, help="Path to predictions file for calibration")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.history_path):
        print(f"Error: History file not found: {args.history_path}")
        return
    
    # Set output directory
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        curves_output = os.path.join(args.output_dir, 'training_curves.png')
        calib_output = os.path.join(args.output_dir, 'calibration.png')
    else:
        curves_output = None
        calib_output = None
    
    # Plot training curves
    print("Plotting training curves...")
    plot_training_curves(args.history_path, curves_output)
    
    # Plot calibration if predictions provided
    if args.predictions and os.path.exists(args.predictions):
        print("Plotting calibration curve...")
        plot_calibration(args.history_path, args.predictions, calib_output)
    else:
        print("Plotting calibration placeholder...")
        plot_calibration(args.history_path, None, calib_output)


if __name__ == "__main__":
    main()
