# Transformer-LSTM S&P 500 Forecaster

A production-ready PyTorch implementation of a Transformer→LSTM→Dense neural network for next-day S&P 500 log return forecasting.

## Overview

This model combines the attention mechanism of transformers with the sequential modeling capabilities of LSTMs to predict next-day log returns for the S&P 500 index. The implementation includes comprehensive leakage prevention, temporal embargo controls, and robust training procedures.

### Architecture

1. **Input Processing**: Linear projection from `[T, 2F]` to `[T, d_model]` where `2F` represents concatenated features and masks
2. **Positional Encoding**: Sinusoidal positional encoding with dropout
3. **Transformer Encoder**: Multi-layer transformer with GELU activation and attention masking
4. **LSTM**: Unidirectional LSTM for sequential processing
5. **Output Head**: LayerNorm + Linear layer for scalar prediction

### Key Features

- **Leakage Prevention**: Strict guardrails prevent future information from leaking into inputs or normalization
- **Temporal Embargo**: Configurable embargo periods between train/eval/test splits
- **Feature-level Missingness**: Handles missing data by concatenating masks to features
- **Time-aware Attention**: Padding masks based on feature availability
- **Production Training**: AMP, gradient clipping, EMA, early stopping, cosine scheduling

## Directory Structure

```
model/
├── config.py                      # Configuration and CLI handling
├── data/
│   ├── dataset_npz.py             # NPZ dataset loader with leakage prevention
│   └── embargo.py                 # Temporal embargo utilities
├── models/
│   ├── posenc.py                  # Positional encoding module
│   └── translstm.py               # Transformer-LSTM model
├── train/
│   ├── optim.py                   # Optimizer utilities (AdamW with param groups)
│   ├── sched.py                   # Learning rate scheduler (cosine with warmup)
│   ├── ema.py                     # Exponential moving average
│   ├── earlystop.py               # Early stopping
│   ├── metrics.py                 # Evaluation metrics (MAE, DA, correlations)
│   └── trainer.py                 # Training loop with AMP support
├── scripts/
│   ├── train.py                   # Main training script
│   ├── evaluate.py                # Model evaluation
│   ├── infer_after_close.py       # After-market inference
│   └── plot_training_curves.py    # Training visualization
├── tests/
│   ├── test_dataset_smoke.py      # Dataset smoke tests
│   └── test_forward_smoke.py      # Model forward pass tests
├── runs/                          # Training outputs (gitignored)
├── requirements.txt
└── README.md
```

## Data Format

The model expects NPZ files with the following schema:

### Required Keys
- `x`: `float32` array of shape `[90, F]` → features for 90 timesteps
- `mask`: `float32/uint8` array of shape `[90, F]` → 1.0 = present, 0.0 = missing

### Target (one of):
- `y`: `float32` scalar → next-day log return of SPY
- `spx_t` + `spx_t1`: Today's close and next-day close prices

### Optional Keys
- `end_date`: ISO date string for embargo calculations
- `dates`: Array of dates (uses last element if `end_date` missing)

## Quick Start

### 1. Install Dependencies

```bash
cd model
pip install -r requirements.txt
```

### 2. Run Training

```bash
python scripts/train.py \
    --train_dir ../train \
    --eval_dir ../eval \
    --test_dir ../test \
    --out_dir runs/experiment1 \
    --max_epochs 50 \
    --batch_size 256
```

### 3. Evaluate Model

```bash
python scripts/evaluate.py \
    runs/experiment1/best.pt \
    ../test \
    --use_ema \
    --output test_results.json
```

### 4. Run Inference

```bash
python scripts/infer_after_close.py \
    runs/experiment1/best.pt \
    ../today_data \
    --use_ema \
    --output predictions.csv
```

### 5. Plot Training Curves

```bash
python scripts/plot_training_curves.py \
    runs/experiment1/history.csv \
    --output_dir runs/experiment1/plots
```

## Configuration

Key configuration options (see `config.py` for full list):

### Model Architecture
- `d_model=128`: Transformer model dimension
- `nhead=4`: Number of attention heads
- `enc_layers=2`: Transformer encoder layers
- `lstm_hidden=128`: LSTM hidden size
- `lstm_layers=1`: Number of LSTM layers

### Training
- `lr=1e-4`: Learning rate
- `weight_decay=1e-4`: AdamW weight decay
- `batch_size=256`: Batch size
- `max_epochs=50`: Maximum epochs
- `grad_clip=1.0`: Gradient clipping norm

### Embargo & Data
- `embargo_days_eval_test=120`: Days between eval and test
- `embargo_days_train_eval=120`: Days between train and eval
- `time_mask_threshold=0.5`: Threshold for attention masking
- `already_normalized=True`: Whether data is pre-normalized

## Leakage Prevention

### Critical Guardrails

1. **No Future Data in Inputs**: The model never sees `spx_t1` during training or inference
2. **Causal Normalization**: If normalization is enabled, it only uses historical data up to each timestep
3. **Temporal Embargo**: Strict separation between splits to prevent overlapping time windows
4. **Mask Concatenation**: Missing data patterns are provided as features, not used to modify inputs

### Embargo System

The embargo system prevents temporal leakage between dataset splits:

- **Date-based**: Uses actual dates from NPZ files when available
- **Count-based**: Falls back to filename ordering if dates unavailable
- **Configurable**: Set embargo periods via `embargo_days_*` parameters

## Evaluation Metrics

The model tracks comprehensive forecasting metrics:

- **Loss**: Huber loss (robust to outliers)
- **MAE**: Mean Absolute Error
- **Directional Accuracy**: Fraction of correct sign predictions
- **Pearson**: Linear correlation
- **Spearman**: Rank correlation  
- **Bias**: Mean prediction error

## Training Features

### Optimization
- **AdamW**: With separate parameter groups (biases/norms excluded from weight decay)
- **Cosine Scheduling**: Cosine decay with linear warmup
- **Gradient Clipping**: Prevents exploding gradients
- **AMP**: Automatic Mixed Precision for efficiency

### Regularization
- **EMA**: Exponential moving average of weights
- **Early Stopping**: Based on validation loss
- **Dropout**: Configurable dropout rates

### Monitoring
- **Training History**: Saved to CSV for analysis
- **Validation**: Every epoch with comprehensive metrics
- **Checkpointing**: Best model saved automatically

## Testing

Run the included smoke tests:

```bash
cd tests
python test_dataset_smoke.py
python test_forward_smoke.py
```

## Example Usage

### Basic Training
```bash
python scripts/train.py --max_epochs 20 --lr 5e-4
```

### Custom Architecture
```bash
python scripts/train.py \
    --d_model 256 \
    --nhead 8 \
    --enc_layers 4 \
    --lstm_hidden 256 \
    --dropout 0.2
```

### Different Embargo Settings
```bash
python scripts/train.py \
    --embargo_days_eval_test 180 \
    --embargo_days_train_eval 90
```

## Output Files

Training generates the following outputs in `--out_dir`:

- `best.pt`: Best model checkpoint (includes EMA weights)
- `config.json`: Full configuration used
- `history.csv`: Training history with all metrics
- `test_metrics.json`: Final test set evaluation
- `training_summary.json`: Complete training summary

## Notes

- The model uses a fixed sequence length of 90 timesteps
- Input features are concatenated with masks to handle missingness
- Time padding masks prevent attention to low-quality timesteps
- All outputs include both regular and EMA model predictions
- The system is designed for production deployment with proper error handling

## Troubleshooting

### Common Issues

1. **No NPZ files found**: Check that data directories contain `.npz` files
2. **Schema validation failed**: Ensure NPZ files have required `x`, `mask`, and target keys
3. **CUDA out of memory**: Reduce `batch_size` or `d_model`
4. **No improvement**: Try different learning rates or architecture sizes

### Performance Tips

1. Use AMP for faster training: `--amp` (default: enabled)
2. Increase batch size if memory allows
3. Use multiple workers for data loading (modify `create_dataloader`)
4. Consider gradient accumulation for effective larger batch sizes
