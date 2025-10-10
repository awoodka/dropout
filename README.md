# TransLSTM Stock Price Prediction System

A sophisticated machine learning system using a hybrid Transformer-LSTM architecture to predict next-day log returns for stocks and ETFs. The system includes data collection, processing, model training, and a real-time dashboard for monitoring experiments.

## 🎯 Project Overview

This project predicts **next-day log returns** (not absolute prices) for financial instruments based on 90-day historical sequences. The model is optimized for:

- **Target Scale:** ~0.014 (typical log return magnitude)
- **Prediction Horizon:** Next trading day
- **Input Features:** 6,480 features (3,240 raw + 3,240 masks)
- **Sequence Length:** 90 timesteps

## 📊 Project Structure

```
dropoutv1/
├── data/
│   ├── raw/                              # Raw CSV files (117 stocks/ETFs)
│   ├── processed/                        # Processed market data with indicators
│   ├── sequences_full/                   # Full sequence data (1,277 sequences)
│   └── normalized_sequences_70_15_15/    # Train/val/test split (70/15/15)
│       ├── train/                        # 868 training sequences
│       ├── val/                          # 186 validation sequences
│       └── test/                         # 191 test sequences
├── src/
│   ├── backend/                          # FastAPI backend for dashboard
│   │   └── app/
│   │       ├── main.py                   # API entry point
│   │       ├── routers/                  # API endpoints
│   │       ├── schemas.py                # Pydantic models
│   │       └── services/                 # Business logic
│   ├── frontend/                         # React/TypeScript dashboard
│   │   └── src/
│   │       ├── App.tsx                   # Main dashboard component
│   │       ├── components/               # UI components
│   │       └── services/                 # API client
│   ├── model/                            # ML model implementation
│   │   ├── models/
│   │   │   ├── translstm.py             # Transformer-LSTM architecture
│   │   │   └── posenc.py                # Positional encoding
│   │   ├── data/
│   │   │   └── dataset_real.py          # PyTorch dataset loader
│   │   ├── train/
│   │   │   ├── trainer.py               # Training loop with AMP/EMA
│   │   │   ├── metrics.py               # Evaluation metrics
│   │   │   ├── ema.py                   # Exponential moving average
│   │   │   ├── earlystop.py            # Early stopping
│   │   │   ├── optim.py                 # Optimizer utilities
│   │   │   └── sched.py                 # LR scheduler
│   │   └── scripts/
│   │       ├── train_with_dashboard.py  # Dashboard-integrated training
│   │       ├── evaluate.py              # Model evaluation
│   │       └── infer_after_close.py     # Inference script
│   └── data_collection/                  # Data pipeline
│       ├── fetch_stock_data.py          # Download stock data
│       ├── data_processing/
│       │   ├── add_technical_indicators.py
│       │   ├── create_sequences.py
│       │   └── normalize_and_split_with_cleanup.py
├── experiments/
│   └── v1/                               # Training run results
│       ├── trainingv1/                   # Historical runs
│       ├── trainingv2/                   # Latest full training (100 epochs)
│       └── ...
├── train_optimized_model.py              # Main training script
├── process_data_for_training.py          # Data pipeline orchestrator
└── README.md
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
cd src/frontend && npm install && cd ../..
```

### 2. Process Data (if needed)

```bash
# Full data pipeline: fetch → process → create sequences → normalize & split
python process_data_for_training.py
```

### 3. Train Model

```bash
# Full training with optimized parameters (100 epochs)
python train_optimized_model.py

# Quick test run (10 epochs)
python train_optimized_model.py --epochs 10 --feature-subsample 1000

# Small config for ablation testing
python train_optimized_model.py --small-config --epochs 50
```

### 4. Launch Dashboard

```bash
# Terminal 1: Start backend API
cd src/backend
source ../../venv/bin/activate
uvicorn app.main:app --reload --port 8000

# Terminal 2: Start frontend
cd src/frontend
npm run dev

# Access dashboard at: http://localhost:5173
```

## 🏗️ Model Architecture

### TransLSTM Hybrid Architecture

```
Input [B, 90, 6480]
    ↓
Linear Projection [B, 90, 512]
    ↓
Positional Encoding + Dropout
    ↓
Transformer Encoder (6 layers, 8 heads)
    ↓
LSTM (2 layers, 256 hidden, unidirectional)
    ↓
Last Valid Timestep Selection (mask-aware)
    ↓
LayerNorm + Linear
    ↓
Output [B] (scalar log return prediction)
```

**Key Features:**

- **Transformer Encoder:** Captures long-range dependencies and feature interactions
- **LSTM Layers:** Models temporal dynamics and sequential patterns
- **Mask-Aware:** Handles missing data via attention masking
- **Positional Encoding:** Sinusoidal encoding for temporal awareness
- **EMA:** Exponential moving average for stable predictions

### Optimized Hyperparameters

```python
# Model Architecture
d_model = 512              # Transformer dimension
nhead = 8                  # Attention heads
enc_layers = 6             # Transformer layers
lstm_hidden = 256          # LSTM hidden size
lstm_layers = 2            # LSTM layers
dropout = 0.15             # Dropout rate

# Training Configuration
epochs = 100               # Training epochs
batch_size = 32            # Batch size
lr = 3e-4                  # Learning rate (optimized for target scale)
weight_decay = 1e-4        # L2 regularization
grad_clip = 0.5            # Gradient clipping
ema_decay = 0.9999         # EMA decay rate
patience = 15              # Early stopping patience

# Loss Function
loss = MAE (L1Loss)        # Better for small target values
```

## 📈 Training Results

### Latest Training Run (trainingv2)

- **Training Time:** 26.1 minutes (100 epochs)
- **Model Parameters:** 22,278,401
- **Best Validation Loss:** 0.1305 (MAE)
- **Directional Accuracy:** 48.92%
- **Training Loss:** 0.0084 (final)

### Performance Metrics

| Metric               | Value  | Baseline      |
| -------------------- | ------ | ------------- |
| Validation MAE       | 0.1304 | 0.0082 (zero) |
| Directional Accuracy | 48.92% | 50% (random)  |
| Pearson Correlation  | 0.0185 | 0.0           |
| Spearman Correlation | 0.0249 | 0.0           |
| Hit Rate (0.1%)      | 2.15%  | -             |

**Note:** The model is still learning but requires further optimization to beat trivial baselines. The training infrastructure and data pipeline are fully functional.

## 🔧 Advanced Usage

### Custom Training Configuration

```bash
# Memory-efficient training with feature subsampling
python train_optimized_model.py \
    --epochs 100 \
    --feature-subsample 2000 \
    --batch-size 32 \
    --lr 3e-4

# Faster convergence with higher learning rate
python train_optimized_model.py \
    --epochs 50 \
    --lr 1e-3 \
    --patience 10

# Small model for quick experiments
python train_optimized_model.py \
    --small-config \
    --epochs 30 \
    --feature-subsample 1000
```

### Available Command-Line Arguments

```
--epochs              Number of training epochs (default: 100)
--batch-size          Batch size (default: 32)
--lr                  Learning rate (default: 3e-4)
--weight-decay        Weight decay (default: 1e-4)
--grad-clip           Gradient clipping (default: 0.5)
--d-model             Transformer dimension (default: 512)
--nhead               Attention heads (default: 8)
--enc-layers          Transformer layers (default: 6)
--lstm-hidden         LSTM hidden size (default: 256)
--lstm-layers         LSTM layers (default: 2)
--dropout             Dropout rate (default: 0.15)
--patience            Early stopping patience (default: 15)
--ema-decay           EMA decay rate (default: 0.9999)
--feature-subsample   Subsample features (e.g., 1000, 2000)
--small-config        Use small model config for ablation
--amp                 Enable automatic mixed precision
```

## 📊 Dashboard Features

The web dashboard provides real-time monitoring of training experiments:

- **Experiment List:** View all training runs with metadata
- **Training Curves:** Interactive loss plots (train/val)
- **Evaluation Predictions:** Scatter plots of predicted vs actual returns
- **Daily Metrics:** Time series of cumulative returns and directional accuracy
- **Summary KPIs:** Aggregated performance metrics

## 🔍 Data Pipeline

### 1. Data Collection

```bash
python src/data_collection/fetch_stock_data.py
```

- Fetches historical data for 117 stocks/ETFs
- Saves to `data/raw/`

### 2. Technical Indicators

```bash
python src/data_collection/data_processing/add_technical_indicators.py
```

- Adds 36 technical indicators per stock
- Saves to `data/processed/`

### 3. Sequence Creation

```bash
python src/data_collection/data_processing/create_sequences.py
```

- Creates 90-day sequences with next-day targets
- Saves to `data/sequences_full/`

### 4. Normalization & Splitting

```bash
python src/data_collection/data_processing/normalize_and_split_with_cleanup.py
```

- Per-sequence z-score normalization
- 70/15/15 train/val/test split
- Saves to `data/normalized_sequences_70_15_15/`

## 🧪 Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest src/model/tests/test_dataset_smoke.py

# Run with coverage
pytest --cov=src --cov-report=html
```

## 🐛 Troubleshooting

### MPS Device Issues (Apple Silicon)

The model automatically handles MPS compatibility by skipping attention masking on MPS devices.

### Memory Issues

Use feature subsampling to reduce memory usage:

```bash
python train_optimized_model.py --feature-subsample 1000
```

### Slow Training

- Reduce batch size: `--batch-size 16`
- Use feature subsampling: `--feature-subsample 2000`
- Enable AMP: `--amp` (CUDA only)

## 📝 Key Improvements & Fixes

### Recent Optimizations (v2)

1. **Fixed scheduler misconfiguration** - Learning rate now properly warms up and decays
2. **Optimized hyperparameters** - Tuned for target scale (~0.014 log returns)
3. **Added MAE loss** - Better for small target values than MSE
4. **Fixed EMA evaluation** - Properly applies EMA weights during validation
5. **Added baseline metrics** - Zero and mean baselines for sanity checking
6. **MPS compatibility** - Works on Apple Silicon without CPU fallback
7. **Enhanced logging** - Distribution statistics and baseline comparisons

## 🎯 Future Improvements

1. **Model Architecture:**

   - Add attention mechanisms between Transformer and LSTM
   - Experiment with different positional encodings
   - Try multi-task learning (predict multiple horizons)

2. **Data & Features:**

   - Add sentiment analysis from news/social media
   - Include macroeconomic indicators
   - Experiment with different sequence lengths

3. **Training:**

   - Implement curriculum learning
   - Add adversarial training for robustness
   - Experiment with different loss functions (Huber, quantile)

4. **Evaluation:**
   - Add backtesting framework
   - Implement walk-forward validation
   - Calculate transaction costs and slippage

## 📚 References

- **Transformer Architecture:** "Attention Is All You Need" (Vaswani et al., 2017)
- **LSTM:** "Long Short-Term Memory" (Hochreiter & Schmidhuber, 1997)
- **Financial ML:** "Advances in Financial Machine Learning" (López de Prado, 2018)

## 📄 License

This project is licensed under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please open an issue on GitHub.
