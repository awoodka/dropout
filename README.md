# dropout

This was an overly ambitious personal project. I wanted a trading indicator, and I tried to get there by
training a Transformer-LSTM to predict tomorrow's return for SPY (the S&P 500 ETF) from the last 90 trading days of about 120
stocks and ETFs. It didn't work. The best run I recorded did worse than a model that always predicts zero.
I've archived it and kept the code as a record of the attempt. The price data isn't included, so it won't
run from a fresh clone unless you bring your own.

## What it predicts

The target is SPY's next-day log return, `log(adj_close[t+1] / adj_close[t])`. Every other ticker is only
an input. Each example is a 90-day window of one merged daily table with 27 columns per ticker (open, high,
low, close, adjusted close, volume and 21 technical indicators), 3,240 columns in all, plus a 0/1 mask that
marks which values were missing. The model sees the features and the mask side by side, so a full input is
90 × 6,480.

## Result

These numbers are from my last training run (`trainingv2`, 100 epochs, about 26 minutes). The run's files
aren't in the repo, so they're notes rather than something you can reproduce here.

| | Model | Baseline |
|---|---|---|
| Validation MAE | 0.1305 | 0.0082 (always predict 0) |
| Directional accuracy | 48.92% | 50% (coin flip) |
| Pearson correlation | 0.0185 | 0 |

Training loss ended at 0.0084, close to the 0.0082 you'd get on validation by predicting zero, so even the
live weights probably hadn't learned much. Validation, scored with the averaged weights described below, was about 16 times worse
than predicting zero. Reading the code again later, these are the things I'd check first:

- Validation, the best checkpoint and early stopping all use an exponential moving average of the weights
  with decay 0.9999 (`src/model/train/trainer.py:222`). The average starts as a copy of the randomly
  initialized model (`src/model/train/ema.py:19`), has no bias correction, and is updated once per batch.
  With 868 training windows at batch size 32 that's 28 updates per epoch, about 2,800 over 100 epochs, and
  0.9999^2800 ≈ 0.76. So roughly three quarters of every validated weight was still the random
  initialization, which alone could explain the gap between training and validation loss.
- Normalization writes -999 back into every missing slot, and the dataset passes it straight into the
  input projection. The mask says which values are fake, but the -999s are still there.
- The recorded run seems to have used a random 2,000 of the 3,240 features (`--feature-subsample 2000`).
  Its parameter count, 22,278,401, only works out with 4,000 inputs; the full 6,480 gives 23,548,161.

## Model

```
input  [B, 90, 2F]    features + missing-value masks (2F = 6,480 with every feature)
  -> Linear to 512
  -> sinusoidal positional encoding + dropout
  -> Transformer encoder: 6 layers, 8 heads, GELU, post-norm
  -> LSTM: 2 layers, 256 hidden
  -> output at the last timestep that isn't padding
  -> LayerNorm + Linear
output [B]            predicted log return
```

A timestep counts as padding when more than half its values are missing. Training uses L1 loss, AdamW (lr
3e-4, weight decay 1e-4, none on biases or LayerNorm), a cosine schedule with 10% warmup stepped per batch,
gradient clipping at 0.5 and early stopping with patience 15. The attention padding mask is skipped on
Apple Silicon (MPS), and `--amp` only does anything on CUDA. `--small-config` swaps in a much smaller model
for ablations (d_model 128, 2 encoder layers, 1 LSTM layer, dropout 0.3).

## Pipeline

The script I used to download prices isn't in the repo. Everything after it expects one CSV per ticker in
`data/raw/`, named after the ticker (e.g. `SPY.US.csv`), with `date, open, high, low, close,
adjusted_close, volume` columns.

1. `merge_market_data.py` aligns every CSV by date from 2000-01-01 on and fills gaps with -999.
2. `add_technical_indicators.py` adds 21 indicators per ticker with the `ta` library: EMA 10/50/200, SMA
   50/200, MACD (line, signal, histogram), VWAP, RSI, stochastic %K/%D, 10-day momentum, ATR, Bollinger
   bands, MFI, Chaikin money flow and chandelier exits.
3. `create_sequences_minimal.py` cuts a 90-day window every 5 days and saves each one as an `.npz` with the
   data, mask and target.
4. `normalize_and_split_with_cleanup.py` z-scores each column within each window, then splits the windows
   chronologically 70/15/15 with an 18-window gap between splits, so training windows share no days with
   validation windows.
5. `train_optimized_model.py` trains and writes `best.pt`, `history.csv`, `eval_predictions.csv` and
   `daily_metrics.csv` to `experiments/v1/trainingvN/`.

## Dashboard

`src/backend` (FastAPI) reads a finished run's CSVs from `experiments/`, and `src/frontend` (React, Vite,
Recharts) plots the loss curves, predicted against actual returns, and daily metrics. It only shows a run
after training ends. Most of the daily view is misleading, though. `daily_metrics.csv` puts the validation
predictions on made-up trading dates starting 2024-01-02. The "benchmark" line is a random walk
(`0.0005 + N(0, 0.01)` a day, `train_optimized_model.py:232`). "Cumulative return" is the running sum of
predicted returns, and the 90-day Sharpe tile is computed from actual market returns, so it says nothing
about the model.

## Running it

With your own CSVs in `data/raw/`:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt -r src/backend/requirements.txt ta psutil scipy

python src/data_collection/data_processing/merge_market_data.py
python src/data_collection/data_processing/add_technical_indicators.py
python src/data_collection/data_processing/create_sequences_minimal.py \
    --input data/processed/market_data_with_indicators.csv --output-dir data/sequences_full
python src/data_collection/data_processing/normalize_and_split_with_cleanup.py \
    --input-dir data/sequences_full --output-dir data/normalized_sequences_70_15_15
python train_optimized_model.py --feature-subsample 2000     # --help lists every option

# dashboard, in two terminals
cd src/backend && uvicorn app.main:app --reload --port 8000
cd src/frontend && npm install && npm run dev                # http://localhost:5173
```

`requirements.txt` also installs a few things nothing imports (yfinance, jupyter, seaborn, torchvision).

For tests, `pytest src/model/tests` runs the model's forward-pass checks, which pass. The dataset tests in
the same folder exercise an older loader (`dataset_npz.py`) that training doesn't use, and 8 of them fail.
The backend tests expect one specific local run (`run_1727820000000`), and the Vitest tests in
`src/frontend` no longer match the components, so neither passes on a fresh clone.
