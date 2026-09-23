# src/model

The model code for dropout. See the [root README](../../README.md) for what the project was, how it did,
and how to run the pipeline. Training starts from `train_optimized_model.py` at the repo root, which
imports everything below as `src.model.*`, so run it from the root.

- `models/translstm.py`: the Transformer encoder → LSTM → LayerNorm + Linear model. Its constructor
  defaults are the small config (d_model 128, 4 heads, 2 encoder layers, 128 LSTM hidden, 1 LSTM layer);
  `train_optimized_model.py` passes the larger ones (512, 8, 6, 256, 2).
- `models/posenc.py`: sinusoidal positional encoding.
- `data/dataset_real.py`: the loader training uses. It reads the normalized `.npz` windows, joins
  features and masks into `[90, 2F]`, can subsample features, and marks a timestep as padding when more
  than half its values are missing.
- `data/dataset_npz.py`: an older loader. Only the tests use it.
- `data/embargo.py`: empty. The embargo between splits happens in
  `src/data_collection/data_processing/normalize_and_split_with_cleanup.py`.
- `train/trainer.py`: the training loop (gradient clipping, optional AMP on CUDA, EMA, early stopping,
  per-batch LR steps) and the CSVs the dashboard reads.
- `train/ema.py`, `earlystop.py`, `optim.py` (AdamW, no weight decay on biases or LayerNorm), `sched.py`
  (cosine with linear warmup), `metrics.py` (MAE, directional accuracy, Pearson/Spearman, hit rate and a
  few others).

Loss is L1 (set in `train_optimized_model.py`), and AMP is off unless you pass `--amp`.

The scripts in `scripts/` are leftovers. `evaluate.py` and `infer_after_close.py` import a `config` module
that no longer exists, `train_with_dashboard.py` writes sample daily metrics instead of real ones, and
`plot_training_curves.py` plots a run's `history.csv`.

`tests/test_forward_smoke.py` passes. `test_dataset_smoke.py` and `test_simple_integration.py` target
`dataset_npz.py` and currently fail.
