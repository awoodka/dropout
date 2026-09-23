import csv
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

from ..schemas import (
    ExperimentResponse,
    RunResponse,
    HistoryPoint,
    EvalPoint,
    DailyPoint,
    SummaryKPIs,
)


# Repo root: src/backend/app/services/files.py -> parents[4]
BASE_DIR = Path(__file__).resolve().parents[4]
EXPERIMENTS_DIR = BASE_DIR / "experiments"


def _safe_float(v: str) -> Optional[float]:
    try:
        if v is None or v == "" or v.lower() == "na" or v.lower() == "n/a":
            return None
        return float(v)
    except Exception:
        return None


def list_experiments() -> List[ExperimentResponse]:
    experiments: List[ExperimentResponse] = []
    if EXPERIMENTS_DIR.exists():
        for d in sorted(EXPERIMENTS_DIR.iterdir()):
            if d.is_dir():
                experiments.append(ExperimentResponse(id=d.name, name=d.name))
    return experiments


def list_runs(exp_id: str) -> List[RunResponse]:
    runs: List[RunResponse] = []
    exp_path = EXPERIMENTS_DIR / exp_id
    if not exp_path.exists():
        return runs
    for d in sorted(exp_path.iterdir(), reverse=True):
        if d.is_dir() and (d.name.startswith("run_") or d.name.startswith("training")):
            created = None
            if d.name.startswith("run_"):
                try:
                    ts = d.name.split("run_")[-1]
                    created = datetime.fromtimestamp(int(ts) / 1000).isoformat()
                except Exception:
                    pass
            else:
                # For training directories, use current time
                created = datetime.now().isoformat()
                pass
            runs.append(RunResponse(id=d.name, path=str(d), created_at=created))
    return runs


def _run_path(exp_id: str, run_id: str) -> Path:
    return EXPERIMENTS_DIR / exp_id / run_id


def load_history(exp_id: str, run_id: str) -> Optional[List[HistoryPoint]]:
    path = _run_path(exp_id, run_id) / "history.csv"
    if not path.exists():
        return None
    points: List[HistoryPoint] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            points.append(
                HistoryPoint(
                    epoch=int(row.get("epoch", len(points) + 1)),
                    train_loss=_safe_float(row.get("train_loss", row.get("train_mse"))),
                    val_loss=_safe_float(row.get("val_loss", row.get("val_mse"))),
                )
            )
    return points


def load_eval_predictions(exp_id: str, run_id: str) -> Optional[List[EvalPoint]]:
    path = _run_path(exp_id, run_id) / "eval_predictions.csv"
    if not path.exists():
        return None
    points: List[EvalPoint] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            points.append(
                EvalPoint(
                    actual=_safe_float(row.get("actual")),
                    predicted=_safe_float(row.get("predicted")),
                )
            )
    return points


def load_daily_metrics(exp_id: str, run_id: str) -> Optional[List[DailyPoint]]:
    path = _run_path(exp_id, run_id) / "daily_metrics.csv"
    if not path.exists():
        return None
    points: List[DailyPoint] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            points.append(
                DailyPoint(
                    date=row.get("date", ""),
                    mae=_safe_float(row.get("mae")),
                    directional_accuracy=_safe_float(row.get("directional_accuracy")),
                    cumulative_return=_safe_float(row.get("cumulative_return")),
                    benchmark_return=_safe_float(row.get("benchmark_return")),
                )
            )
    return points


def _rolling_sharpe(returns: List[Optional[float]], window: int) -> Optional[float]:
    vals = [r for r in returns[-window:] if r is not None]
    if len(vals) < 2:
        return None
    import math

    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    std = math.sqrt(max(var, 1e-12))
    if std == 0:
        return None
    sharpe = (mean / std) * (252 ** 0.5)
    return sharpe


def _directional_accuracy(values: List[Optional[float]]) -> Optional[float]:
    # values are daily sign correctness (1 or 0)
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def load_summary_metrics(exp_id: str, run_id: str) -> Optional[SummaryKPIs]:
    # Combine metrics.json plus rolling KPIs from daily_metrics.csv
    run_dir = _run_path(exp_id, run_id)
    metrics_path = run_dir / "metrics.json"
    daily_path = run_dir / "daily_metrics.csv"

    directional_accuracy_30d: Optional[float] = None
    sharpe_90d: Optional[float] = None
    cumulative_return: Optional[float] = None

    # Daily KPIs
    if daily_path.exists():
        da_vals: List[Optional[float]] = []
        returns: List[Optional[float]] = []
        cumrets: List[Optional[float]] = []
        with daily_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                da_vals.append(_safe_float(row.get("directional_accuracy")))
                # Try to read explicit daily_return, else compute from cumulative_return diff
                dr = _safe_float(row.get("daily_return"))
                cr = _safe_float(row.get("cumulative_return"))
                cumrets.append(cr)
                returns.append(dr)
                if cr is not None:
                    cumulative_return = cr
        # Backfill returns from cumulative diffs if needed
        if any(r is None for r in returns) and any(c is not None for c in cumrets):
            computed: List[Optional[float]] = []
            prev = None
            for c in cumrets:
                if c is None or prev is None:
                    computed.append(None)
                else:
                    computed.append(c - prev)
                prev = c if c is not None else prev
            # Merge explicit daily_return where present
            returns = [r if r is not None else computed[i] for i, r in enumerate(returns)]
        directional_accuracy_30d = _directional_accuracy(da_vals[-30:]) if da_vals else None
        sharpe_90d = _rolling_sharpe(returns, 90) if any(r is not None for r in returns) else None

    # metrics.json (optional)
    if metrics_path.exists():
        try:
            data = json.loads(metrics_path.read_text())
            # If file contains computed KPIs, they won't override the rolling ones
            cumulative_return = cumulative_return or _safe_float(str(data.get("cumulative_return")))
        except Exception:
            pass

    return SummaryKPIs(
        directional_accuracy_30d=directional_accuracy_30d,
        sharpe_90d=sharpe_90d,
        cumulative_return=cumulative_return,
    )


