"""Evaluation metrics for forecasting."""

import numpy as np
import torch
from typing import Tuple, Dict, Any

try:
    from scipy.stats import pearsonr, spearmanr
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute directional accuracy (fraction of correct sign predictions).
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Directional accuracy between 0 and 1
    """
    if len(y_true) == 0:
        return 0.0
    
    signs_true = np.sign(y_true)
    signs_pred = np.sign(y_pred)
    
    correct = (signs_true == signs_pred).sum()
    total = len(y_true)
    
    return correct / total


def pearson_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Pearson correlation coefficient."""
    if len(y_true) < 2:
        return 0.0
    
    if HAS_SCIPY:
        corr, _ = pearsonr(y_true, y_pred)
        return corr if not np.isnan(corr) else 0.0
    else:
        # Fallback implementation
        return np.corrcoef(y_true, y_pred)[0, 1] if not np.isnan(np.corrcoef(y_true, y_pred)[0, 1]) else 0.0


def spearman_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Spearman rank correlation coefficient."""
    if len(y_true) < 2:
        return 0.0
    
    if HAS_SCIPY:
        corr, _ = spearmanr(y_true, y_pred)
        return corr if not np.isnan(corr) else 0.0
    else:
        # Fallback: compute on ranks manually
        ranks_true = np.argsort(np.argsort(y_true))
        ranks_pred = np.argsort(np.argsort(y_pred))
        return np.corrcoef(ranks_true, ranks_pred)[0, 1] if not np.isnan(np.corrcoef(ranks_true, ranks_pred)[0, 1]) else 0.0


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute bias (mean error)."""
    return np.mean(y_pred - y_true)


def sharpe_ratio(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Sharpe ratio for log return predictions.
    
    Args:
        y_true: True log returns
        y_pred: Predicted log returns
        
    Returns:
        Sharpe ratio (mean return / std return)
    """
    if len(y_true) == 0:
        return 0.0
    
    # Use predicted returns for Sharpe calculation
    mean_return = np.mean(y_pred)
    std_return = np.std(y_pred)
    
    if std_return == 0:
        return 0.0
    
    return mean_return / std_return


def information_ratio(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Information Ratio (excess return / tracking error).
    
    Args:
        y_true: True log returns
        y_pred: Predicted log returns
        
    Returns:
        Information ratio
    """
    if len(y_true) == 0:
        return 0.0
    
    excess_returns = y_pred - y_true
    mean_excess = np.mean(excess_returns)
    tracking_error = np.std(excess_returns)
    
    if tracking_error == 0:
        return 0.0
    
    return mean_excess / tracking_error


def hit_rate(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.001) -> float:
    """
    Compute hit rate (fraction of predictions within threshold of actual).
    
    Args:
        y_true: True log returns
        y_pred: Predicted log returns
        threshold: Threshold for "hit" (default: 0.1%)
        
    Returns:
        Hit rate between 0 and 1
    """
    if len(y_true) == 0:
        return 0.0
    
    hits = np.abs(y_true - y_pred) <= threshold
    return np.mean(hits)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute all forecasting metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary of metric name -> value
    """
    
    # Convert to numpy if needed
    if torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch.is_tensor(y_pred):
        y_pred = y_pred.detach().cpu().numpy()
    
    # Flatten arrays
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    metrics = {
        'mae': mean_absolute_error(y_true, y_pred),
        'directional_accuracy': directional_accuracy(y_true, y_pred),
        'pearson': pearson_correlation(y_true, y_pred),
        'spearman': spearman_correlation(y_true, y_pred),
        'bias': bias(y_true, y_pred),
        'sharpe': sharpe_ratio(y_true, y_pred),
        'information_ratio': information_ratio(y_true, y_pred),
        'hit_rate_0.1pct': hit_rate(y_true, y_pred, threshold=0.001)
    }
    
    return metrics


def format_metrics(metrics: Dict[str, float], prefix: str = "") -> str:
    """Format metrics dictionary for printing."""
    
    formatted = []
    for name, value in metrics.items():
        if prefix:
            name = f"{prefix}_{name}"
        formatted.append(f"{name}: {value:.4f}")
    
    return " | ".join(formatted)
