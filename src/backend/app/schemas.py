from pydantic import BaseModel
from typing import List, Optional


class ExperimentResponse(BaseModel):
    id: str
    name: str


class RunResponse(BaseModel):
    id: str
    path: str
    created_at: Optional[str] = None


class HistoryPoint(BaseModel):
    epoch: int
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None


class EvalPoint(BaseModel):
    actual: Optional[float] = None
    predicted: Optional[float] = None


class DailyPoint(BaseModel):
    date: str
    mae: Optional[float] = None
    directional_accuracy: Optional[float] = None
    cumulative_return: Optional[float] = None
    benchmark_return: Optional[float] = None


class SummaryKPIs(BaseModel):
    directional_accuracy_30d: Optional[float] = None
    sharpe_90d: Optional[float] = None
    cumulative_return: Optional[float] = None


