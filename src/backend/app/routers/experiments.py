from fastapi import APIRouter, HTTPException
from typing import List

from ..services.files import (
    list_experiments,
    list_runs,
    load_history,
    load_eval_predictions,
    load_daily_metrics,
    load_summary_metrics,
)
from ..schemas import (
    ExperimentResponse,
    RunResponse,
    HistoryPoint,
    EvalPoint,
    DailyPoint,
    SummaryKPIs,
)


router = APIRouter()


@router.get("/experiments", response_model=List[ExperimentResponse])
def get_experiments():
    return list_experiments()


@router.get("/experiments/{exp_id}/runs", response_model=List[RunResponse])
def get_runs(exp_id: str):
    return list_runs(exp_id)


@router.get("/experiments/{exp_id}/runs/{run_id}/history", response_model=List[HistoryPoint])
def get_history(exp_id: str, run_id: str):
    data = load_history(exp_id, run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="history.csv not found")
    return data


@router.get("/experiments/{exp_id}/runs/{run_id}/eval_predictions", response_model=List[EvalPoint])
def get_eval_predictions(exp_id: str, run_id: str):
    data = load_eval_predictions(exp_id, run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="eval_predictions.csv not found")
    return data


@router.get("/experiments/{exp_id}/runs/{run_id}/daily", response_model=List[DailyPoint])
def get_daily_metrics(exp_id: str, run_id: str):
    data = load_daily_metrics(exp_id, run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="daily_metrics.csv not found")
    return data


@router.get("/experiments/{exp_id}/runs/{run_id}/summary", response_model=SummaryKPIs)
def get_summary(exp_id: str, run_id: str):
    data = load_summary_metrics(exp_id, run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="metrics.json not found")
    return data


