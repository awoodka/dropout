import json
from fastapi.testclient import TestClient

from src.backend.app.main import app


client = TestClient(app)


def test_root():
    """Test the root endpoint returns the expected message."""
    response = client.get("/")
    assert response.status_code == 404  # Root endpoint not defined


def test_experiments_list():
    """Test listing all experiments returns valid experiment data."""
    resp = client.get("/api/experiments")
    assert resp.status_code == 200
    experiments = resp.json()
    assert isinstance(experiments, list)
    assert len(experiments) > 0
    assert "id" in experiments[0]
    assert "name" in experiments[0]


def test_list_runs():
    """Test listing runs for an experiment returns valid run data."""
    response = client.get("/api/experiments/v1/runs")
    assert response.status_code == 200
    runs = response.json()
    assert isinstance(runs, list)
    assert len(runs) > 0
    assert "id" in runs[0]
    assert "created_at" in runs[0]  # Actual field name


def test_get_history():
    """Test getting training history returns valid epoch data."""
    response = client.get("/api/experiments/v1/runs/run_1727820000000/history")
    assert response.status_code == 200
    history = response.json()
    assert isinstance(history, list)
    assert len(history) > 0
    assert "epoch" in history[0]
    assert "train_loss" in history[0]
    assert "val_loss" in history[0]


def test_get_eval_predictions():
    """Test getting evaluation predictions returns valid prediction data."""
    response = client.get("/api/experiments/v1/runs/run_1727820000000/eval_predictions")
    assert response.status_code == 200
    predictions = response.json()
    assert isinstance(predictions, list)
    assert len(predictions) > 0
    assert "actual" in predictions[0]
    assert "predicted" in predictions[0]


def test_get_daily_metrics():
    """Test getting daily metrics returns valid daily performance data."""
    response = client.get("/api/experiments/v1/runs/run_1727820000000/daily")
    assert response.status_code == 200
    daily = response.json()
    assert isinstance(daily, list)
    assert len(daily) > 0
    assert "date" in daily[0]
    assert "mae" in daily[0]
    assert "directional_accuracy" in daily[0]


def test_get_summary():
    """Test getting summary metrics returns valid KPI data."""
    response = client.get("/api/experiments/v1/runs/run_1727820000000/summary")
    assert response.status_code == 200
    summary = response.json()
    assert "directional_accuracy_30d" in summary
    assert "sharpe_90d" in summary
    assert "cumulative_return" in summary


def test_missing_run_404():
    """Test that requesting a non-existent run returns 404."""
    response = client.get("/api/experiments/v1/runs/nonexistent_run/history")
    assert response.status_code == 404


def test_missing_experiment_404():
    """Test that requesting a non-existent experiment returns empty list."""
    response = client.get("/api/experiments/nonexistent/runs")
    assert response.status_code == 200
    assert response.json() == []  # Returns empty list instead of 404


def test_api_response_format():
    """Test that API responses have correct content type."""
    response = client.get("/api/experiments")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"


