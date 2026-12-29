"""API Tests"""

import pytest
from fastapi.testclient import TestClient
import pandas as pd
import tempfile
import os

from src.api.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def csv_file():
    """Create temporary CSV file."""
    df = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],
        "age": [25, 30, 35, 40, 45],
        "purchase_amount": [100.0, 200.0, 150.0, 300.0, 250.0],
        "category": ["A", "B", "A", "C", "B"],
    })
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f.name, index=False)
        yield f.name
    os.unlink(f.name)


def test_health(client):
    """Test health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_model_status(client):
    """Test model status endpoint."""
    response = client.get("/model/status")
    assert response.status_code == 200
    assert "trained" in response.json()


def test_ingest_csv(client, csv_file):
    """Test data ingestion."""
    with open(csv_file, "rb") as f:
        response = client.post("/ingest", files={"file": ("test.csv", f, "text/csv")})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["rows_processed"] == 5


def test_summary(client, csv_file):
    """Test getting data summary."""
    with open(csv_file, "rb") as f:
        client.post("/ingest", files={"file": ("test.csv", f, "text/csv")})

    response = client.get("/summary")
    assert response.status_code == 200
    assert "row_count" in response.json()


def test_predict_without_training(client):
    """Test prediction without trained model returns error."""
    response = client.post("/predict", json={"data": {"age": 30, "purchase_amount": 100.0, "category": "A"}})
    assert response.status_code == 400