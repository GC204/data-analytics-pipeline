"""ML Model Tests"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os

from src.ml.model import MLModel


@pytest.fixture
def regression_data():
    """Create sample regression dataset."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "feature_1": np.random.randn(n),
        "feature_2": np.random.randn(n),
        "category": np.random.choice(["A", "B", "C"], n),
        "target": np.random.randn(n) * 10 + 50,
    })


@pytest.fixture
def classification_data():
    """Create sample classification dataset."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "feature_1": np.random.randn(n),
        "feature_2": np.random.randn(n),
        "category": np.random.choice(["A", "B"], n),
        "target": np.random.choice([0, 1], n),
    })


def test_train_regression(regression_data):
    """Test regression model training."""
    model = MLModel(model_type="regression")
    metrics = model.train(regression_data, "target")
    assert model.is_trained
    assert "r2" in metrics
    assert "mse" in metrics


def test_train_classification(classification_data):
    """Test classification model training."""
    model = MLModel(model_type="classification")
    metrics = model.train(classification_data, "target")
    assert model.is_trained
    assert "accuracy" in metrics


def test_predict(regression_data):
    """Test model prediction."""
    model = MLModel(model_type="regression")
    model.train(regression_data, "target")
    predictions = model.predict(regression_data.drop(columns=["target"]))
    assert len(predictions) == len(regression_data)


def test_save_load_model(regression_data):
    """Test model save and load."""
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        model_path = f.name

    try:
        model = MLModel(model_type="regression", model_path=model_path)
        model.train(regression_data, "target")
        model.save()

        # Load and verify
        model2 = MLModel(model_type="regression", model_path=model_path)
        assert model2.is_trained
        predictions = model2.predict(regression_data.drop(columns=["target"]))
        assert len(predictions) == len(regression_data)
    finally:
        os.unlink(model_path)