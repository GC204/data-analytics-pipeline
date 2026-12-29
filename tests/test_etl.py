"""ETL Pipeline Tests"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os

from src.etl.pipeline import ETLPipeline, get_data_summary


@pytest.fixture
def sample_data():
    """Create sample dataframe for testing."""
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],
        "age": [25, 30, 35, 40, 45],
        "purchase_amount": [100.0, 200.0, 150.0, 300.0, 250.0],
        "category": ["A", "B", "A", "C", "B"],
        "purchase_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
    })


@pytest.fixture
def csv_file(sample_data):
    """Create temporary CSV file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        sample_data.to_csv(f.name, index=False)
        yield f.name
    os.unlink(f.name)


def test_extract(csv_file):
    """Test data extraction from CSV."""
    pipeline = ETLPipeline("sqlite:///:memory:")
    df = pipeline.extract(csv_file)
    assert len(df) == 5
    assert list(df.columns) == ["customer_id", "age", "purchase_amount", "category", "purchase_date"]


def test_transform(csv_file):
    """Test data transformation."""
    pipeline = ETLPipeline("sqlite:///:memory:")
    pipeline.extract(csv_file)
    df = pipeline.transform()
    assert df.duplicated().sum() == 0
    assert df.isnull().sum().sum() == 0  # No missing values after transform


def test_load(csv_file):
    """Test data loading to database."""
    pipeline = ETLPipeline("sqlite:///:memory:")
    pipeline.extract(csv_file)
    pipeline.transform()
    pipeline.load(table_name="test_table")
    assert pipeline.df is not None


def test_run_pipeline(csv_file):
    """Test complete ETL pipeline."""
    pipeline = ETLPipeline("sqlite:///:memory:")
    result = pipeline.run(csv_file, table_name="test_table")
    assert result["rows_processed"] == 5
    assert result["table"] == "test_table"


def test_get_data_summary(sample_data):
    """Test data summary generation."""
    summary = get_data_summary(sample_data)
    assert summary["row_count"] == 5
    assert summary["column_count"] == 5
    assert "customer_id" in summary["columns"]