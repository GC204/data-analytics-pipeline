"""FastAPI Application - Model Serving"""

import logging
import os
from typing import Optional, Dict, Any, List
from datetime import datetime

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np

from src.etl.pipeline import ETLPipeline, get_data_summary
from src.ml.model import MLModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Data Analytics & ML API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
ml_model: Optional[MLModel] = None
etl_pipeline: Optional[ETLPipeline] = None
last_summary: Optional[Dict[str, Any]] = None


class PredictionRequest(BaseModel):
    """Request model for single prediction."""
    data: Dict[str, Any] = Field(..., description="Input features for prediction")


class PredictionResponse(BaseModel):
    """Response model for prediction."""
    prediction: float
    model_type: str
    timestamp: str

    model_config = {"protected_namespaces": ()}


class TrainingRequest(BaseModel):
    """Request model for training."""
    target_column: str = Field(..., description="Name of target column")
    model_type: str = Field(default="regression", description="regression or classification")

    model_config = {"protected_namespaces": ()}


class TrainingResponse(BaseModel):
    """Response model for training."""
    status: str
    metrics: Dict[str, Any]
    model_type: str
    rows_trained: int

    model_config = {"protected_namespaces": ()}


class IngestResponse(BaseModel):
    """Response model for data ingestion."""
    status: str
    rows_processed: int
    columns: List[str]
    table: str
    summary: Dict[str, Any]


@app.on_event("startup")
async def startup():
    """Initialize on startup."""
    global ml_model
    db_url = os.getenv("DB_URL", "sqlite:///./analytics.db")
    global etl_pipeline
    etl_pipeline = ETLPipeline(db_url)

    model_path = os.getenv("MODEL_PATH", "./models/trained_model.pkl")
    ml_model = MLModel(model_path=model_path)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "data-analytics-api"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_data(file: UploadFile = File(...)):
    """Ingest and process a data file."""
    global etl_pipeline, last_summary

    if not etl_pipeline:
        raise HTTPException(status_code=500, detail="ETL pipeline not initialized")

    # Save uploaded file temporarily
    temp_path = f"/tmp/{file.filename}"
    with open(temp_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        result = etl_pipeline.run(temp_path, table_name="processed_data")
        last_summary = get_data_summary(etl_pipeline.df)

        return IngestResponse(
            status="success",
            rows_processed=result["rows_processed"],
            columns=result["columns"],
            table=result["table"],
            summary=last_summary,
        )
    except Exception as e:
        logger.error(f"Ingestion failed: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/train", response_model=TrainingResponse)
async def train_model(request: TrainingRequest):
    """Train ML model on processed data."""
    global ml_model, etl_pipeline

    if not ml_model:
        raise HTTPException(status_code=500, detail="ML model not initialized")

    if etl_pipeline is None or etl_pipeline.df is None:
        raise HTTPException(status_code=400, detail="No data available. Ingest data first.")

    if request.target_column not in etl_pipeline.df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Target column '{request.target_column}' not found in data",
        )

    # Regression requires numeric target
    if request.model_type == "regression":
        target_dtype = etl_pipeline.df[request.target_column].dtype
        if not pd.api.types.is_numeric_dtype(target_dtype):
            raise HTTPException(
                status_code=400,
                detail=f"Target column '{request.target_column}' is '{target_dtype}' (text). Regression requires a numeric column. Use classification instead.",
            )

    metrics = ml_model.train(etl_pipeline.df, request.target_column)
    ml_model.save()

    return TrainingResponse(
        status="success",
        metrics=metrics,
        model_type=request.model_type,
        rows_trained=len(etl_pipeline.df),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make a prediction on new data."""
    global ml_model

    if not ml_model or not ml_model.is_trained:
        raise HTTPException(status_code=400, detail="Model not trained. Train first.")

    try:
        df = pd.DataFrame([request.data])
        prediction = ml_model.predict(df)[0]

        return PredictionResponse(
            prediction=float(prediction),
            model_type=ml_model.model_type,
            timestamp=datetime.utcnow().isoformat(),
        )
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/summary")
async def get_summary():
    """Get data summary from last ingestion."""
    if last_summary is None:
        raise HTTPException(status_code=404, detail="No data summary available")
    return last_summary


@app.get("/model/status")
async def model_status():
    """Get model training status."""
    if not ml_model:
        return {"trained": False, "model_type": None}
    return {
        "trained": ml_model.is_trained,
        "model_type": ml_model.model_type,
        "feature_columns": ml_model.feature_columns,
        "target_column": ml_model.target_column,
    }