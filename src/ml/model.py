"""ML Model - Training and Inference"""

import logging
import os
import joblib
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class MLModel:
    """ML model for prediction tasks."""

    def __init__(self, model_type: str = "regression", model_path: Optional[str] = None):
        self.model_type = model_type
        self.model_path = model_path or "models/trained_model.pkl"
        self.model = None
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_columns: list = []
        self.target_column: Optional[str] = None
        self.is_trained = False

        if model_path and os.path.exists(model_path):
            self.load()

    def prepare_features(
        self, df: pd.DataFrame, target_column: str, fit_encoders: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for training or inference."""
        df = df.copy()
        self.target_column = target_column

        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Encode categorical columns
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns
        for col in categorical_cols:
            if fit_encoders:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    # Handle unseen categories
                    X[col] = X[col].astype(str)
                    mask = ~X[col].isin(le.classes_)
                    X.loc[mask, col] = le.classes_[0]
                    X[col] = le.transform(X[col])
                else:
                    X[col] = 0

        # Convert datetime columns to numeric (timestamp) for sklearn compatibility
        datetime_cols = X.select_dtypes(include=["datetime64", "datetime64[ns]", "datetime64[us]"]).columns
        for col in datetime_cols:
            X[col] = X[col].astype("int64") // 10**9  # Convert to Unix timestamp seconds

        self.feature_columns = list(X.columns)
        return X.values, y.values

    def train(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Train the ML model."""
        logger.info(f"Training {self.model_type} model")

        X, y = self.prepare_features(df, target_column, fit_encoders=True)

        # Convert to numpy arrays to avoid PyArrow indexing issues with sklearn
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if self.model_type == "regression":
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
            self.model.fit(X_train, y_train)
            y_pred = self.model.predict(X_test)
            metrics = {
                "mse": float(mean_squared_error(y_test, y_pred)),
                "r2": float(r2_score(y_test, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            }
        else:
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.model.fit(X_train, y_train)
            y_pred = self.model.predict(X_test)
            metrics = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "report": classification_report(y_test, y_pred, output_dict=True),
            }

        self.is_trained = True
        logger.info(f"Training complete. Metrics: {metrics}")
        return metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Prepare features using existing encoders
        X = df.copy()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns
        for col in categorical_cols:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                X[col] = X[col].astype(str)
                mask = ~X[col].isin(le.classes_)
                X.loc[mask, col] = le.classes_[0]
                X[col] = le.transform(X[col])
            else:
                X[col] = 0

        # Convert datetime columns to numeric (timestamp) for sklearn compatibility
        datetime_cols = X.select_dtypes(include=["datetime64", "datetime64[ns]", "datetime64[us]"]).columns
        for col in datetime_cols:
            X[col] = X[col].astype("int64") // 10**9

        # Ensure same column order as training
        X = X[self.feature_columns]
        return self.model.predict(X.to_numpy(dtype=float))

    def save(self) -> None:
        """Save model to disk."""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        model_data = {
            "model": self.model,
            "label_encoders": self.label_encoders,
            "feature_columns": self.feature_columns,
            "target_column": self.target_column,
            "model_type": self.model_type,
            "is_trained": self.is_trained,
        }
        joblib.dump(model_data, self.model_path)
        logger.info(f"Model saved to {self.model_path}")

    def load(self) -> None:
        """Load model from disk."""
        model_data = joblib.load(self.model_path)
        self.model = model_data["model"]
        self.label_encoders = model_data["label_encoders"]
        self.feature_columns = model_data["feature_columns"]
        self.target_column = model_data["target_column"]
        self.model_type = model_data["model_type"]
        self.is_trained = model_data["is_trained"]
        logger.info(f"Model loaded from {self.model_path}")