"""ETL Pipeline - Extract, Transform, Load"""

import logging
from typing import Optional, Dict, Any
from datetime import datetime

import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)


class ETLPipeline:
    """End-to-end ETL pipeline for data analytics."""

    def __init__(self, db_url: str):
        self.db_url = db_url
        self.engine = create_engine(db_url)
        self.df: Optional[pd.DataFrame] = None

    def extract(self, file_path: str) -> pd.DataFrame:
        """Extract data from CSV file."""
        logger.info(f"Extracting data from {file_path}")
        if file_path.endswith(".csv"):
            self.df = pd.read_csv(file_path)
        elif file_path.endswith(".parquet"):
            self.df = pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")

        logger.info(f"Extracted {len(self.df)} rows, {len(self.df.columns)} columns")
        return self.df

    def transform(self) -> pd.DataFrame:
        """Clean and transform data."""
        if self.df is None:
            raise ValueError("No data loaded. Call extract() first.")

        logger.info("Starting data transformation")

        # Remove duplicates
        initial_count = len(self.df)
        self.df = self.df.drop_duplicates()
        logger.info(f"Removed {initial_count - len(self.df)} duplicate rows")

        # Handle missing values
        for col in self.df.columns:
            if self.df[col].dtype in ["int64", "float64"]:
                self.df[col] = self.df[col].fillna(self.df[col].median())
            else:
                self.df[col] = self.df[col].fillna("Unknown")

        # Standardize column names
        self.df.columns = (
            self.df.columns.str.lower()
            .str.replace(" ", "_")
            .str.replace("-", "_")
            .str.replace(r"[^\w_]", "", regex=True)
        )

        # Add processed timestamp
        self.df["processed_at"] = datetime.utcnow()

        logger.info(f"Transformation complete: {len(self.df)} rows, {len(self.df.columns)} columns")
        return self.df

    def load(self, table_name: str = "processed_data") -> None:
        """Load transformed data to database."""
        if self.df is None:
            raise ValueError("No data loaded. Call extract() and transform() first.")

        logger.info(f"Loading data to table: {table_name}")
        self.df.to_sql(table_name, self.engine, if_exists="replace", index=False)
        logger.info(f"Loaded {len(self.df)} rows to {table_name}")

    def run(self, file_path: str, table_name: str = "processed_data") -> Dict[str, Any]:
        """Run complete ETL pipeline."""
        self.extract(file_path)
        self.transform()
        self.load(table_name)

        return {
            "rows_processed": len(self.df),
            "columns": list(self.df.columns),
            "table": table_name,
        }


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate summary statistics for a dataframe."""
    desc = df.describe()
    # Replace NaN/Inf with None for JSON compliance
    desc = desc.replace([float('inf'), float('-inf')], None)
    desc = desc.where(pd.notnull(desc), None)

    return {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "numeric_summary": desc.to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {},
    }