"""Streamlit Dashboard - Data Analytics & ML Visualization"""

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from typing import Optional

# Page config
st.set_page_config(
    page_title="Data Analytics Dashboard",
    page_icon="📊",
    layout="wide",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")


def api_get(endpoint: str) -> Optional[dict]:
    """Make GET request to API."""
    try:
        response = requests.get(f"{API_URL}{endpoint}", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception:
        return None


def api_post(endpoint: str, json: dict = None, files: dict = None) -> Optional[dict]:
    """Make POST request to API."""
    try:
        if files:
            response = requests.post(f"{API_URL}{endpoint}", files=files, timeout=30)
        else:
            response = requests.post(f"{API_URL}{endpoint}", json=json, timeout=30)
        if response.status_code in [200, 201]:
            return response.json()
        return None
    except Exception as e:
        st.error(f"API error: {str(e)}")
        return None


# Sidebar
st.sidebar.title("📊 Analytics Dashboard")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["Data Ingestion", "Data Overview", "Model Training", "Predictions"],
)

# ---- DATA INGESTION ----
if page == "Data Ingestion":
    st.title("📥 Data Ingestion")
    st.markdown("Upload a CSV file to ingest and process data.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        if st.button("Process Data", type="primary"):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
            result = api_post("/ingest", files=files)
            if result:
                st.success(f"✅ Processed {result['rows_processed']} rows")
                st.json(result["summary"])
            else:
                st.error("Failed to process data")

# ---- DATA OVERVIEW ----
elif page == "Data Overview":
    st.title("📈 Data Overview")

    summary = api_get("/summary")
    if summary:
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", summary["row_count"])
        col2.metric("Columns", summary["column_count"])
        col3.metric("Missing Values", sum(summary["missing_values"].values()))

        st.subheader("Column Types")
        dtype_df = pd.DataFrame(
            list(summary["dtypes"].items()), columns=["Column", "Type"]
        )
        st.dataframe(dtype_df, use_container_width=True)

        st.subheader("Missing Values")
        missing_df = pd.DataFrame(
            list(summary["missing_values"].items()), columns=["Column", "Missing Count"]
        )
        missing_df = missing_df[missing_df["Missing Count"] > 0]
        if not missing_df.empty:
            fig = px.bar(
                missing_df, x="Column", y="Missing Count",
                title="Missing Values by Column"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No missing values in the dataset")
    else:
        st.info("No data available. Please ingest data first.")

# ---- MODEL TRAINING ----
elif page == "Model Training":
    st.title("🤖 Model Training")

    col1, col2 = st.columns(2)
    with col1:
        target_column = st.text_input("Target Column Name")
    with col2:
        model_type = st.selectbox("Model Type", ["regression", "classification"])

    if st.button("Train Model", type="primary"):
        if not target_column:
            st.error("Please enter a target column name")
        else:
            result = api_post("/train", json={
                "target_column": target_column,
                "model_type": model_type,
            })
            if result:
                st.success("✅ Model trained successfully")
                st.json(result["metrics"])
            else:
                st.error("Training failed")

    # Model status
    status = api_get("/model/status")
    if status:
        st.subheader("Model Status")
        if status["trained"]:
            st.success(f"✅ Model trained: {status['model_type']}")
            st.write(f"Features: {', '.join(status.get('feature_columns', []))}")
            st.write(f"Target: {status.get('target_column')}")
        else:
            st.warning("⚠️ No model trained yet")

# ---- PREDICTIONS ----
elif page == "Predictions":
    st.title("🔮 Make Predictions")

    status = api_get("/model/status")
    if not status or not status["trained"]:
        st.warning("⚠️ Please train a model first before making predictions")
    else:
        feature_columns = status.get("feature_columns", [])

        st.markdown("Enter feature values for prediction:")
        input_data = {}

        cols = st.columns(3)
        for i, col in enumerate(feature_columns):
            with cols[i % 3]:
                input_data[col] = st.number_input(
                    col, value=0.0, key=f"input_{col}"
                )

        if st.button("Predict", type="primary"):
            result = api_post("/predict", json={"data": input_data})
            if result:
                st.success(f"✅ Prediction: **{result['prediction']:.2f}**")
                st.write(f"Model: {result['model_type']}")
                st.write(f"Timestamp: {result['timestamp']}")