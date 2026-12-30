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
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")

# Try multiple possible API URLs for Docker/local flexibility
API_URLS = [
    os.getenv("API_URL", "http://localhost:8000"),
    "http://api:8000",
    "http://host.docker.internal:8000",
    "http://127.0.0.1:8000",
]
# Remove duplicates while preserving order
API_URLS = list(dict.fromkeys(API_URLS))

# Detect which API URL works
ACTIVE_API_URL = None


def _detect_api_url() -> str:
    """Find the first API URL that responds."""
    global ACTIVE_API_URL
    if ACTIVE_API_URL is not None:
        return ACTIVE_API_URL
    for url in API_URLS:
        try:
            response = requests.get(f"{url}/health", timeout=3)
            if response.status_code == 200:
                ACTIVE_API_URL = url
                return url
        except Exception:
            continue
    # Fall back to first option even if unreachable (error will show)
    ACTIVE_API_URL = API_URLS[0]
    return ACTIVE_API_URL


def api_get(endpoint: str) -> Optional[dict]:
    """Make GET request to API."""
    url = _detect_api_url()
    try:
        response = requests.get(f"{url}{endpoint}", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception:
        return None


def api_post(endpoint: str, json: dict = None, files: dict = None) -> Optional[dict]:
    """Make POST request to API."""
    url = _detect_api_url()
    try:
        if files:
            response = requests.post(f"{url}{endpoint}", files=files, timeout=30)
        else:
            response = requests.post(f"{url}{endpoint}", json=json, timeout=30)
        if response.status_code in [200, 201]:
            return response.json()
        return None
    except Exception as e:
        st.error(f"API error at {url}: {str(e)}")
        return None


# Initialize session state
if "data_ingested" not in st.session_state:
    st.session_state.data_ingested = False
if "summary" not in st.session_state:
    st.session_state.summary = None
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False


# Sidebar navigation
st.sidebar.title("📊 Analytics Dashboard")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["1️⃣ Data Ingestion", "2️⃣ Data Overview", "3️⃣ Model Training", "4️⃣ Predictions"],
)

# Detect which API URL is active
active_api = _detect_api_url()

st.sidebar.markdown("### 🔗 API Connection")
if active_api:
    st.sidebar.success(f"✅ Connected: {active_api}")
else:
    st.sidebar.error("❌ No API connection")
    st.sidebar.info(f"Tried: {', '.join(API_URLS)}")

st.sidebar.markdown("---")
st.sidebar.markdown("### Pipeline Progress")
progress_steps = [
    ("1️⃣ Data Ingestion", st.session_state.data_ingested),
    ("2️⃣ Data Overview", st.session_state.data_ingested),
    ("3️⃣ Model Training", st.session_state.model_trained),
    ("4️⃣ Predictions", st.session_state.model_trained),
]
for step_name, completed in progress_steps:
    icon = "✅" if completed else "⏳"
    st.sidebar.write(f"{icon} {step_name}")

st.sidebar.markdown("---")


# ============================================================
# PAGE 1: DATA INGESTION
# ============================================================
if page == "1️⃣ Data Ingestion":
    st.title("📥 Step 1: Data Ingestion")
    st.markdown("Upload a CSV file to ingest and process data through the ETL pipeline.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        if st.button("Process Data", type="primary", use_container_width=True):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
            result = api_post("/ingest", files=files)
            if result:
                st.session_state.data_ingested = True
                st.session_state.summary = result.get("summary")
                st.success(f"✅ Successfully processed **{result['rows_processed']} rows** with **{len(result['columns'])} columns**")
                st.balloons()
                st.info("👉 **Next:** Go to '2️⃣ Data Overview' to explore your data, then train a model and make predictions.")
            else:
                st.error("❌ Failed to process data. Please check your CSV file and try again.")

    # Show existing data status
    if st.session_state.data_ingested:
        st.markdown("---")
        st.success("✅ Data has been ingested. You can now proceed to the next steps.")
        if st.session_state.summary:
            with st.expander("View last ingestion summary"):
                st.json(st.session_state.summary)

# ============================================================
# PAGE 2: DATA OVERVIEW
# ============================================================
elif page == "2️⃣ Data Overview":
    st.title("📈 Step 2: Data Overview")

    if not st.session_state.data_ingested:
        st.warning("⚠️ Please ingest data first in '1️⃣ Data Ingestion'.")
    else:
        summary = st.session_state.summary or api_get("/summary")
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
                st.info("✅ No missing values in the dataset")

        st.markdown("---")
        st.info("👉 **Next:** Go to '3️⃣ Model Training' to train an ML model on your data.")

# ============================================================
# PAGE 3: MODEL TRAINING
# ============================================================
elif page == "3️⃣ Model Training":
    st.title("🤖 Step 3: Model Training")

    if not st.session_state.data_ingested:
        st.warning("⚠️ Please ingest data first in '1️⃣ Data Ingestion'.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            target_column = st.text_input("Target Column Name", help="Enter the name of the column you want to predict")
        with col2:
            model_type = st.selectbox("Model Type", ["regression", "classification"])

        if st.button("Train Model", type="primary", use_container_width=True):
            if not target_column:
                st.error("Please enter a target column name")
            else:
                result = api_post("/train", json={
                    "target_column": target_column,
                    "model_type": model_type,
                })
                if result:
                    st.session_state.model_trained = True
                    st.success("✅ Model trained successfully!")
                    st.json(result["metrics"])
                    st.info("👉 **Next:** Go to '4️⃣ Predictions' to make predictions on new data.")
                else:
                    st.error("❌ Training failed. Possible causes:")
                    st.write("• No data has been ingested yet — go to '1️⃣ Data Ingestion' first")
                    st.write("• The target column name doesn't exist in the uploaded data")
                    st.write("• Column names are lowercased with underscores (e.g., 'purchase_amount')")
                    st.write("• Check the API server logs for detailed error messages")

        # Model status
        status = api_get("/model/status")
        if status and status["trained"]:
            st.markdown("---")
            st.success(f"✅ Model trained: **{status['model_type']}**")
            st.write(f"**Features:** {', '.join(status.get('feature_columns', []))}")
            st.write(f"**Target:** {status.get('target_column')}")

# ============================================================
# PAGE 4: PREDICTIONS
# ============================================================
elif page == "4️⃣ Predictions":
    st.title("🔮 Step 4: Make Predictions")

    status = api_get("/model/status")
    if not status or not status["trained"]:
        st.warning("⚠️ Please train a model first in '3️⃣ Model Training'.")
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

        if st.button("Predict", type="primary", use_container_width=True):
            result = api_post("/predict", json={"data": input_data})
            if result:
                st.success(f"✅ **Predicted value: {result['prediction']:.2f}**")
                st.write(f"Model: {result['model_type']}")
                st.write(f"Timestamp: {result['timestamp']}")

        st.markdown("---")
        st.info("🔄 You can go back to any step to re-ingest data, retrain, or make new predictions.")