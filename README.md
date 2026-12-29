# Data Analytics & ML Pipeline

[![Python CI](https://github.com/GC204/data-analytics-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/GC204/data-analytics-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

End-to-end data analytics and machine learning pipeline.

Ingest raw data → clean & transform → exploratory analysis → train ML model → serve predictions via API + Streamlit dashboard.

## 📊 Pipeline Overview

```
Raw Data → Ingest → Clean/Transform → EDA → Train Model → API → Dashboard
```

## 🚀 Quick Start

```bash
git clone https://github.com/GC204/data-analytics-pipeline.git
cd data-analytics-pipeline

# Copy environment variables
cp .env.example .env

# Start all services
docker compose up --build
```

| Service | URL |
|---------|-----|
| API (FastAPI) | `http://localhost:8000` (docs at `/docs`) |
| Dashboard (Streamlit) | `http://localhost:8501` |

## 📁 Project Structure

```
data-analytics-pipeline/
├── data/                 # Raw and processed datasets
├── notebooks/            # Jupyter notebooks for EDA
├── src/                  # Python source code
│   ├── etl/              # Extract, Transform, Load pipeline
│   ├── ml/               # ML model training & inference
│   └── api/              # FastAPI application
├── dashboard/            # Streamlit dashboard
├── tests/                # Unit and integration tests
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🧪 Tech Stack

- **Data:** Python, pandas, PySpark (optional), SQLAlchemy
- **ML:** scikit-learn, XGBoost, joblib
- **API:** FastAPI, Pydantic, Uvicorn
- **Dashboard:** Streamlit, Plotly
- **Database:** PostgreSQL
- **Orchestration:** Apache Airflow or Python scheduler
- **DevOps:** Docker, Docker Compose, GitHub Actions

## 📄 License

MIT