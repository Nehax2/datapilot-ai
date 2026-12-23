# DataPilot

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-28%20Passed-brightgreen)
![Version](https://img.shields.io/badge/Version-0.3.0-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

A data science platform designed to simplify dataset exploration,
preprocessing, machine learning and intelligent analysis.

## Overview

DataPilot brings multiple stages of the data science workflow
into a single application.

The current version supports dataset ingestion, automated
profiling, statistical analysis, data quality assessment,
configurable cleaning pipelines and dataset exports.

Future development will introduce machine learning automation,
interactive visualisations and AI-powered multi-agent workflows.

## Features

### Dataset Ingestion
- CSV and Excel (.xlsx) support
- File format validation
- Empty file detection
- 10 MB upload limit

### Dataset Profiling
- Dataset preview
- Data type identification
- Missing value detection
- Duplicate identification
- Unique value counts
- Column-level summaries
- Descriptive statistics

### Data Quality Assessment
- Completeness percentage
- Row uniqueness percentage
- Quality score based on completeness and uniqueness
- Before-and-after quality comparison

### Data Cleaning
- Mean, median and mode imputation
- Custom replacement values
- Missing record removal
- Duplicate removal strategies
- Text standardisation
- IQR-based outlier detection
- Rule-based cleaning recommendations
- Configurable cleaning pipelines
- Cleaning operation history
- Original dataset preservation

### Dataset Export
- Download cleaned CSV files
- Download cleaned Excel files
- Preview cleaning results

## Architecture

```mermaid
flowchart TD
    A[Dataset Upload] --> B[File Validation]
    B --> C[Dataset Processing]
    C --> D[Statistical Profiling]
    C --> E[Quality Assessment]
    C --> F[Outlier Detection]
    C --> G[Cleaning Recommendations]
    D --> H[Analysis Summary]
    E --> H
    F --> H
    G --> H
    H --> I[User Cleaning Configuration]
    I --> J[Cleaning Pipeline]
    J --> K[Quality Comparison]
    K --> L[CSV Export]
    K --> M[Excel Export]
    K --> N[Dataset Preview]
```

## Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Backend | FastAPI, Uvicorn |
| Data Processing | Pandas, NumPy |
| Data Validation | Pydantic |
| Excel Processing | OpenPyXL |
| Testing | Pytest, FastAPI TestClient |
| Version Control | Git, GitHub |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Application information |
| GET | `/health` | Server health check |
| POST | `/datasets/upload` | Upload and profile datasets |
| POST | `/datasets/clean` | Clean, preview or export datasets |

## Sample Cleaning Results

Results obtained using a synthetic retail sales dataset.

| Metric | Before Cleaning | After Cleaning |
|--------|-----------------|----------------|
| Total Records | 50 | 48 |
| Missing Values | 6 | 0 |
| Duplicate Records | 2 | 0 |
| Completeness | 98% | 100% |
| Row Uniqueness | 96% | 100% |
| Quality Score | 97/100 | 100/100 |

The quality score measures completeness and row uniqueness.
It does not independently establish data accuracy.

## Getting Started

### Clone the repository

```bash
git clone https://github.com/Nehax2/datapilot-ai.git
cd datapilot-ai
```

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Start the application

```bash
python -m uvicorn backend.app.main:app --reload
```

### Interactive API Documentation

Open http://127.0.0.1:8000/docs

## Testing

```bash
python -m pytest -v
```

| Test Module | Test Cases |
|-------------|------------|
| Backend Foundation | 3 |
| Dataset Upload and Profiling | 9 |
| Data Cleaning and Exports | 16 |
| Total | 28 |

## Development Roadmap

- [x] Development environment setup
- [x] FastAPI backend
- [x] Dataset ingestion
- [x] Dataset profiling
- [x] Descriptive statistics
- [x] Data quality assessment
- [x] Cleaning recommendations
- [x] Configurable data cleaning
- [x] Outlier detection
- [x] Dataset exports
- [x] Initial automated test suite
- [ ] Exploratory data analysis
- [ ] Interactive dashboards
- [ ] Automated machine learning
- [ ] Explainable AI
- [ ] Multi-agent orchestration
- [ ] Natural language interaction
- [ ] Automated report generation
- [ ] Database integration
- [ ] Frontend development
- [ ] Security hardening
- [ ] Deployment

## Author

Neharika Rajendran