# DataPilot

An AI-powered multi-agent data science platform designed to simplify
data analysis, machine learning and automated insight generation.

![Python](https://img.shields.io/badge/Python-3.14-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![Status](https://img.shields.io/badge/Status-In_Development-orange)

## Overview

DataPilot aims to bring the data science workflow into a single
platform where users can upload datasets, explore their data,
train machine learning models and interact with their datasets
using natural language.

## Implemented Features

### Dataset Ingestion
- CSV and Excel (.xlsx) file uploads
- File format validation
- Empty file detection
- 10 MB upload limit

### Dataset Profiling
- Automatic row and column detection
- Data type identification
- Missing value analysis
- Duplicate record detection
- Numerical and categorical column identification
- Dataset preview
- Unique value counts
- Missing value percentages

### Descriptive Statistics
- Mean and median
- Standard deviation
- Minimum and maximum values
- Quartile analysis

## Tech Stack

| Category | Technologies |
|----------|--------------|
| Language | Python |
| Backend | FastAPI, Uvicorn |
| Data Processing | Pandas, NumPy |
| Excel Processing | OpenPyXL |
| Testing | Pytest, FastAPI TestClient |
| Version Control | Git, GitHub |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Application information |
| GET | `/health` | Server health check |
| POST | `/datasets/upload` | Upload and profile a dataset |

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

http://127.0.0.1:8000/docs

## Testing

Run the automated test suite using:

```bash
python -m pytest -v
```

The current test suite includes 12 automated tests covering
API endpoints, dataset uploads, validation, statistical calculations
and error handling.

## Development Roadmap

- [x] Development environment setup
- [x] FastAPI backend foundation
- [x] Dataset ingestion and profiling
- [x] Descriptive statistics
- [x] Initial automated testing
- [ ] Intelligent data cleaning
- [ ] Exploratory data analysis
- [ ] Interactive visualisations
- [ ] Automated machine learning
- [ ] Explainable AI
- [ ] Multi-agent orchestration
- [ ] Natural language interaction
- [ ] Automated report generation
- [ ] Frontend development
- [ ] Deployment

## Author

Neharika Rajendran