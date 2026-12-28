# DataPilot

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-67%20Passed-brightgreen)
![Version](https://img.shields.io/badge/Version-0.4.0-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

DataPilot is a FastAPI backend for exploring and cleaning CSV and Excel files.
Upload a dataset, check its quality, compare groups and download a cleaned copy.
Each request takes its own file, so you can try different cleaning rules on the original.

## What can I learn from a file?

In a 50-row sample of retail sales, keyboards had the highest average quantity
(3.57 units across 14 rows). One row lacked a quantity, so the comparison used
49 rows. Comparing payment methods by city used 45 rows because five lacked
a city or payment method. In Chennai, Card and UPI tied at 4 of 9 observations each.

DataPilot reports the counts behind each comparison. The insights are generated
by statistical rules. Machine learning and multi-agent workflows are planned.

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

### Exploratory data analysis

- Numerical summaries, skewness, percentiles and histograms
- Category frequencies, rare values and potential identifiers
- Pearson and Spearman correlations with paired sample counts
- Group statistics and cross-tabulations with ties and exclusions

Correlations use finite paired observations and skip constant pairs or pairs with
fewer than three observations. A high correlation alone cannot establish causation.
Pair counts grow quadratically with the number of numeric columns, so start with
small datasets and select relevant columns before uploading wide tables.

## Architecture

```mermaid
flowchart TD
    A[Dataset Upload] --> B[File Validation]
    B --> C[Dataset Processing]
    C --> O[Exploratory analysis]
    O --> P[Statistics and rule-based insights]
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
| POST | `/eda/analyze` | Explore distributions, relationships and data quality |
| POST | `/eda/group-analysis` | Compare a numerical column across categories |
| POST | `/eda/crosstab` | Compare two categorical columns |

### Try a cross-tabulation

With the server running, paste this example into a second terminal.

```bash
printf 'City,Payment_Method\nPune,UPI\nPune,Cash\nMumbai,Card\nMumbai,\n' | curl -sS \
  -F 'file=@-;filename=sales.csv' \
  -F 'first_column=City' -F 'second_column=Payment_Method' \
  http://127.0.0.1:8000/eda/crosstab | python -m json.tool
```

Expect three valid rows, one exclusion and a tie in Pune at 50% each.
The cross-tabulation endpoint accepts up to 50 distinct values per selected column.

All POST routes accept a multipart `file` up to 10 MiB. For group analysis, add
`category_column` and `numerical_column` as form fields. The analysis endpoint
accepts query parameters `bins` (2–100, default 10) and `correlation_threshold`
(0–0.95, default 0.7). For cleaning, send `config` as JSON text such as
`{"remove_duplicates":true}` and choose `output_format` of `preview`, `csv` or `xlsx`.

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
| Exploratory analysis | 27 |
| EDA and upload regression tests | 12 |
| **Total** | **67** |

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
- [x] Exploratory data analysis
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

## Developer

Neharika Rajendran
