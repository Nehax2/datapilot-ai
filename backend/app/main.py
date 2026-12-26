from fastapi import FastAPI
from backend.app.api.explorer import router as explorer_router
from backend.app.api.chart_suggestions import router as suggestions_router
from backend.app.api.dashboard import router as dashboard_router

from backend.app.api.upload import router as upload_router

from backend.app.api.clean import router as clean_router

from backend.app.api.eda import router as eda_router

from backend.app.api.group_analysis import (
    router as group_analysis_router
)

from backend.app.api.crosstab import (
    router as crosstab_router
)


app = FastAPI(
    title="DataPilot API",
    description=(
        "Data analysis API "
        "for dataset profiling, configurable data cleaning, "
        "exploratory data analysis and automated insights."
    ),
    version="0.4.0"
)


# Dataset management
app.include_router(upload_router)

# Data cleaning
app.include_router(clean_router)

# Exploratory data analysis
app.include_router(eda_router)

# Group analysis
app.include_router(group_analysis_router)

# Cross-tabulation analysis
app.include_router(crosstab_router)
app.include_router(dashboard_router)
app.include_router(suggestions_router)
app.include_router(explorer_router)


@app.get("/")
def home():
    return {
        "project": "DataPilot",
        "status": "running",
        "version": app.version
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
