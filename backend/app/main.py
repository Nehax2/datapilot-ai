from fastapi import FastAPI

from backend.app.api.upload import router as upload_router


app = FastAPI(
    title="DataPilot API",
    description="AI-powered multi-agent data science platform",
    version="0.2.0"
)


app.include_router(upload_router)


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