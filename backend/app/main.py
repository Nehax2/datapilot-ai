from fastapi import FastAPI

app = FastAPI(
    title="DataPilot API",
    description="AI-powered multi-agent data science platform",
    version="0.1.0"
)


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