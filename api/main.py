"""
FastAPI Backend & Web UI for Trending Movies Popularity & Hit Prediction.
Run with:
    uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
"""
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src import config
from src.models.predict import MoviePredictor

API_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = API_DIR / "templates"
STATIC_DIR = API_DIR / "static"

predictor: Optional[MoviePredictor] = None


def load_metrics() -> Dict[str, Any]:
    """Loads saved evaluation metrics JSON if available."""
    metrics_path = config.METRICS_DIR / "evaluation_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads ML artifacts on application startup."""
    global predictor
    predictor = MoviePredictor()
    yield
    predictor = None


app = FastAPI(
    title="Trending Movies ML Predictor",
    description="Predict movie popularity score and trending hit probability.",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/figures", StaticFiles(directory=str(config.FIGURES_DIR)), name="figures")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class MoviePredictRequest(BaseModel):
    """Input schema for single movie prediction."""

    title: str = Field(..., min_length=1, description="Movie title")
    original_title: Optional[str] = Field(None, description="Original title (defaults to title)")
    overview: str = Field("", description="Plot overview / synopsis")
    release_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD")
    original_language: str = Field("en", min_length=2, max_length=10, description="ISO 639-1 language code")
    vote_count: int = Field(0, ge=0, description="Total vote count")
    vote_average: float = Field(0.0, ge=0.0, le=10.0, description="Average rating (0-10)")


LANGUAGE_LABELS = {
    "en": "English (en)",
    "ja": "Japanese (ja)",
    "fr": "French (fr)",
    "es": "Spanish (es)",
    "ko": "Korean (ko)",
    "zh": "Chinese (zh)",
    "cn": "Cantonese (cn)",
    "de": "German (de)",
    "it": "Italian (it)",
    "ru": "Russian (ru)",
    "other": "Other (other)",
}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Renders the interactive Trending Movies predictor dashboard."""
    metrics = load_metrics()
    languages = [{"code": code, "label": LANGUAGE_LABELS.get(code, code)} for code in config.TOP_LANGUAGES]
    languages.append({"code": "other", "label": LANGUAGE_LABELS["other"]})

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "metrics": metrics,
            "languages": languages,
            "hit_threshold": config.POPULARITY_HIT_THRESHOLD,
        },
    )


@app.post("/api/predict")
async def predict_movie(payload: MoviePredictRequest) -> Dict[str, Any]:
    """Runs regression and classification inference on a single movie."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    movie_dict = payload.model_dump()
    if not movie_dict.get("original_title"):
        movie_dict["original_title"] = movie_dict["title"]

    return predictor.predict_single(movie_dict)


@app.get("/api/metrics")
async def get_metrics() -> Dict[str, Any]:
    """Returns saved cross-validation and unseen test evaluation metrics."""
    metrics = load_metrics()
    if not metrics:
        raise HTTPException(status_code=404, detail="Evaluation metrics not found. Run pipeline first.")
    return metrics


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Health check endpoint."""
    return {"status": "ok", "models_loaded": predictor is not None}
