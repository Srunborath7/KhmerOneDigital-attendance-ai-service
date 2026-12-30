from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.ai.predictor import predictor
from app.api.v1 import router as v1_router
from app.core.config import settings


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.data_path.mkdir(parents=True, exist_ok=True)
    settings.model_path.mkdir(parents=True, exist_ok=True)
    predictor.load()
    yield


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_origin_regex=settings.ALLOWED_ORIGIN_REGEX or None,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Language",
        "X-Request-ID",
        "tenant-code",
        "user-id",
    ],
)

app.include_router(v1_router)


@app.get("/health")
def health_check() -> dict[str, str | bool]:
    """Basic service health check endpoint."""
    return {"status": "ok", "model_loaded": predictor.is_loaded}


@app.get("/")
def read_root() -> dict[str, str]:
    """Root endpoint."""
    return {"message": "Hello from KhmerOneDigital Attendance AI Service!"}
