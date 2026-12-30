from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    APP_NAME: str = "KhmerOneDigital Attendance AI Service"

    DATA_DIR: str = "storage/dataset"
    MODEL_DIR: str = "storage/models"

    IMAGE_SIZE: int = 227
    AUGMENT_SAMPLES_PER_CLASS: int = 200
    BATCH_SIZE: int = 32
    PHASE1_EPOCHS: int = 20
    PHASE2_EPOCHS: int = 30
    PHASE1_LR: float = 1e-4
    PHASE2_LR: float = 1e-5
    EARLY_STOP_PATIENCE: int = 5
    CONFIDENCE_THRESHOLD: float = 0.75

    JWT_SECRET_KEY: str = "change-me-in-production-use-a-long-random-secret"
    JWT_ALGORITHM: str = "HS256"
    AUTH_REQUIRED: bool = False

    ALLOWED_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3002",
        "http://127.0.0.1:3002",
    ]
    ALLOWED_ORIGIN_REGEX: str | None = None

    model_config = SettingsConfigDict(
        env_file=(BASE_DIR.parent / ".env", BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def data_path(self) -> Path:
        p = Path(self.DATA_DIR)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def model_path(self) -> Path:
        p = Path(self.MODEL_DIR)
        return p if p.is_absolute() else BASE_DIR / p


settings = Settings()
