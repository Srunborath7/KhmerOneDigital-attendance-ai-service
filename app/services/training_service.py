import json
import threading
from dataclasses import asdict
from datetime import datetime, timezone

from app.ai.predictor import predictor
from app.ai.trainer import TrainingConfig, TrainingState, run_vgg16_training
from app.core.config import settings


class TrainingManager:
    """Manages background VGG16 training runs and exposes live status."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = TrainingState()

    def get_status(self) -> dict:
        with self._lock:
            return asdict(self._state)

    def get_saved_metrics(self) -> dict | None:
        metrics_file = settings.model_path / "metrics.json"
        if not metrics_file.exists():
            return None
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    def start_training(self, config: TrainingConfig) -> dict:
        with self._lock:
            if self._state.status == "running":
                raise RuntimeError("Training is already in progress.")

            self._state = TrainingState(
                status="running",
                stage="starting",
                message="Initializing VGG16 transfer learning job...",
                started_at=datetime.now(timezone.utc).isoformat(),
            )

        thread = threading.Thread(
            target=self._run_job,
            args=(config,),
            daemon=True,
        )
        thread.start()
        return self.get_status()

    def _on_stage(self, stage: str, message: str) -> None:
        with self._lock:
            self._state.stage = stage
            self._state.message = message

    def _run_job(self, config: TrainingConfig) -> None:
        try:
            metrics = run_vgg16_training(
                data_dir=settings.data_path,
                model_dir=settings.model_path,
                config=config,
                on_stage=self._on_stage,
            )
            predictor.load(force=True)
            with self._lock:
                self._state.status = "completed"
                self._state.stage = "completed"
                self._state.message = "Training completed and model reloaded."
                self._state.finished_at = datetime.now(timezone.utc).isoformat()
                self._state.classes = metrics.get("classes", [])
                self._state.metrics = metrics
        except Exception as exc:
            with self._lock:
                self._state.status = "failed"
                self._state.stage = "failed"
                self._state.message = f"Training failed: {exc}"
                self._state.finished_at = datetime.now(timezone.utc).isoformat()
                self._state.error = str(exc)


training_manager = TrainingManager()
