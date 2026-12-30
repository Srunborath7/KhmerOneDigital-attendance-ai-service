import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.ai.preprocessor import crop_and_blur_background, decode_image
from app.core.config import settings


class FacePredictor:
    """Thread-safe loader and inference wrapper for the trained VGG16 model."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or settings.model_path
        self._lock = threading.RLock()
        self._model = None
        self._mean_img: np.ndarray | None = None
        self._idx_to_label: dict[int, str] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._mean_img is not None

    def model_exists(self) -> bool:
        return (
            (self.model_dir / "vgg16_face_recognition.h5").exists()
            and (self.model_dir / "mean_image.npy").exists()
            and (self.model_dir / "label_map.json").exists()
        )

    def load(self, force: bool = False) -> bool:
        """Load model, mean image, and label map from disk."""
        with self._lock:
            if self.is_loaded and not force:
                return True
            if not self.model_exists():
                return False

            from tensorflow import keras

            self._model = keras.models.load_model(
                str(self.model_dir / "vgg16_face_recognition.h5")
            )
            self._mean_img = np.load(str(self.model_dir / "mean_image.npy")).astype(
                "float32"
            )
            label_map: dict[str, int] = json.loads(
                (self.model_dir / "label_map.json").read_text(encoding="utf-8")
            )
            self._idx_to_label = {int(idx): label for label, idx in label_map.items()}
            return True

    def predict(
        self,
        image_bytes: bytes,
        threshold: float | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Detect face in image bytes and predict identity."""
        if not self.load():
            raise RuntimeError(
                "Trained model artifacts not found. Run training before prediction."
            )

        img = decode_image(image_bytes)
        if img is None:
            raise ValueError("Invalid image file.")

        cropped = crop_and_blur_background(img, target_size=settings.IMAGE_SIZE)
        if cropped is None:
            raise ValueError("No face detected in the uploaded image.")

        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB).astype("float32")

        with self._lock:
            normalized = rgb - self._mean_img
            batch = np.expand_dims(normalized, axis=0)
            probs = self._model.predict(batch, verbose=0)[0]

        cutoff = settings.CONFIDENCE_THRESHOLD if threshold is None else threshold
        sorted_indices = np.argsort(probs)[::-1]
        best_idx = int(sorted_indices[0])
        best_conf = float(probs[best_idx])
        best_label = self._idx_to_label.get(best_idx, str(best_idx))

        candidates = [
            {
                "label": self._idx_to_label.get(int(idx), str(idx)),
                "confidence": round(float(probs[idx]), 6),
            }
            for idx in sorted_indices[:top_k]
        ]

        return {
            "matched": best_conf >= cutoff,
            "label": best_label if best_conf >= cutoff else None,
            "top_label": best_label,
            "confidence": round(best_conf, 6),
            "threshold": cutoff,
            "candidates": candidates,
        }


predictor = FacePredictor()
