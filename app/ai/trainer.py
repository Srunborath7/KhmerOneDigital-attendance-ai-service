import json
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from app.ai.preprocessor import augment_class_images
from app.core.config import settings


@dataclass
class TrainingConfig:
    """Hyperparameters for VGG16 transfer learning."""

    image_size: int = settings.IMAGE_SIZE
    augment_samples_per_class: int = settings.AUGMENT_SAMPLES_PER_CLASS
    batch_size: int = settings.BATCH_SIZE
    phase1_epochs: int = settings.PHASE1_EPOCHS
    phase2_epochs: int = settings.PHASE2_EPOCHS
    phase1_lr: float = settings.PHASE1_LR
    phase2_lr: float = settings.PHASE2_LR
    early_stop_patience: int = settings.EARLY_STOP_PATIENCE


@dataclass
class TrainingState:
    """Tracks live training status and results."""

    status: str = "idle"
    stage: str = "idle"
    message: str = "No training run started yet."
    started_at: str | None = None
    finished_at: str | None = None
    classes: list[str] = field(default_factory=list)
    metrics: dict[str, Any] | None = None
    error: str | None = None


def _configure_gpus(tf) -> None:
    physical_devices = tf.config.list_physical_devices("GPU")
    for gpu in physical_devices:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def _build_vgg16_model(keras, layers, num_classes: int, image_size: int):
    from tensorflow.keras.applications import VGG16

    backbone = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(image_size, image_size, 3),
    )
    backbone.trainable = False

    inputs = keras.Input(shape=(image_size, image_size, 3))
    x = backbone(inputs, training=False)
    x = layers.Flatten()(x)
    x = layers.Dense(4096, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(4096, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.BatchNormalization()(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="vgg16_finetune")
    return model, backbone


def _compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str]
) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "classification_report": classification_report(
            y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0
        ),
    }


def run_vgg16_training(
    data_dir: Path,
    model_dir: Path,
    config: TrainingConfig,
    on_stage: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Run the two-phase VGG16 transfer learning pipeline and save artifacts."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.callbacks import EarlyStopping

    def notify(stage: str, msg: str) -> None:
        if on_stage:
            on_stage(stage, msg)

    _configure_gpus(tf)

    cropped_dir = data_dir / "cropped"
    aug_dir = data_dir / "augmented"
    if not cropped_dir.exists():
        raise ValueError("No enrolled face images found. Enroll faces before training.")

    classes = sorted(
        d.name
        for d in cropped_dir.iterdir()
        if d.is_dir() and any(f.is_file() for f in d.iterdir())
    )
    if len(classes) < 2:
        raise ValueError(
            f"At least 2 enrolled identities are required to train (found {len(classes)})."
        )

    notify("augmenting", f"Augmenting {len(classes)} identities...")
    if aug_dir.exists():
        shutil.rmtree(aug_dir)
    aug_dir.mkdir(parents=True, exist_ok=True)

    for cls in classes:
        augment_class_images(
            cropped_root=cropped_dir,
            aug_root=aug_dir,
            class_name=cls,
            target_count=config.augment_samples_per_class,
            target_size=config.image_size,
        )

    notify("loading_data", "Loading augmented dataset into memory...")
    label_map = {name: idx for idx, name in enumerate(classes)}
    X, y = [], []
    for cls, idx in label_map.items():
        cls_dir = aug_dir / cls
        for img_path in cls_dir.iterdir():
            if not img_path.is_file():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (config.image_size, config.image_size))
            X.append(img)
            y.append(idx)

    X_arr = np.array(X, dtype="float32")
    y_arr = np.array(y, dtype="int32")

    X_train, X_val, y_train, y_val = train_test_split(
        X_arr, y_arr, test_size=0.2, stratify=y_arr, random_state=42
    )

    mean_img = np.mean(X_train, axis=0)
    X_train -= mean_img
    X_val -= mean_img

    notify("phase1", "Phase 1: Training classifier head with frozen VGG16 backbone...")
    model, backbone = _build_vgg16_model(
        keras=keras,
        layers=layers,
        num_classes=len(classes),
        image_size=config.image_size,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.phase1_lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=config.early_stop_patience,
        min_delta=0.001,
        mode="min",
        verbose=1,
        restore_best_weights=True,
    )

    history1 = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.phase1_epochs,
        batch_size=config.batch_size,
        verbose=1,
        callbacks=[early_stop],
    )

    notify("phase2", "Phase 2: Fine-tuning VGG16 block5_conv layers...")
    for layer in backbone.layers:
        if layer.name.startswith("block5_"):
            layer.trainable = True

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.phase2_lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history2 = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.phase2_epochs,
        batch_size=config.batch_size,
        verbose=1,
        callbacks=[early_stop],
    )

    notify("evaluating", "Evaluating model and saving artifacts...")
    y_train_pred = np.argmax(model.predict(X_train, verbose=0), axis=1)
    y_val_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "num_classes": len(classes),
        "classes": classes,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "config": asdict(config),
        "train": _compute_metrics(y_train, y_train_pred, classes),
        "validation": _compute_metrics(y_val, y_val_pred, classes),
        "history": {
            "phase1_epochs_ran": len(history1.history.get("loss", [])),
            "phase2_epochs_ran": len(history2.history.get("loss", [])),
        },
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(model_dir / "mean_image.npy"), mean_img)
    model.save(str(model_dir / "vgg16_face_recognition.h5"))
    (model_dir / "label_map.json").write_text(
        json.dumps(label_map, indent=2), encoding="utf-8"
    )
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    return metrics
