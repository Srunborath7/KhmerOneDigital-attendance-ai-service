"""CLI entrypoint for training the VGG16 face recognition model."""

import argparse
import json
from pathlib import Path

from app.ai.preprocessor import crop_and_save_face
from app.ai.trainer import TrainingConfig, run_vgg16_training
from app.core.config import settings


def _ingest_raw_folder(raw_dir: Path, cropped_dir: Path, image_size: int) -> None:
    """Detect and crop faces from a raw folder structured as raw_dir/<label>/<images>."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    for class_dir in sorted(raw_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        out_cls_dir = cropped_dir / class_dir.name
        out_cls_dir.mkdir(parents=True, exist_ok=True)
        for img_path in class_dir.iterdir():
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            ok = crop_and_save_face(
                image_bytes=img_path.read_bytes(),
                out_path=out_cls_dir / f"{img_path.stem}.jpg",
                target_size=image_size,
            )
            if not ok:
                print(f"[skip] No face detected in {img_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train VGG16 face recognition model for KhmerOneDigital Attendance AI."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional directory of raw images organized as <raw_dir>/<label>/<image.jpg>.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=settings.AUGMENT_SAMPLES_PER_CLASS,
        help="Number of augmented samples per identity.",
    )
    parser.add_argument(
        "--phase1-epochs",
        type=int,
        default=settings.PHASE1_EPOCHS,
        help="Max epochs for frozen-backbone phase.",
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=settings.PHASE2_EPOCHS,
        help="Max epochs for block5 fine-tuning phase.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=settings.BATCH_SIZE,
        help="Training batch size.",
    )
    args = parser.parse_args()

    data_dir = settings.data_path
    model_dir = settings.model_path

    if args.raw_dir is not None:
        print(f"Preprocessing raw images from {args.raw_dir}...")
        _ingest_raw_folder(args.raw_dir, data_dir / "cropped", settings.IMAGE_SIZE)

    config = TrainingConfig(
        image_size=settings.IMAGE_SIZE,
        augment_samples_per_class=args.samples_per_class,
        batch_size=args.batch_size,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
    )

    metrics = run_vgg16_training(
        data_dir=data_dir,
        model_dir=model_dir,
        config=config,
        on_stage=lambda stage, msg: print(f"[{stage}] {msg}"),
    )
    print("\nTraining complete! Validation metrics:")
    print(json.dumps(metrics["validation"], indent=2))


if __name__ == "__main__":
    main()
