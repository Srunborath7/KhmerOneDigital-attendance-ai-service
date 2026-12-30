from pathlib import Path

import cv2
import numpy as np

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def decode_image(image_bytes: bytes) -> np.ndarray | None:
    """Decode raw image bytes into a BGR OpenCV array."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def crop_and_blur_background(
    img: np.ndarray, target_size: int = 227
) -> np.ndarray | None:
    """Detect the largest frontal face, blur background, and return resized crop."""
    if img is None or img.size == 0:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, 1.1, 4)
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    mask = np.zeros_like(img)
    mask[y : y + h, x : x + w] = img[y : y + h, x : x + w]
    blurred = cv2.GaussianBlur(img, (51, 51), 0)
    composite = np.where(mask != 0, img, blurred)
    return cv2.resize(composite[y : y + h, x : x + w], (target_size, target_size))


def crop_and_save_face(
    image_bytes: bytes, out_path: Path, target_size: int = 227
) -> bool:
    """Decode image bytes, detect/crop face, and write to disk."""
    img = decode_image(image_bytes)
    cropped = crop_and_blur_background(img, target_size=target_size)
    if cropped is None:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), cropped))


def augment_class_images(
    cropped_root: Path,
    aug_root: Path,
    class_name: str,
    target_count: int = 200,
    target_size: int = 227,
) -> int:
    """Copy originals and generate augmented samples up to target_count per class."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    src_dir = cropped_root / class_name
    dst_dir = aug_root / class_name
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous augmented files to avoid stale data
    for old_file in dst_dir.iterdir():
        if old_file.is_file():
            old_file.unlink()

    images = [
        p
        for p in src_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not images:
        return 0

    for img_path in images:
        loaded = cv2.imread(str(img_path))
        if loaded is not None:
            resized = cv2.resize(loaded, (target_size, target_size))
            cv2.imwrite(str(dst_dir / img_path.name), resized)

    remaining = max(0, target_count - len(images))
    if remaining > 0:
        datagen = ImageDataGenerator(
            rotation_range=30,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode="nearest",
        )
        gen = datagen.flow_from_directory(
            directory=str(cropped_root),
            classes=[class_name],
            target_size=(target_size, target_size),
            batch_size=1,
            save_to_dir=str(dst_dir),
            save_prefix="aug_",
            save_format="jpg",
        )
        for _ in range(remaining):
            next(gen)

    return len(list(dst_dir.iterdir()))
