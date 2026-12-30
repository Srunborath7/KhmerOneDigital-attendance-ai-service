import re
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.ai.preprocessor import crop_and_save_face
from app.core.config import settings
from app.core.response import ApiResponse, success_response
from app.core.security import TokenPayload, get_optional_token

router = APIRouter(prefix="/faces", tags=["Face Enrollment"])

_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_label(label: str) -> str:
    cleaned = label.strip()
    if not cleaned or not _SAFE_LABEL_RE.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Label must be non-empty and contain only letters, digits, '.', '_', or '-'.",
        )
    return cleaned


@router.post("/enroll", response_model=ApiResponse[dict])
async def enroll_faces(
    label: str = Form(..., description="Employee ID or person label"),
    files: list[UploadFile] = File(..., description="One or more face images"),
    _: TokenPayload | None = Depends(get_optional_token),
) -> ApiResponse[dict]:
    """Upload face images for an identity, detect/crop faces, and store for training."""
    safe_label = _validate_label(label)
    raw_dir = settings.data_path / "raw" / safe_label
    cropped_dir = settings.data_path / "cropped" / safe_label
    raw_dir.mkdir(parents=True, exist_ok=True)
    cropped_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []
    rejected_files: list[str] = []

    for upload in files:
        content = await upload.read()
        ext = Path(upload.filename or "face.jpg").suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png"}:
            ext = ".jpg"

        filename = f"{uuid.uuid4().hex}{ext}"
        (raw_dir / filename).write_bytes(content)

        ok = crop_and_save_face(
            image_bytes=content,
            out_path=cropped_dir / f"{uuid.uuid4().hex}.jpg",
            target_size=settings.IMAGE_SIZE,
        )
        if ok:
            saved_files.append(upload.filename or filename)
        else:
            rejected_files.append(upload.filename or filename)

    if not saved_files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No frontal face detected in any of the uploaded images.",
        )

    total_cropped = len([f for f in cropped_dir.iterdir() if f.is_file()])
    return success_response(
        data={
            "label": safe_label,
            "enrolled_count": len(saved_files),
            "rejected_count": len(rejected_files),
            "rejected_files": rejected_files,
            "total_samples": total_cropped,
        },
        message="Face samples enrolled successfully.",
    )


@router.get("", response_model=ApiResponse[list[dict]])
def list_enrolled_faces(
    _: TokenPayload | None = Depends(get_optional_token),
) -> ApiResponse[list[dict]]:
    """List all enrolled identities and their cropped sample counts."""
    cropped_root = settings.data_path / "cropped"
    if not cropped_root.exists():
        return success_response(data=[])

    identities = []
    for d in sorted(cropped_root.iterdir()):
        if d.is_dir():
            count = len([f for f in d.iterdir() if f.is_file()])
            identities.append({"label": d.name, "samples": count})

    return success_response(data=identities)


@router.delete("/{label}", response_model=ApiResponse[dict])
def delete_enrolled_face(
    label: str,
    _: TokenPayload | None = Depends(get_optional_token),
) -> ApiResponse[dict]:
    """Delete all enrolled images for an identity."""
    safe_label = _validate_label(label)
    removed = False
    for sub in ("raw", "cropped", "augmented"):
        target = settings.data_path / sub / safe_label
        if target.exists():
            shutil.rmtree(target)
            removed = True

    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Identity '{safe_label}' not found.",
        )

    return success_response(data={"label": safe_label}, message="Identity deleted.")
