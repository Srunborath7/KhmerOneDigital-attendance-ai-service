from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from app.ai.predictor import predictor
from app.core.response import ApiResponse, success_response
from app.core.security import TokenPayload, get_optional_token

router = APIRouter(prefix="/recognition", tags=["Face Recognition"])


@router.post("/predict", response_model=ApiResponse[dict])
async def predict_face(
    file: UploadFile = File(..., description="Face image to recognize"),
    threshold: float | None = Query(
        default=None, ge=0.0, le=1.0, description="Optional confidence threshold"
    ),
    _: TokenPayload | None = Depends(get_optional_token),
) -> ApiResponse[dict]:
    """Recognize an employee face from an uploaded image."""
    image_bytes = await file.read()
    try:
        result = predictor.predict(image_bytes=image_bytes, threshold=threshold)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )

    return success_response(data=result, message="Face prediction completed.")


@router.post("/reload", response_model=ApiResponse[dict])
def reload_model(
    _: TokenPayload | None = Depends(get_optional_token),
) -> ApiResponse[dict]:
    """Reload trained model artifacts from disk into memory."""
    loaded = predictor.load(force=True)
    if not loaded:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model artifacts not found on disk.",
        )
    return success_response(data={"loaded": True}, message="Model reloaded.")
