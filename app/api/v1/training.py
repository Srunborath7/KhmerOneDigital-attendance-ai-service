from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.ai.trainer import TrainingConfig
from app.core.config import settings
from app.core.response import ApiResponse, success_response
from app.core.security import TokenPayload, get_optional_token
from app.services.training_service import training_manager

router = APIRouter(prefix="/training", tags=["AI Training"])


class StartTrainingRequest(BaseModel):
    """Optional hyperparameter overrides for a VGG16 training run."""

    augment_samples_per_class: int = Field(
        default=settings.AUGMENT_SAMPLES_PER_CLASS, ge=10, le=2000
    )
    batch_size: int = Field(default=settings.BATCH_SIZE, ge=4, le=128)
    phase1_epochs: int = Field(default=settings.PHASE1_EPOCHS, ge=1, le=100)
    phase2_epochs: int = Field(default=settings.PHASE2_EPOCHS, ge=1, le=100)
    phase1_lr: float = Field(default=settings.PHASE1_LR, gt=0)
    phase2_lr: float = Field(default=settings.PHASE2_LR, gt=0)
    early_stop_patience: int = Field(default=settings.EARLY_STOP_PATIENCE, ge=1, le=20)


@router.post("/start", response_model=ApiResponse[dict], status_code=status.HTTP_202_ACCEPTED)
def start_training(
    body: StartTrainingRequest | None = None,
    _: TokenPayload | None = Depends(get_optional_token),
) -> ApiResponse[dict]:
    """Trigger asynchronous VGG16 transfer-learning training on enrolled faces."""
    req = body or StartTrainingRequest()
    config = TrainingConfig(
        image_size=settings.IMAGE_SIZE,
        augment_samples_per_class=req.augment_samples_per_class,
        batch_size=req.batch_size,
        phase1_epochs=req.phase1_epochs,
        phase2_epochs=req.phase2_epochs,
        phase1_lr=req.phase1_lr,
        phase2_lr=req.phase2_lr,
        early_stop_patience=req.early_stop_patience,
    )
    try:
        state = training_manager.start_training(config)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))

    return success_response(data=state, message="Training job started.")


@router.get("/status", response_model=ApiResponse[dict])
def get_training_status(
    _: TokenPayload | None = Depends(get_optional_token),
) -> ApiResponse[dict]:
    """Get current or most recent training job status."""
    return success_response(data=training_manager.get_status())


@router.get("/metrics", response_model=ApiResponse[dict])
def get_training_metrics(
    _: TokenPayload | None = Depends(get_optional_token),
) -> ApiResponse[dict]:
    """Get evaluation metrics from the last completed training run."""
    metrics = training_manager.get_saved_metrics()
    if metrics is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No trained model metrics found yet.",
        )
    return success_response(data=metrics)
