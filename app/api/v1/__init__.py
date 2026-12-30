from fastapi import APIRouter

from app.api.v1.faces import router as faces_router
from app.api.v1.recognition import router as recognition_router
from app.api.v1.training import router as training_router

router = APIRouter(prefix="/api/v1")
router.include_router(faces_router)
router.include_router(training_router)
router.include_router(recognition_router)
