# KhmerOneDigital Attendance AI Service

Face recognition training and inference microservice built with **FastAPI**, **OpenCV**, and **TensorFlow/Keras (VGG16 transfer learning)**.

## Features

- **Face Enrollment (`POST /api/v1/faces/enroll`)**: Detects the largest frontal face with OpenCV Haar Cascade, blurs the background, crops and resizes to `227x227`.
- **VGG16 Transfer Learning (`POST /api/v1/training/start`)**:
  - Data augmentation (`ImageDataGenerator`) per identity.
  - Mean-image normalization (`mean_image.npy`).
  - Phase 1: Frozen `VGG16` ImageNet backbone + custom dense classifier head (`Adam 1e-4`, `EarlyStopping`).
  - Phase 2: Fine-tunes `block5_*` layers (`Adam 1e-5`, `EarlyStopping`).
  - Saves `vgg16_face_recognition.h5`, `mean_image.npy`, `label_map.json`, and `metrics.json`, then hot-reloads the predictor.
- **Face Recognition (`POST /api/v1/recognition/predict`)**: Predicts employee identity and confidence score from an uploaded image.
- **CLI Training (`train.py`)**: Run training directly from the command line or on a GPU host.

## Quickstart (Local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8007 --reload
```

API docs will be available at `http://localhost:8007/docs`.

## Training via API

1. Enroll at least 2 people:
   - `POST /api/v1/faces/enroll` with form fields `label` (e.g. `EMP001`) and `files` (images).
2. Start training:
   - `POST /api/v1/training/start`
3. Check progress:
   - `GET /api/v1/training/status`
4. Recognize a face:
   - `POST /api/v1/recognition/predict` with `file`.

## Training via CLI

```bash
python train.py --raw-dir /path/to/dataset --samples-per-class 200
```
