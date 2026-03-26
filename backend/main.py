"""
main.py — FastAPI backend for Nasal Polyp Detection.

Endpoints:
    POST /predict  — Upload an image and get YOLOv8 detection results.
    GET  /health   — Health check.

Usage:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from model import predict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Path to trained model weights — adjust after training
WEIGHTS_PATH = os.environ.get(
    "MODEL_WEIGHTS",
    str(Path(__file__).resolve().parent.parent / "training" / "runs" / "detect" / "runs" / "train" / "weights" / "best.pt"),
)

# Allowed image MIME types
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp"}

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Nasal Polyp Detection API",
    description="Upload CT scan images and detect nasal polyps using YOLOv8.",
    version="1.0.0",
)

# CORS — allow the React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],            # In production, restrict to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    """Simple health-check endpoint."""
    return {"status": "ok", "model_weights": WEIGHTS_PATH}


@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(..., description="CT scan image to analyse"),
    confidence: float = Query(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Confidence threshold (0.0 – 1.0)",
    ),
):
    """
    Run YOLOv8 inference on an uploaded image.

    Returns:
        - **detections**: list of detected polyps with bounding box, confidence, class
        - **annotated_image**: base64-encoded JPEG with drawn bounding boxes
        - **count**: total number of detections
    """

    # --- Validate file type ---
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Allowed: {', '.join(ALLOWED_TYPES)}",
        )

    # --- Read image bytes ---
    try:
        image_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # --- Run inference ---
    try:
        result = predict(
            image_bytes=image_bytes,
            conf=confidence,
            weights_path=WEIGHTS_PATH,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    return result
