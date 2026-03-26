"""
model.py — YOLOv8 model loader and inference utility.

Provides a singleton-style model loader so the model is loaded once
and reused across multiple API requests.
"""

import io
import base64
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


# ---------- Module-level state ----------
_model: Optional[YOLO] = None
_model_path: Optional[str] = None


def load_model(weights_path: str = "best.pt") -> YOLO:
    """
    Load a YOLOv8 model from the given weights path.
    Uses a simple cache so repeated calls don't reload.

    Args:
        weights_path: Path to the .pt model file.

    Returns:
        Loaded YOLO model instance.

    Raises:
        FileNotFoundError: If the weights file does not exist.
    """
    global _model, _model_path

    # Return cached model if same path
    if _model is not None and _model_path == weights_path:
        return _model

    resolved = Path(weights_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Model weights not found at {resolved}. "
            "Make sure you have trained a model or placed the weights file correctly."
        )

    _model = YOLO(str(resolved))
    _model_path = weights_path
    return _model


def predict(
    image_bytes: bytes,
    conf: float = 0.25,
    weights_path: str = "best.pt",
) -> dict:
    """
    Run YOLOv8 inference on raw image bytes.

    Args:
        image_bytes: Raw bytes of the uploaded image.
        conf: Confidence threshold (0.0 – 1.0).
        weights_path: Path to the model weights.

    Returns:
        Dict with keys:
            - detections: list of dicts with box coords, confidence, class
            - annotated_image: base64-encoded JPEG of annotated image
            - count: number of detections
    """
    # Load model (cached after first call)
    model = load_model(weights_path)

    # Decode image bytes → numpy array (BGR for OpenCV)
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Could not decode the uploaded image. Please upload a valid image file.")

    # Run inference
    results = model.predict(source=img, conf=conf, verbose=False)
    result = results[0]

    # Build detections list
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2),
            "confidence": round(box.conf[0].item(), 4),
            "class_id": int(box.cls[0].item()),
            "class_name": model.names[int(box.cls[0].item())],
        })

    # Generate annotated image → base64 JPEG
    annotated_bgr = result.plot()  # numpy BGR array
    _, buffer = cv2.imencode(".jpg", annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    annotated_b64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "detections": detections,
        "annotated_image": annotated_b64,
        "count": len(detections),
    }
