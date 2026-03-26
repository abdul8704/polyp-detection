"""
predict.py — Run inference on a single image using a trained YOLOv8 model.

Usage:
    python predict.py --image path/to/image.jpg --weights runs/train/weights/best.pt
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    """Parse command-line arguments for inference."""
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 inference on a single image"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/train/weights/best.pt",
        help="Path to trained model weights (default: runs/train/weights/best.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="Input image size (default: 640)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory for saved predictions (default: output)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the result image (useful for headless servers)",
    )
    return parser.parse_args()


def main():
    """Main inference function."""
    args = parse_args()

    # Validate input image
    image_path = Path(args.image).resolve()
    if not image_path.exists():
        print(f"Error: Image not found at {image_path}")
        sys.exit(1)

    # Validate weights
    weights_path = Path(args.weights).resolve()
    if not weights_path.exists():
        print(f"Error: Model weights not found at {weights_path}")
        print("Make sure you have trained a model first (python train.py)")
        sys.exit(1)

    print("=" * 60)
    print("  NASAL POLYP DETECTION — INFERENCE")
    print("=" * 60)
    print(f"  Image   : {image_path}")
    print(f"  Weights : {weights_path}")
    print(f"  Conf.   : {args.conf}")
    print("=" * 60)

    # Load the trained model
    model = YOLO(str(weights_path))

    # Run inference
    results = model.predict(
        source=str(image_path),
        conf=args.conf,
        imgsz=args.img_size,
        verbose=False,
    )

    # Process results
    result = results[0]  # Single image, single result
    detections = result.boxes

    print(f"\n  Found {len(detections)} detection(s):\n")

    for i, box in enumerate(detections):
        # Extract box coordinates, confidence, and class
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        confidence = box.conf[0].item()
        class_id = int(box.cls[0].item())
        class_name = model.names[class_id]

        print(f"  [{i + 1}] {class_name}")
        print(f"      Confidence : {confidence:.4f}")
        print(f"      BBox (xyxy): ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
        print()

    # Get the annotated image from YOLO results
    annotated = result.plot()  # Returns BGR numpy array

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the annotated image
    output_filename = f"pred_{image_path.stem}.jpg"
    output_path = output_dir / output_filename
    cv2.imwrite(str(output_path), annotated)
    print(f"  Output saved to: {output_path.resolve()}")

    # Display the image (unless --no-show is set)
    if not args.no_show:
        cv2.imshow("Nasal Polyp Detection", annotated)
        print("  Press any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
