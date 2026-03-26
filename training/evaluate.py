"""
evaluate.py — Evaluate a trained YOLOv8 model on the test set.

Usage:
    python evaluate.py --weights runs/train/weights/best.pt --data ../dataset/data.yaml
"""

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLOv8 model on the test dataset"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/train/weights/best.pt",
        help="Path to trained model weights (default: runs/train/weights/best.pt)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="../dataset/data.yaml",
        help="Path to data.yaml (default: ../dataset/data.yaml)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="Input image size (default: 640)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device to evaluate on (default: auto)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on (default: test)",
    )
    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_args()

    # Validate weights path
    weights_path = Path(args.weights).resolve()
    if not weights_path.exists():
        print(f"Error: Model weights not found at {weights_path}")
        print("Make sure you have trained a model first (python train.py)")
        sys.exit(1)

    # Validate data.yaml path
    data_path = Path(args.data).resolve()
    if not data_path.exists():
        print(f"Error: data.yaml not found at {data_path}")
        sys.exit(1)

    print("=" * 60)
    print("  NASAL POLYP DETECTION — MODEL EVALUATION")
    print("=" * 60)
    print(f"  Weights   : {weights_path}")
    print(f"  Data      : {data_path}")
    print(f"  Split     : {args.split}")
    print(f"  Conf.     : {args.conf}")
    print(f"  Image Size: {args.img_size}")
    print("=" * 60)

    # Load the trained model
    model = YOLO(str(weights_path))

    # Run validation/evaluation
    results = model.val(
        data=str(data_path),
        imgsz=args.img_size,
        conf=args.conf,
        split=args.split,
        device=args.device if args.device else None,
        plots=True,          # Generate confusion matrix and other plots
        save_json=False,
        verbose=True,
    )

    # Extract and display metrics
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)

    # results.box contains the detection metrics
    box = results.box

    print(f"  mAP50          : {box.map50:.4f}")
    print(f"  mAP50-95       : {box.map:.4f}")
    print(f"  Precision (avg): {box.mp:.4f}")
    print(f"  Recall (avg)   : {box.mr:.4f}")

    # Per-class metrics (we only have 1 class: polyp)
    if hasattr(box, "maps") and len(box.maps) > 0:
        print("\n  Per-Class Breakdown:")
        print(f"  {'Class':<15} {'mAP50':>10} {'mAP50-95':>10}")
        print(f"  {'-' * 35}")
        class_names = model.names
        for i, class_map in enumerate(box.maps):
            name = class_names.get(i, f"class_{i}")
            print(f"  {name:<15} {box.map50:.4f}     {class_map:.4f}")

    print("=" * 60)
    print("  Plots (confusion matrix, etc.) saved in the results folder.")
    print("=" * 60)


if __name__ == "__main__":
    main()
