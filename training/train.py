"""
train.py — Train a YOLOv8 model for nasal polyp detection.

Usage:
    python train.py --data ../dataset/data.yaml --epochs 50 --batch 16 --img-size 640
"""

import argparse
import os
import sys
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    """Parse command-line arguments for training configuration."""
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on Nasal Polyp dataset"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="../dataset/data.yaml",
        help="Path to data.yaml (default: ../dataset/data.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained model to start from (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="Input image size (default: 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device to train on, e.g. 'cpu', '0', '0,1' (default: auto)",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs",
        help="Project directory for saving results (default: runs)",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="train",
        help="Experiment name (default: train)",
    )
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    # Resolve the data.yaml path to absolute
    data_path = Path(args.data).resolve()
    if not data_path.exists():
        print(f"Error: data.yaml not found at {data_path}")
        sys.exit(1)

    print("=" * 60)
    print("  NASAL POLYP DETECTION — YOLOv8 TRAINING")
    print("=" * 60)
    print(f"  Model     : {args.model}")
    print(f"  Data      : {data_path}")
    print(f"  Epochs    : {args.epochs}")
    print(f"  Batch Size: {args.batch}")
    print(f"  Image Size: {args.img_size}")
    print(f"  Device    : {args.device or 'auto'}")
    print("=" * 60)

    # Load pre-trained YOLOv8 model
    model = YOLO(args.model)

    # Train the model
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.img_size,
        device=args.device if args.device else None,
        project=args.project,
        name=args.name,
        exist_ok=True,       # Overwrite existing experiment
        patience=20,         # Early stopping patience
        save=True,           # Save checkpoints
        save_period=-1,      # Save only best & last (no periodic saves)
        verbose=True,
    )

    # Print final results summary
    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Best weights saved to: {best_weights.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
