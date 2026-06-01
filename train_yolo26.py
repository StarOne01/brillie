#!/usr/bin/env python3
"""
Train YOLO26 on cleaned Braille 63-class dataset.

Usage:
    python train_yolo26.py                          # Train YOLO26s (default)
    python train_yolo26.py --model yolo26m          # Train YOLO26m
    python train_yolo26.py --resume                 # Resume from checkpoint
"""

import argparse
import os
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_YAML = os.path.join(BASE, "dataset_clean", "data.yaml")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo26s",
                        choices=["yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"],
                        help="YOLO26 model variant")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size (reduce if OOM)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    print("=" * 60)
    print(f"YOLO26 Braille Training")
    print(f"  Model:    {args.model}")
    print(f"  Epochs:   {args.epochs}")
    print(f"  Batch:    {args.batch}")
    print(f"  Img size: {args.imgsz}")
    print(f"  Device:   {args.device}")
    print(f"  Data:     {DATA_YAML}")
    print("=" * 60)

    if args.resume:
        runs_dir = os.path.join(BASE, "runs", "detect", "Braille_OCR")
        if os.path.exists(runs_dir):
            runs = sorted(os.listdir(runs_dir))
            if runs:
                last_run = runs[-1]
                ckpt = os.path.join(runs_dir, last_run, "weights", "last.pt")
                if os.path.exists(ckpt):
                    print(f"Resuming from {ckpt}")
                    model = YOLO(ckpt)
                    model.train(resume=True)
                    return
        
        print("No checkpoint found, starting fresh...")

    model = YOLO(f"{args.model}.pt")

    model.train(
        data=DATA_YAML,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=2,
        optimizer="MuSGD",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        # Augmentations for camera robustness
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.5,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        shear=2.0,
        perspective=0.0005,
        flipud=0.0,
        fliplr=0.0,
        mosaic=0.5,
        mixup=0.1,
        copy_paste=0.1,
        # Loss
        box=7.5,
        cls=0.5,
        # dfl removed in YOLO26 — DFL module does not exist
        close_mosaic=10,
        # Validation
        val=True,
        save_period=10,
        project="Braille_OCR",
        name=f"{args.model}_braille_clean",
        exist_ok=True,
    )

    # Evaluate on test set
    print("\nEvaluating on test set...")
    metrics = model.val(split="test")
    print(f"\nTest mAP50:   {metrics.box.map50:.4f}")
    print(f"Test mAP50-95: {metrics.box.map:.4f}")

    # Export to ONNX
    print("\nExporting to ONNX...")
    model.export(format="onnx", imgsz=args.imgsz, dynamic=True, exist_ok=True)

    print("\n✅ Training complete!")
    print(f"   Best weights: runs/detect/{args.model}_braille_clean/weights/best.pt")
    print(f"   ONNX model:   runs/detect/{args.model}_braille_clean/weights/best.onnx")


if __name__ == "__main__":
    main()
