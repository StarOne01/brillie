#!/usr/bin/env python3
"""
Single-model Braille inference using YOLO26 (detection + classification).

Usage:
    python infer_yolo26.py --image test.jpg
    python infer_yolo26.py --image test.jpg --model runs/detect/yolo26s_braille_clean/weights/best.pt
"""

import argparse
import csv
import os
import cv2
import numpy as np
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))

PATTERN_CSV = os.path.join(BASE, "dataset_clean", "patterns_to_english.csv")
if not os.path.exists(PATTERN_CSV):
    PATTERN_CSV = os.path.join(BASE, "unified_dataset", "patterns_to_english.csv")

# Load pattern → character mapping (skip leading comment lines)
pattern_to_char = {}
if os.path.exists(PATTERN_CSV):
    with open(PATTERN_CSV) as f:
        lines = [l for l in f if not l.startswith('#')]
    reader = csv.DictReader(lines)
    for row in reader:
        try:
            pattern = int(row['pattern'])
            char = row['english_char'].strip()
            if char and not char.startswith('<'):
                pattern_to_char[pattern] = char
        except (ValueError, KeyError):
            pass

# Patterns for a–j (Braille digits): a=1, b=2, c=3, d=4, e=5, f=6, g=7, h=8, i=9, j=0
# These correspond to dot patterns 1,3,9,25,17,11,27,19,10,26 (1-indexed)
PATTERN_TO_DIGIT = {1: '1', 3: '2', 9: '3', 25: '4', 17: '5',
                    11: '6', 27: '7', 19: '8', 10: '9', 26: '0'}

# Special indicator labels for display on image
SPECIAL_LABELS = {8: '⌗', 56: '⬆', 60: '#'}


def decode_braille(cells_sorted):
    """Convert sorted (class_id, bbox) list to English text (Grade 1)."""
    text = ""
    i = 0
    in_number = False
    while i < len(cells_sorted):
        cls = cells_sorted[i][0]
        pattern = cls + 1

        if pattern == 56:  # capital indicator
            in_number = False
            if i + 1 < len(cells_sorted):
                next_pat = cells_sorted[i + 1][0] + 1
                char = pattern_to_char.get(next_pat, '').upper()
                text += char
                i += 2
                continue
            i += 1
        elif pattern == 60:  # number indicator
            in_number = True
            i += 1
        elif pattern == 8:  # letter sign (dot 4) — cancels number mode
            in_number = False
            i += 1
            continue
        else:
            if in_number and pattern in PATTERN_TO_DIGIT:
                text += PATTERN_TO_DIGIT[pattern]
            else:
                in_number = False
                char = pattern_to_char.get(pattern, '?')
                text += char
            i += 1
    return text


def sort_cells_left_to_right(boxes, classes, confs):
    """Sort detected cells in reading order (top-to-bottom, then left-to-right)."""
    dets = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        cy = (y1 + y2) / 2
        cx = (x1 + x2) / 2
        dets.append((cx, cy, classes[i], confs[i], boxes[i]))
    dets.sort(key=lambda d: (d[1], d[0]))
    return [(d[2], d[4]) for d in dets]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", default="yolo26s.pt", help="YOLO26 model path")
    parser.add_argument("--output", default=None, help="Output image path")
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: {args.image} not found")
        return

    args.output = args.output or f"result_{os.path.basename(args.image)}"

    model = YOLO(args.model, task='detect')
    img = cv2.imread(args.image)
    img_h, img_w = img.shape[:2]

    results = model.predict(img, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]

    if len(results.boxes) == 0:
        print("No Braille cells detected. Try lowering --conf.")
        return

    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy().astype(int)
    confs = results.boxes.conf.cpu().numpy()

    cells = sort_cells_left_to_right(boxes, classes, confs)

    text = decode_braille(cells)
    print(f"\nDecoded text:")
    print(f"{'=' * 40}")
    print(f"{text}")
    print(f"{'=' * 40}")

    for cls_id, (x1, y1, x2, y2) in cells:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        pat = cls_id + 1
        label = SPECIAL_LABELS.get(pat) or pattern_to_char.get(pat, f'p{pat}')
        cv2.putText(img, label, (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imwrite(args.output, img)
    print(f"\nOutput saved to: {args.output}")
    print(f"Cells detected: {len(cells)}")


if __name__ == "__main__":
    main()
