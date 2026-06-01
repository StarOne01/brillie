# Trainer Guide — YOLOv8 Braille Character Detection

## Overview

Train a YOLOv8 model on the unified 63-class Braille dot-pattern dataset to detect and classify Braille cells from camera images.

## Dataset

**Location:** `unified_dataset/`

```
unified_dataset/
├── data.yaml          # Dataset config (nc: 63)
├── train/             # 16,972 images
├── val/               # 2,750 images
└── test/              # 1,873 images
```

### Class System

63 classes (YOLO class IDs 0–62) representing all possible 6-dot Braille patterns. Class mapping:

| YOLO ID | Dot Pattern | English Character | Samples |
|:-------:|:-----------:|:-----------------:|:-------:|
| 0 | • | a / A / 1 | 15,528 |
| 55 |   ••• | capital indicator | 9,491 |
| 59 |  •••• | number indicator | 12,009 |
| ... | ... | ... | ... |

Full mapping in `unified_dataset/patterns_to_english.csv`.

### Class Balance

- All 63 classes represented
- English letters a–z: **1,384–15,528 samples each** ✅
- Capital + number indicators: **9,491 + 12,009** ✅
- 7 thin classes (<100 samples): rare punctuation / non-English patterns
- **No augmentation applied yet** — add for thin classes if accuracy suffers

## Quick Start

```bash
# Train YOLOv8n from scratch
yolo detect train data=unified_dataset/data.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16

# Resume training from checkpoint
yolo detect train resume model=runs/detect/train/weights/last.pt
```

## Recommended Training Config

### Model Selection

| Model | Params | mAP (COCO) | Speed (T4) | Use Case |
|:------|:------:|:----------:|:----------:|:---------|
| yolov8n | 3.2M | 37.3 | 1.2ms | Flutter mobile — smallest, fastest |
| yolov8s | 11.2M | 44.9 | 1.2ms | Good balance for mobile |
| **yolov8m** | **25.9M** | **50.2** | **1.8ms** | **Best accuracy/speed tradeoff** |
| yolov8l | 43.7M | 52.9 | 2.6ms | Desktop/server only |

**Recommended: yolov8s or yolov8m** — the detection task is relatively simple (dense dot grid, small objects), so you don't need a large model. yolov8n may underperform on small Braille cells.

### Hyperparameters

```yaml
# yolo_training_config.yaml
task: detect
mode: train

# Data
data: unified_dataset/data.yaml

# Model
model: yolov8s.pt  # or yolov8m.pt
pretrained: true

# Training
epochs: 150
patience: 30        # early stopping
batch: 16           # reduce to 8 if OOM on 8GB VRAM
imgsz: 640
workers: 4

# Optimizer
optimizer: AdamW    # converges faster than SGD for this task
lr0: 0.001
lrf: 0.01           # final LR = lr0 * lrf
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3
warmup_momentum: 0.8
warmup_bias_lr: 0.1

# Augmentation (critical for camera robustness)
hsv_h: 0.015        # hue
hsv_s: 0.7          # saturation — increase for lighting variation
hsv_v: 0.4          # value/brightness — increase for different paper tones
degrees: 5.0        # rotation — small since Braille is aligned
translate: 0.1      # translation
scale: 0.3          # scale — important for varying distances
shear: 2.0
perspective: 0.0005
flipud: 0.0         # Braille is NOT vertically symmetrical
fliplr: 0.5         # horizontal flip is fine
mosaic: 0.5         # mosaic augmentation
mixup: 0.1          # mixup augmentation
copy_paste: 0.1     # copy-paste augmentation

# Loss
box: 7.5
cls: 0.5
dfl: 1.5

# Validation
val: true
validate: true
save_period: 10
```

### Augmentation Notes

- **hsv_v and hsv_s are critical** — real-world lighting varies wildly. Increase `hsv_v` to 0.5+ for better robustness.
- **No vertical flip** (`flipud: 0.0`) — Braille dots are top/bottom distinct. Flipping upside-down changes the character.
- **Horizontal flip is safe** (`fliplr: 0.5`) — Braille is horizontally symmetrical in structure, but a flipped 'b' becomes 'a'. Actually, keep this at 0 since the dot positions are fixed. Set `fliplr: 0.0`.
- **Mosaic helps** with small cell detection at 0.5 rate.
- **Scale augmentation** (0.3–1.0) is important — camera distance varies.

## Validation

### Metrics to Track

| Metric | Target | Notes |
|:-------|:------:|:------|
| mAP50 | >0.95 | Primary metric — Braille cells are well-defined objects |
| mAP50-95 | >0.85 | Stricter IoU metric |
| Precision | >0.95 | False positives = hallucinating cells |
| Recall | >0.95 | False negatives = missing cells |

### Confusion Matrix

The most common confusion will be between **visually similar dot patterns**:
- a (pattern 1) vs c (pattern 9) — only dot 4 difference
- b (pattern 3) vs l (pattern 7) — dot 3 difference
- Single-dot patterns vs two-dot patterns

Check the confusion matrix on the validation set. If specific pairs are frequently confused, consider adding more training data for those patterns.

### Class-wise Performance

Some classes have very few samples (<100). Monitor their per-class AP:
- Patterns 28, 35, 41, 44, 54, 57
- If AP < 0.5 for these, either:
  - Accept lower accuracy (they're rare in English Braille)
  - Synthetically generate crops with those patterns
  - Apply class-weight in the loss function

## Testing

```bash
# Evaluate best model on test set
yolo detect val model=runs/detect/train/weights/best.pt data=unified_dataset/data.yaml split=test

# Run inference on a single image
yolo detect predict model=runs/detect/train/weights/best.pt source=test_image.jpg imgsz=640
```

## Export for Flutter

```bash
# ONNX (cross-platform)
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640 dynamic=True

# TFLite (Android)
yolo export model=runs/detect/train/weights/best.pt format=tflite imgsz=640

# CoreML (iOS)
yolo export model=runs/detect/train/weights/best.pt format=coreml imgsz=640
```

### Flutter Inference

Use `onnxruntime_mobile` for Flutter:

```dart
import 'package:onnxruntime/onnxruntime.dart';

// Load model
final session = OrtSession.fromFile('braille_detector.onnx', options);

// Preprocess: resize to 640x640, normalize, create blob
// Run inference
final outputs = session.run([inputTensor]);

// Post-process: parse outputs to bounding boxes + class IDs
// Convert class IDs to English text via patterns_to_english.csv
```

## Common Issues

### Small Cell Detection

Braille cells can be very small in the image (especially full-page photos). If YOLO misses cells:
- Reduce `imgsz` during training to enlarge cell features
  - But this increases memory usage
  - Try 640 → 800 if your GPU can handle it
- Increase `mosaic` augmentation
- Check anchor sizes — Braille cells have consistent aspect ratios (~0.5–0.7 width/height)

### Overfitting to Thin Classes

If thin classes (<100 samples) don't generalize:
- Use `mixup` (0.2–0.5) to create synthetic training examples
- Apply class weights inversely proportional to frequency
- Generate synthetic Braille cell images with those dot patterns

### Camera-to-Train Domain Gap

The training data contains mostly clean scans. Real camera images have:
- Motion blur → add `blur: 2.5` to augmentation
- Variable lighting → increase `hsv_v: 0.5` and `hsv_s: 0.8`
- Perspective distortion → use `perspective: 0.001`

```bash
# Test on real camera images before deploying
yolo detect predict model=best.pt source=test_photos/ imgsz=640
```

## Training Runs Log

| Run | Model | Epochs | mAP50 | mAP50-95 | Notes |
|:----|:------|:------:|:-----:|:--------:|:------|
| 1 | yolov8n | 100 | | | Baseline |
| 2 | yolov8s | 150 | | | With augmentations |
| 3 | yolov8m | 150 | | | Best accuracy |

## Post-Processing Pipeline

After YOLO outputs class IDs, convert to English text:

```python
import csv

# Load mapping
pattern_to_char = {}
with open('unified_dataset/patterns_to_english.csv') as f:
    reader = csv.DictReader(f)
    for row in reader:
        pattern = int(row['pattern'])
        english = row['english_char']
        if english and not english.startswith('<'):
            pattern_to_char[pattern] = english

# Convert detected cells to text
def decode_braille(cells):
    """
    cells: list of (class_id, bbox) sorted left-to-right, top-to-bottom
    """
    text = ""
    i = 0
    while i < len(cells):
        cls = cells[i][0]
        pattern = cls + 1  # YOLO 0-index → pattern 1-index
        
        if pattern == 56:  # capital indicator
            if i + 1 < len(cells):
                next_pattern = cells[i+1][0] + 1
                char = pattern_to_char.get(next_pattern, '').upper()
                text += char
                i += 2
                continue
        elif pattern == 60:  # number indicator
            text += '#'
        elif pattern == 8:   # dot_4 / letter sign
            pass  # skip — implicit
        else:
            char = pattern_to_char.get(pattern, '?')
            text += char
        i += 1
    return text
```
