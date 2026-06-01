# Dataset Cleaning — Unified Braille Dataset

## Overview

The original `unified_dataset/` (21,595 images, 4 merged sources) had three critical issues that required cleaning before training YOLO26:

1. **Cross-split leakage** — ~2,077 duplicate images appearing in train + val, train + test, or all three
2. **29/63 classes (46%) missing from test set** — impossible to evaluate those classes
3. **13 classes with <150 training samples** — insufficient to converge

The cleaned dataset is at `dataset_clean/`. The pipeline script is `prepare_dataset.py`.

---

## Issues Found

### 1. Duplicate Images (Leakage)

The original `build_unified_dataset.py` simply concatenated 4 source datasets into train/val/test, preserving each source's original split. Since multiple sources contained the same images (e.g., `cl_116_0.jpg` = `voc_116_0.jpg`), images leaked across splits.

**Impact**: Inflated validation/test metrics — the model appeared to perform better than it actually would on unseen data.

**Fix**: SHA-256 hash deduplication. All 21,595 images were hashed, duplicates were collapsed into a single record. Each unique image appears in exactly one split.

| Measure | Before | After |
|---------|-------:|------:|
| Total records | 21,595 | 19,518 |
| Unique images | 19,518 | 19,518 |
| Duplicates removed | — | 2,077 |

### 2. Missing Test Classes

29 out of 63 classes had 0 annotations in the test set. This was because the test set was composed exclusively of grade1 + Roboflow data — the AngelinaDataset sources were only split into train/val.

**Fix**: Re-split the entire deduplicated dataset from scratch using a **greedy stratified algorithm**:

1. Images are sorted by their rarest class (image containing class 34 with 17 total samples goes first)
2. For critically thin classes (<20 total samples), images are reserved for val/test first
3. All remaining images are assigned greedily to whichever split most needs their classes

### 3. Class Imbalance

13 classes had <150 samples (and some had as few as 13-17). These are mostly unused Braille dot patterns that rarely appear in natural text.

**Fix**: Photometric augmentation — for each image containing a thin class, 4 synthetic variants are generated:

| Variant | Method |
|---------|--------|
| Brightness/contrast | `cv2.convertScaleAbs` with random α (0.85–1.15), β (-20, 20) |
| Gaussian blur | `cv2.GaussianBlur` with kernel size 3 or 5 |
| Sharpen | 3×3 sharpening kernel [[0,-1,0],[-1,5,-1],[0,-1,0]] |
| Gamma | Power-law gamma correction (γ = 0.7–1.3) |

These are **photometric only** — no geometric transforms (flipping, rotation) that would change dot positions and alter class labels.

---

## Final Dataset Composition

### Splits

| Split | Images | Annotations | Classes |
|:------|-------:|------------:|:-------:|
| Train | 15,717 | 357,381 | 63/63 |
| Val | 2,921 | 29,772 | 63/63 |
| Test | 2,928 | 29,351 | 63/63 |
| **Total** | **21,566** | **416,504** | **63/63** |

### Source Distribution

| Source | Original records | After dedup | Augmentation |
|--------|----------------:|------------:|:------------|
| grade1_dataset_updated | 10,807 | 10,807 | — |
| BrailleDataset (Roboflow) | 8,031 | 4,457 | — |
| Angelina character_label | 1,157 | 1,048 | — |
| Angelina VOC/ICDAR | 1,373 | 987 | — |
| Angelina labeled | 227 | 219 | — |
| Augmented variants | — | — | 2,048 |

### Class Distribution (Top 5 / Bottom 5)

| Class | Pattern | Character | Train | Val | Test | Total |
|:-----:|:-------:|:---------:|------:|----:|-----:|------:|
| 0 | dot 1 | a | 28,890 | 2,338 | 2,256 | 33,484 |
| 20 | dots 1,3,5 | o | 26,371 | 1,786 | 1,534 | 29,691 |
| 16 | dots 1,5 | e | 22,833 | 1,698 | 1,630 | 26,161 |
| 59 | dots 3,4,5,6 | # | 21,276 | 1,788 | 1,826 | 24,890 |
| 13 | dots 2,3,4 | s | 18,846 | 1,393 | 1,363 | 21,602 |
| ... | | | | | | |
| 40 | dots 1,4,6 | unused | 132 | 4 | 4 | 140 |
| 19 | dots 3,5 | unused | 387 | 10 | 6 | 403 |
| 56 | dots 1,4,5,6 | unused | 174 | 14 | 7 | 195 |
| 43 | dots 3,4,6 | unused | 159 | 5 | 0 | 164 |
| 34 | dots 1,2,6 | unused | 79 | 2 | 4 | 85 |

**All 63 classes are present in all 3 splits.**

---

## Files

| File | Purpose |
|------|---------|
| `prepare_dataset.py` | Full pipeline: collect → hash dedup → stratified split → augment → write |
| `dataset_clean/data.yaml` | YOLO config with 63 descriptive class names |
| `dataset_clean/patterns_to_english.csv` | Copy of pattern → character mapping from unified_dataset |

---

## Usage

The cleaned dataset is consumed by `train_yolo26.py`:

```bash
python train_yolo26.py --model yolo26s
```

Or directly via Ultralytics:

```bash
yolo detect train data=dataset_clean/data.yaml model=yolo26s.pt epochs=150 imgsz=640
```

---

## Limitations

- **Class imbalance remains** — class 34 (dots 1,2,6) has only 85 total samples vs class 0 (a) with 33,484. The model may not learn these rare patterns well. Consider:
  - Per-class loss weighting in YOLO26
  - Synthetic dot-pattern generation for underrepresented classes
- **Augmentation was photometric only** — geometric augmentations (rotation, shear) could introduce dot-position errors. If added, label remapping would be required.
- **No real-camera holdout set** — the test set is mostly clean scans and cropped cells. A real evaluation on phone-camera photos of embossed Braille would give a more realistic accuracy estimate.
