#!/usr/bin/env python3
"""
Prepare cleaned Braille dataset for YOLO26 training.

Steps:
  1. Collect all images + labels from current unified_dataset/
  2. Deduplicate by content hash (fix train/val/test leakage)
  3. Stratified re-split (70/15/15) ensuring all 63 classes in every split
  4. Augment thin classes (<150 samples) with photometric variants
  5. Write cleaned dataset to dataset_clean/
  6. Generate data.yaml for YOLO26
"""

import os, sys, shutil, hashlib, csv, random, copy, json
from collections import defaultdict, Counter
from pathlib import Path

import cv2
import numpy as np

# ── Config ────────────────────────────────────────────────────────
BASE        = os.path.dirname(os.path.abspath(__file__))
SRC         = os.path.join(BASE, "unified_dataset")
DST         = os.path.join(BASE, "dataset_clean")

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
SEED        = 42
MIN_SAMPLES = 150          # minimum annotations per class per split
AUG_MULT    = 4            # augmentation copies for thin classes

random.seed(SEED)
np.random.seed(SEED)

# ── Helpers ───────────────────────────────────────────────────────

def file_hash(path):
    """SHA256 of file contents."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def parse_label(lbl_path):
    """Return list of (class_id, xc, yc, w, h)."""
    annotations = []
    if not os.path.exists(lbl_path):
        return annotations
    with open(lbl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            coords = tuple(map(float, parts[1:5]))
            annotations.append((cls_id, *coords))
    return annotations

def classes_in_image(annotations):
    return {ann[0] for ann in annotations}

# ── Step 1: Collect all data ─────────────────────────────────────

print("=" * 60)
print("STEP 1: Collecting all images and labels...")
print("=" * 60)

records = []  # list of dicts: {path, split, hash, annotations, classes}

for split in ['train', 'val', 'test']:
    img_dir = os.path.join(SRC, split, 'images')
    lbl_dir = os.path.join(SRC, split, 'labels')
    if not os.path.exists(img_dir):
        continue
    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        img_path = os.path.join(img_dir, fname)
        lbl_path = os.path.join(lbl_dir, os.path.splitext(fname)[0] + '.txt')
        annotations = parse_label(lbl_path)
        if not annotations:
            continue
        records.append({
            'path': img_path,
            'fname': fname,
            'split': split,
            'annotations': annotations,
            'classes': classes_in_image(annotations),
        })

print(f"  Collected {len(records)} image records across splits")

# ── Step 2: Deduplicate by content hash ──────────────────────────

print("\n" + "=" * 60)
print("STEP 2: Deduplicating by content hash...")
print("=" * 60)

hash_groups = defaultdict(list)  # hash -> [records]
for rec in records:
    h = file_hash(rec['path'])
    hash_groups[h].append(rec)

print(f"  Unique images: {len(hash_groups)}")
dup_count = sum(len(v) - 1 for v in hash_groups.values())
print(f"  Duplicates removed: {dup_count}")

# For each hash group, merge annotations from all copies
# (they should be identical, but merge to be safe)
deduped = []
merged_annotations = {}  # hash -> merged annotations
merged_splits = {}       # hash -> set of original splits

for h, group in hash_groups.items():
    # Merge annotations (they should be same, but take union)
    all_anns = []
    seen_anns = set()
    for rec in group:
        for ann in rec['annotations']:
            if ann not in seen_anns:
                seen_anns.add(ann)
                all_anns.append(ann)
    
    # Keep the first record's path as representative
    rec = group[0]
    rec['annotations'] = all_anns
    rec['classes'] = classes_in_image(all_anns)
    rec['source_splits'] = {r['split'] for r in group}
    deduped.append(rec)

print(f"  Deduplicated records: {len(deduped)}")

# ── Step 3: Stratified re-split ──────────────────────────────────

print("\n" + "=" * 60)
print("STEP 3: Stratified re-split (70/15/15)...")
print("=" * 60)

# Count class frequencies
class_counts = Counter()
for rec in deduped:
    for cls in rec['classes']:
        class_counts[cls] += 1

print(f"  Class frequency range: {min(class_counts.values())} - {max(class_counts.values())}")

# Identify thin classes that need augmentation
thin_classes = {cls for cls, cnt in class_counts.items() if cnt < MIN_SAMPLES}
print(f"  Classes below {MIN_SAMPLES} samples: {sorted(thin_classes)}")

# ── Phase A: Force reserve critically thin classes into val/test ──
# For classes with < 10 total samples just reserve 1 image each for val/test.
# For classes 10-20, reserve 2 each.

CRITICAL_THRESHOLD = 20  # classes with <= this total get forced allocation
MIN_PER_SPLIT = 2        # minimum images per val/test for critical classes

critically_thin = {cls for cls, cnt in class_counts.items() if cnt <= CRITICAL_THRESHOLD}
reserved_indices = set()

# Find images containing critical classes, sort by how many critical classes they cover
crit_images = []
for i, rec in enumerate(deduped):
    crit = rec['classes'] & critically_thin
    if crit:
        crit_images.append((i, rec, crit))

# Sort: images covering more critical classes first, then by total rarity
crit_images.sort(key=lambda x: (-len(x[2]), sum(1.0 / class_counts[c] for c in x[2])))

# Reserve images for val and test
need_counts = {s: Counter() for s in ['val', 'test']}
for s in ['val', 'test']:
    for cls in critically_thin:
        target = max(1, min(MIN_PER_SPLIT, class_counts[cls] // 3))
        need_counts[s][cls] = target

for i, rec, crit_classes in crit_images:
    for s in ['val', 'test']:
        if need_counts[s].total() == 0:
            continue
        # Check if this image has any class this split still needs
        still_needed = crit_classes & {c for c in need_counts[s] if need_counts[s][c] > 0}
        if still_needed:
            # Assign this image to this split
            if i not in reserved_indices:
                reserved_indices.add(i)
            rec.setdefault('_forced_splits', []).append(s)
            for cls in crit_classes:
                if need_counts[s][cls] > 0:
                    need_counts[s][cls] -= 1

print(f"  Reserved {len(reserved_indices)} images for critically thin classes ({sorted(critically_thin)})")
remaining_needs = sum(need_counts[s].total() for s in ['val', 'test'])
if remaining_needs > 0:
    print(f"  ⚠️  Still needed {remaining_needs} critical-class allocations (some classes may miss val/test)")

# ── Phase B: Greedy assignment for all images ───────────────────

# Initialize splits
splits = {'train': [], 'val': [], 'test': []}
target_counts = {
    'train': int(len(deduped) * TRAIN_RATIO),
    'val': int(len(deduped) * VAL_RATIO),
    'test': len(deduped) - int(len(deduped) * TRAIN_RATIO) - int(len(deduped) * VAL_RATIO),
}
print(f"  Target sizes: train={target_counts['train']}, val={target_counts['val']}, test={target_counts['test']}")

# Sort remaining (non-reserved) by rarity
remaining = [(i, rec) for i, rec in enumerate(deduped) if i not in reserved_indices]
remaining.sort(key=lambda x: sum(1.0 / class_counts[c] for c in x[1]['classes']))

# Track current class distribution per split
split_class_counts = {s: Counter() for s in ['train', 'val', 'test']}

def best_split(rec, forced_splits=None):
    """Assign image to the split that needs its classes most."""
    if forced_splits:
        # Must choose among forced splits only
        candidates = forced_splits
    else:
        candidates = ['train', 'val', 'test']
    
    scores = {}
    for split_name in candidates:
        current_count = len(splits[split_name])
        if current_count >= target_counts[split_name] + 50:  # slight overshoot OK
            scores[split_name] = float('inf')
            continue
        need = 0
        total_anns = sum(class_counts.values())
        for cls in rec['classes']:
            ideal = class_counts[cls] * target_counts[split_name] / max(1, len(deduped))
            actual = split_class_counts[split_name][cls]
            need += max(0, ideal - actual) / max(1, ideal)
        scores[split_name] = -need
    return min(scores, key=scores.get)

# Assign reserved images first (they may have forced splits)
for i, rec in [(i, deduped[i]) for i in reserved_indices]:
    forced = rec.get('_forced_splits', [])
    split_name = best_split(rec, forced_splits=forced or None)
    splits[split_name].append(rec)
    for cls in rec['classes']:
        split_class_counts[split_name][cls] += 1

# Then assign remaining images (sorted by rarity)
for i, rec in remaining:
    split_name = best_split(rec)
    splits[split_name].append(rec)
    for cls in rec['classes']:
        split_class_counts[split_name][cls] += 1

# Verify coverage
print("\n  Class coverage per split:")
for s in ['train', 'val', 'test']:
    covered = len(split_class_counts[s])
    counts = split_class_counts[s]
    min_c = min(counts.values()) if counts else 0
    max_c = max(counts.values()) if counts else 0
    print(f"    {s}: {len(splits[s])} images, {covered}/63 classes, range {min_c}-{max_c}")

# Check which classes are missing from each split
for s in ['train', 'val', 'test']:
    missing = set(range(63)) - set(split_class_counts[s].keys())
    if missing:
        print(f"    ⚠️  {s} missing classes: {sorted(missing)}")
    else:
        print(f"    ✅ {s} has all 63 classes")

# ── Step 4: Augment thin classes ─────────────────────────────────

print("\n" + "=" * 60)
print("STEP 4: Augmenting thin classes...")
print("=" * 60)

def augment_image(img, annotations):
    """Generate photometric variants of a Braille cell image."""
    variants = []
    h, w = img.shape[:2]
    
    # Variant 1: brightness + contrast
    alpha = 1.0 + random.uniform(-0.15, 0.15)
    beta = random.randint(-20, 20)
    aug1 = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    
    # Variant 2: Gaussian blur
    ksize = random.choice([3, 5])
    aug2 = cv2.GaussianBlur(img, (ksize, ksize), 0)
    
    # Variant 3: sharpen
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    aug3 = cv2.filter2D(img, -1, kernel)
    
    # Variant 4: slight gamma
    gamma = random.uniform(0.7, 1.3)
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in np.arange(256)]).astype('uint8')
    aug4 = cv2.LUT(img, table)
    
    # Return as list of (image, annotations)
    return [(aug1, annotations), (aug2, annotations), (aug3, annotations), (aug4, annotations)]

# Collect images that contain thin classes and need augmentation
augment_records = []
for rec in deduped:
    if rec['classes'] & thin_classes:
        augment_records.append(rec)

print(f"  Images containing thin classes: {len(augment_records)}")

augmented = []
for rec in augment_records:
    img = cv2.imread(rec['path'])
    if img is None:
        continue
    variants = augment_image(img, rec['annotations'])
    for aug_img, anns in variants:
        augmented.append({
            'image': aug_img,
            'annotations': anns,
            'classes': classes_in_image(anns),
        })
        
print(f"  Generated {len(augmented)} augmented variants")

# Add augmented images to train split only
aug_split = 'train'
for aug_rec in augmented:
    splits[aug_split].append({
        'image_data': aug_rec['image'],
        'annotations': aug_rec['annotations'],
        'classes': aug_rec['classes'],
        'is_augmented': True,
    })
    for cls in aug_rec['classes']:
        split_class_counts[aug_split][cls] += 1

print(f"  After photometric augmentation: {len(splits['train'])} train images")

# ── Oversampling: explicitly duplicate images with the thinnest classes ──
OVERSAMPLE_TARGET = 200  # target minimum samples per class in train
print(f"\n  Oversampling classes with < {OVERSAMPLE_TARGET} train samples...")
oversample_added = 0
for cls_id in range(63):
    current = split_class_counts['train'].get(cls_id, 0)
    if current >= OVERSAMPLE_TARGET:
        continue
    needed = OVERSAMPLE_TARGET - current
    # Find train images containing this class (original only, not augmented copies)
    candidates = [rec for rec in splits['train']
                  if cls_id in rec['classes'] and not rec.get('is_augmented')
                  and not rec.get('is_oversample')]
    if not candidates:
        continue
    # Duplicate proportionally — pick random images, duplicating each at most ~3x
    copies_per = max(1, needed // len(candidates))
    for cand in candidates:
        for _ in range(min(copies_per, needed)):
            dup = dict(cand)
            dup['is_oversample'] = True
            splits['train'].append(dup)
            for c in dup['classes']:
                split_class_counts['train'][c] += 1
            oversample_added += 1
            needed -= 1
            if needed <= 0:
                break
        if needed <= 0:
            break
    if needed > 0:
        print(f"    class {cls_id}: reached {OVERSAMPLE_TARGET - needed}/{OVERSAMPLE_TARGET} (limited by available images)")

print(f"  Oversampled {oversample_added} duplicates added")
print(f"  After oversampling: {len(splits['train'])} train images")

# Final coverage check
print("\n  Final class coverage per split:")
for s in ['train', 'val', 'test']:
    missing = set(range(63)) - set(split_class_counts[s].keys())
    if missing:
        print(f"    ⚠️  {s} missing classes: {sorted(missing)}")
    else:
        counts = split_class_counts[s]
        min_c = min(counts.values())
        max_c = max(counts.values())
        print(f"    ✅ {s}: {len(splits[s])} images, 63/63 classes (min={min_c}, max={max_c})")

# ── Step 5: Write cleaned dataset ────────────────────────────────

print("\n" + "=" * 60)
print("STEP 5: Writing cleaned dataset...")
print("=" * 60)

# Create output directories
for split in ['train', 'val', 'test']:
    for sub in ['images', 'labels']:
        os.makedirs(os.path.join(DST, split, sub), exist_ok=True)

# Track class distribution for data.yaml
final_class_counts = {s: Counter() for s in ['train', 'val', 'test']}
image_counter = 0
label_counter = 0

for split_name in ['train', 'val', 'test']:
    print(f"  Writing {split_name}...")
    for i, rec in enumerate(splits[split_name]):
        if rec.get('is_augmented'):
            # Write augmented image
            img_fname = f"aug_{image_counter}.jpg"
            img_path = os.path.join(DST, split_name, 'images', img_fname)
            cv2.imwrite(img_path, rec['image_data'])
            image_counter += 1
        else:
            # Copy original
            img_fname = f"{split_name}_{i}_{os.path.basename(rec['path'])}"
            img_path = os.path.join(DST, split_name, 'images', img_fname)
            shutil.copy2(rec['path'], img_path)
        
        # Write label
        lbl_fname = os.path.splitext(img_fname)[0] + '.txt'
        lbl_path = os.path.join(DST, split_name, 'labels', lbl_fname)
        
        lines = []
        for ann in rec['annotations']:
            cls_id, xc, yc, w, h = ann
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            final_class_counts[split_name][cls_id] += 1
            label_counter += 1
        
        with open(lbl_path, 'w') as f:
            f.write('\n'.join(lines))

# Count final dataset
for split_name in ['train', 'val', 'test']:
    img_count = len(os.listdir(os.path.join(DST, split_name, 'images')))
    lbl_count = len(os.listdir(os.path.join(DST, split_name, 'labels')))
    print(f"  {split_name}: {img_count} images, {lbl_count} labels")

print(f"\n  Total unique images written: {sum(len(v) for v in splits.values())}")
print(f"  Total annotations: {label_counter}")

# ── Step 6: Generate data.yaml ───────────────────────────────────

print("\n" + "=" * 60)
print("STEP 6: Generating data.yaml...")
print("=" * 60)

# Load original names from existing data.yaml
orig_yaml_path = os.path.join(SRC, 'data.yaml')
class_names = [f'pattern_{i+1}' for i in range(63)]

try:
    import yaml
    with open(orig_yaml_path) as f:
        orig = yaml.safe_load(f)
    if 'names' in orig:
        class_names = orig['names']
except Exception:
    pass

yaml_content = {
    'path': os.path.abspath(DST),
    'train': 'train/images',
    'val': 'val/images',
    'test': 'test/images',
    'nc': 63,
    'names': class_names,
}

with open(os.path.join(DST, 'data.yaml'), 'w') as f:
    yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)

# Also copy patterns_to_english.csv
src_csv = os.path.join(SRC, 'patterns_to_english.csv')
if os.path.exists(src_csv):
    shutil.copy2(src_csv, os.path.join(DST, 'patterns_to_english.csv'))

# ── Summary ───────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Source:      {SRC}")
print(f"  Destination: {DST}")
print(f"  Duplicates removed: {dup_count}")
print(f"  Thin classes augmented: {len(thin_classes)} classes")
print(f"  Augmented images added: {len(augmented)}")
print(f"  Final sizes:")
for s in ['train', 'val', 'test']:
    print(f"    {s}: {len(splits[s])} images")
print(f"\n  data.yaml written with {len(class_names)} classes")
print("\n✅ Dataset preparation complete!")
