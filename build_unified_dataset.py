#!/usr/bin/env python3
"""
Unified YOLO Dataset Builder — English Grade 1 Braille (63 dot-pattern classes)

Merges: grade1_dataset_updated, BrailleDataset (Roboflow), AngelinaDataset,
         braille_segment_character_natural/character_label

Output: unified_dataset/ with train/val/test splits and data.yaml
"""

import os, sys, json, shutil, glob, csv, yaml
from xml.etree import ElementTree
from collections import Counter, defaultdict

# ── Paths ──────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(BASE, "unified_dataset")

ANGELINA      = os.path.join(BASE, "AngelinaDataset")
GRADE1        = os.path.join(BASE, "grade1_dataset_updated")
BRAILLE_ROBO  = os.path.join(BASE, "BrailleDataset")
CHAR_LABEL    = os.path.join(BASE, "braille_segment_character_natural", "character_label")

# ── English Braille → Dot-pattern mapping (1-indexed = Angelina convention) ──
# dot values: dot1=1, dot2=2, dot3=4, dot4=8, dot5=16, dot6=32

ENGLISH_BRAILLE = {
    # lowercase a-z
    'a': 1,   'b': 3,   'c': 9,   'd': 25,  'e': 17,
    'f': 11,  'g': 27,  'h': 19,  'i': 10,  'j': 26,
    'k': 5,   'l': 7,   'm': 13,  'n': 29,  'o': 21,
    'p': 15,  'q': 31,  'r': 23,  's': 14,  't': 30,
    'u': 37,  'v': 39,  'w': 58,  'x': 45,  'y': 61,  'z': 53,
    # digits share patterns with a-j (context: preceded by number indicator)
    '0': 26,  '1': 1,   '2': 3,   '3': 9,   '4': 25,
    '5': 17,  '6': 11,  '7': 27,  '8': 19,  '9': 10,
    # special indicators
    'capital': 56,   # dots 4,5,6
    'number':  60,   # dots 3,4,5,6
    'dot_4':   8,    # dot 4 only
    # Ibero-American accented chars (Spanish/Portuguese Braille standard)
    'aAgudo':       55,  # á
    'aCircunflexo': 47,  # â
    'aCrase':       61,  # à  (same as ñ/y)
    'aTio':         59,  # ã
    'cedilha':      47,  # ç  (same as â/ê)
    'eAgudo':       55,  # é  (same as á)
    'eCircunflexo': 47,  # ê  (same as â/ç)
    'iAgudo':       12,  # í
    'oAgudo':       53,  # ó  (same as z)
    'oCircunflexo': 59,  # ô  (same as ã/õ)
    'oTio':         59,  # õ  (same as ã/ô)
    'uAgudo':       51,  # ú
    # enye/ñ from grade1 dataset
    'enye':  61,   # ñ = dots 1,3,4,5,6
    'ENYE':  61,   # ñ uppercase (same pattern)
}

# Grade1 67-class → 63 dot-pattern (0-indexed for YOLO)
GRADE1_NAMES = ['0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','ENYE','F','G','H','I','J','K','L','M','N','O',
    'P','Q','R','S','T','U','V','W','X','Y','Z',
    'a','b','c','capital','d','dot_4','e','enye','f','g','h','i','j',
    'k','l','m','n','number','o','p','q','r','s','t','u','v','w','x','y','z']

GRADE1_TO_PATTERN = {}
for cid, name in enumerate(GRADE1_NAMES):
    if name.lower() in ENGLISH_BRAILLE:
        GRADE1_TO_PATTERN[cid] = ENGLISH_BRAILLE[name.lower()]
    elif name in ENGLISH_BRAILLE:
        GRADE1_TO_PATTERN[cid] = ENGLISH_BRAILLE[name]
    else:
        # fallback: try lowercase
        GRADE1_TO_PATTERN[cid] = ENGLISH_BRAILLE.get(name.lower(), -1)

# BrailleDataset (Roboflow) 48-class names → dot pattern
BRAILLE48_NAMES = ['0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q',
    'R','S','T','U','V','W','X','Y','Z',
    'aAgudo','aCircunflexo','aCrase','aTio','cedilha','eAgudo','eCircunflexo',
    'iAgudo','oAgudo','oCircunflexo','oTio','uAgudo']

BRAILLE48_TO_PATTERN = {}
for cid, name in enumerate(BRAILLE48_NAMES):
    key = name if name in ENGLISH_BRAILLE else name.lower()
    BRAILLE48_TO_PATTERN[cid] = ENGLISH_BRAILLE.get(key, -1)

# ── Helpers ────────────────────────────────────────────────────────

def dot_string_to_int(dot_str):
    """Convert '1456' → 57 (1+8+16+32)"""
    dot_map = {'1': 1, '2': 2, '3': 4, '4': 8, '5': 16, '6': 32}
    return sum(dot_map.get(ch, 0) for ch in dot_str.strip())

def yolo_line(class_id_1indexed, xc, yc, w, h):
    """YOLO format line (0-indexed class)"""
    return f"{class_id_1indexed - 1} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"

def ensure_split_dirs(split):
    for sub in ['images', 'labels']:
        os.makedirs(os.path.join(OUT, split, sub), exist_ok=True)

def copy_image(src, split, new_name=None):
    dest_name = new_name or os.path.basename(src)
    dest = os.path.join(OUT, split, 'images', dest_name)
    if not os.path.exists(dest):
        shutil.copy2(src, dest)
    return dest_name

def write_label(split, img_name, lines):
    label_name = os.path.splitext(img_name)[0] + '.txt'
    path = os.path.join(OUT, split, 'labels', label_name)
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    return path

# ── Dataset Converters ────────────────────────────────────────────

stats = Counter()
per_dataset = defaultdict(Counter)

def convert_grade1():
    """grade1_dataset_updated: 67-class YOLO → 63-class dot pattern"""
    print("\n=== Converting grade1_dataset_updated (67→63) ===")
    for split in ['train', 'valid', 'test']:
        out_split = 'val' if split == 'valid' else split
        ensure_split_dirs(out_split)
        img_dir = os.path.join(GRADE1, split, 'images')
        lbl_dir = os.path.join(GRADE1, split, 'labels')
        if not os.path.exists(img_dir):
            continue
        for fname in os.listdir(img_dir):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(img_dir, fname)
            lbl_path = os.path.join(lbl_dir, os.path.splitext(fname)[0] + '.txt')
            if not os.path.exists(lbl_path):
                continue
            with open(lbl_path) as f:
                raw_lines = f.readlines()
            new_lines = []
            for line in raw_lines:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                old_class = int(parts[0])
                pattern = GRADE1_TO_PATTERN.get(old_class, -1)
                if pattern < 1 or pattern > 63:
                    continue
                xc, yc, w, h = map(float, parts[1:5])
                new_lines.append(yolo_line(pattern, xc, yc, w, h))
                stats['grade1'] += 1
                per_dataset['grade1'][pattern] += 1
            if new_lines:
                img_name = copy_image(img_path, out_split, f"g1_{fname}")
                write_label(out_split, img_name, new_lines)
    print(f"  grade1 done: {stats['grade1']} annotations")

def convert_angelina():
    """AngelinaDataset: CSV → YOLO. Already 63-class."""
    print("\n=== Converting AngelinaDataset (CSV→YOLO) ===")
    for folder in ['books', 'handwritten', 'uploaded/test2']:
        folder_path = os.path.join(ANGELINA, folder)
        if not os.path.exists(folder_path):
            continue
        # Determine split from train.txt/val.txt
        for split_file, out_split in [('train.txt', 'train'), ('val.txt', 'val')]:
            split_path = os.path.join(folder_path, split_file)
            if not os.path.exists(split_path):
                continue
            ensure_split_dirs(out_split)
            with open(split_path) as f:
                rel_paths = [line.strip().replace('\\', '/') for line in f if line.strip()]
            for rel in rel_paths:
                img_path = os.path.join(folder_path, rel)
                csv_path = img_path.replace('.jpg', '.csv')
                if not os.path.exists(img_path) or not os.path.exists(csv_path):
                    continue
                img = None  # We don't need to read image; CSV coords are normalized
                img_name = copy_image(img_path, out_split)
                new_lines = []
                try:
                    with open(csv_path) as cf:
                        reader = csv.reader(cf, delimiter=';')
                        for row in reader:
                            if len(row) < 5:
                                continue
                            left, top, right, bottom, label = row
                            try:
                                label_int = int(float(label))
                            except (ValueError, TypeError):
                                continue
                            if not (1 <= label_int <= 63):
                                continue
                            left, top, right, bottom = map(float, [left, top, right, bottom])
                            w = right - left
                            h = bottom - top
                            if w <= 0 or h <= 0:
                                continue
                            xc = left + w / 2
                            yc = top + h / 2
                            new_lines.append(yolo_line(label_int, xc, yc, w, h))
                            stats['angelina'] += 1
                            per_dataset['angelina'][label_int] += 1
                except Exception as e:
                    print(f"  Warning: {csv_path}: {e}")
                    continue
                if new_lines:
                    write_label(out_split, img_name, new_lines)
    print(f"  angelina done: {stats['angelina']} annotations")

def convert_character_label():
    """character_label: LabelMe JSON + VOC XML + ICDAR TXT → YOLO.
       String labels like '1456' → int dot patterns."""
    print("\n=== Converting character_label (JSON/XML/TXT→YOLO) ===")

    # --- Subset A: LabelMe JSON (org) ---
    for split_name, out_split in [('train', 'train'), ('test', 'val')]:
        src_dir = os.path.join(CHAR_LABEL, 'org', split_name)
        if not os.path.exists(src_dir):
            continue
        ensure_split_dirs(out_split)
        for fname in os.listdir(src_dir):
            if not fname.endswith('.json'):
                continue
            json_path = os.path.join(src_dir, fname)
            try:
                with open(json_path) as f:
                    data = json.load(f)
            except Exception:
                continue
            img_rel = data.get('imagePath', '')
            img_path = os.path.join(src_dir, img_rel)
            if not os.path.exists(img_path):
                # Try same dir as json
                img_path = os.path.join(src_dir, os.path.splitext(fname)[0] + '.jpg')
                if not os.path.exists(img_path):
                    continue
            img_w = data.get('imageWidth', 1)
            img_h = data.get('imageHeight', 1)
            if img_w <= 0 or img_h <= 0:
                continue
            img_name = copy_image(img_path, out_split, f"cl_{os.path.basename(img_path)}")
            new_lines = []
            for shape in data.get('shapes', []):
                label_str = shape.get('label', '')
                # Labels are concatenated dot strings like "1", "145", "123456"
                # Always parse as dot concatenation, never as integer
                pattern = dot_string_to_int(label_str)
                if not (1 <= pattern <= 63):
                    continue
                pts = shape.get('points', [])
                if len(pts) < 2:
                    continue
                x1, y1 = pts[0]
                x2, y2 = pts[1]
                x_min, x_max = min(x1, x2), max(x1, x2)
                y_min, y_max = min(y1, y2), max(y1, y2)
                xc = ((x_min + x_max) / 2) / img_w
                yc = ((y_min + y_max) / 2) / img_h
                bw = (x_max - x_min) / img_w
                bh = (y_max - y_min) / img_h
                if bw <= 0 or bh <= 0:
                    continue
                new_lines.append(yolo_line(pattern, xc, yc, bw, bh))
                stats['char_label'] += 1
                per_dataset['char_label'][pattern] += 1
            if new_lines:
                write_label(out_split, img_name, new_lines)

    # --- Subset B: ICDAR TXT format ---
    for split_name, out_split in [('train', 'train'), ('test', 'val')]:
        src_dir = os.path.join(CHAR_LABEL, 'icdar-2015-data', split_name)
        if not os.path.exists(src_dir):
            continue
        ensure_split_dirs(out_split)
        for fname in os.listdir(src_dir):
            if not fname.endswith('.txt'):
                continue
            # Skip ground-truth prefix files; the image has same base name
            # The ICDAR format has per-image txt files like gt_xxx.txt and img files like xxx.jpg
            if fname.startswith('gt_'):
                continue
            base = os.path.splitext(fname)[0]
            # Try to find corresponding gt file
            gt_path = os.path.join(src_dir, f'gt_{fname}')
            if not os.path.exists(gt_path):
                # Try the regular txt as label (some datasets use different naming)
                gt_path = os.path.join(src_dir, fname)
            img_path = os.path.join(src_dir, f'{base}.jpg')
            if not os.path.exists(img_path):
                continue
            try:
                with open(gt_path) as f:
                    gt_lines = f.readlines()
            except Exception:
                continue
            # Get image dimensions
            import cv2
            img_cv = cv2.imread(img_path)
            if img_cv is None:
                continue
            img_h, img_w = img_cv.shape[:2]
            img_name = copy_image(img_path, out_split, f"icdar_{os.path.basename(img_path)}")
            new_lines = []
            for line in gt_lines:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                if len(parts) >= 9:
                    # Quadrilateral format: x1,y1,x2,y2,x3,y3,x4,y4,class_id
                    try:
                        coords = list(map(float, parts[:8]))
                        label_str = parts[8].strip()
                        pattern = dot_string_to_int(label_str)
                    except (ValueError, IndexError):
                        continue
                    if not (1 <= pattern <= 63):
                        continue
                    xs = coords[0::2]
                    ys = coords[1::2]
                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)
                    xc = ((x_min + x_max) / 2) / img_w
                    yc = ((y_min + y_max) / 2) / img_h
                    bw = (x_max - x_min) / img_w
                    bh = (y_max - y_min) / img_h
                    if bw <= 0 or bh <= 0:
                        continue
                    new_lines.append(yolo_line(pattern, xc, yc, bw, bh))
                    stats['char_label'] += 1
                    per_dataset['char_label'][pattern] += 1
            if new_lines:
                write_label(out_split, img_name, new_lines)

    # --- Subset C: VOC XML ---
    voc_dir = os.path.join(CHAR_LABEL, 'voc-data', 'Annotations')
    jpeg_dir = os.path.join(CHAR_LABEL, 'voc-data', 'JPEGImages')
    if os.path.exists(voc_dir) and os.path.exists(jpeg_dir):
        for train_test_file, out_split in [('train.txt', 'train'), ('test.txt', 'val')]:
            set_path = os.path.join(CHAR_LABEL, 'voc-data', 'ImageSets', 'Main', train_test_file)
            if not os.path.exists(set_path):
                continue
            ensure_split_dirs(out_split)
            with open(set_path) as f:
                base_names = [line.strip() for line in f if line.strip()]
            for base in base_names:
                xml_path = os.path.join(voc_dir, f'{base}.xml')
                if not os.path.exists(xml_path):
                    continue
                try:
                    tree = ElementTree.parse(xml_path)
                    root = tree.getroot()
                except Exception:
                    continue
                img_path = os.path.join(jpeg_dir, f'{base}.jpg')
                if not os.path.exists(img_path):
                    img_path = os.path.join(jpeg_dir, f'{base}.png')
                if not os.path.exists(img_path):
                    continue
                size = root.find('size')
                if size is None:
                    continue
                img_w = int(size.find('width').text)
                img_h = int(size.find('height').text)
                if img_w <= 0 or img_h <= 0:
                    continue
                img_name = copy_image(img_path, out_split, f"voc_{os.path.basename(img_path)}")
                new_lines = []
                for obj in root.findall('object'):
                    name = obj.find('name')
                    if name is None:
                        continue
                    pattern = dot_string_to_int(name.text)
                    if not (1 <= pattern <= 63):
                        continue
                    bbox = obj.find('bndbox')
                    if bbox is None:
                        continue
                    xmin = int(bbox.find('xmin').text)
                    ymin = int(bbox.find('ymin').text)
                    xmax = int(bbox.find('xmax').text)
                    ymax = int(bbox.find('ymax').text)
                    xc = ((xmin + xmax) / 2) / img_w
                    yc = ((ymin + ymax) / 2) / img_h
                    bw = (xmax - xmin) / img_w
                    bh = (ymax - ymin) / img_h
                    if bw <= 0 or bh <= 0:
                        continue
                    new_lines.append(yolo_line(pattern, xc, yc, bw, bh))
                    stats['char_label'] += 1
                    per_dataset['char_label'][pattern] += 1
                if new_lines:
                    write_label(out_split, img_name, new_lines)
    print(f"  char_label done: {stats['char_label']} annotations")

def convert_braille48():
    """BrailleDataset (Roboflow): 48-class YOLO → 63-class dot pattern"""
    print("\n=== Converting BrailleDataset Roboflow (48→63) ===")
    for split in ['train', 'valid', 'test']:
        out_split = 'val' if split == 'valid' else split
        ensure_split_dirs(out_split)
        img_dir = os.path.join(BRAILLE_ROBO, split, 'images')
        lbl_dir = os.path.join(BRAILLE_ROBO, split, 'labels')
        if not os.path.exists(img_dir):
            continue
        for fname in os.listdir(img_dir):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(img_dir, fname)
            lbl_path = os.path.join(lbl_dir, os.path.splitext(fname)[0] + '.txt')
            if not os.path.exists(lbl_path):
                continue
            with open(lbl_path) as f:
                raw_lines = f.readlines()
            new_lines = []
            for line in raw_lines:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                old_class = int(parts[0])
                pattern = BRAILLE48_TO_PATTERN.get(old_class, -1)
                if pattern < 1 or pattern > 63:
                    continue
                xc, yc, w, h = map(float, parts[1:5])
                new_lines.append(yolo_line(pattern, xc, yc, w, h))
                stats['braille48'] += 1
                per_dataset['braille48'][pattern] += 1
            if new_lines:
                img_name = copy_image(img_path, out_split, f"rf_{fname}")
                write_label(out_split, img_name, new_lines)
    print(f"  braille48 done: {stats['braille48']} annotations")

# ── Generate data.yaml ─────────────────────────────────────────────

def generate_data_yaml():
    print("\n=== Generating data.yaml ===")
    content = {
        'path': os.path.abspath(OUT),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': 63,
        'names': [f'pattern_{i}' for i in range(1, 64)]
    }
    with open(os.path.join(OUT, 'data.yaml'), 'w') as f:
        yaml.dump(content, f, default_flow_style=False, sort_keys=False)
    print("  data.yaml written")

# ── Validation ─────────────────────────────────────────────────────

def validate():
    print("\n=== Validating Unified Dataset ===")
    total_images = 0
    total_labels = 0
    class_dist = Counter()
    errors = []

    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(OUT, split, 'images')
        lbl_dir = os.path.join(OUT, split, 'labels')
        if not os.path.exists(img_dir):
            continue
        images = set(os.listdir(img_dir))
        labels = set(os.listdir(lbl_dir))
        total_images += len(images)

        # Check label-image correspondence
        label_basenames = {os.path.splitext(f)[0] for f in labels if f.endswith('.txt')}
        img_basenames   = {os.path.splitext(f)[0] for f in images}

        missing_labels = img_basenames - label_basenames
        missing_images = label_basenames - img_basenames
        if missing_labels:
            errors.append(f"{split}: {len(missing_labels)} images missing labels")
        if missing_images:
            errors.append(f"{split}: {len(missing_images)} labels missing images")

        # Count classes
        for lbl in labels:
            if not lbl.endswith('.txt'):
                continue
            lbl_path = os.path.join(lbl_dir, lbl)
            try:
                with open(lbl_path) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            cls = int(line.split()[0])
                            class_dist[cls] += 1
                            total_labels += 1
            except Exception as e:
                errors.append(f"{lbl}: {e}")

    print(f"  Total images: {total_images}")
    print(f"  Total annotations: {total_labels}")
    print(f"  Classes represented: {len(class_dist)}/63")

    # Per-class breakdown
    print(f"\n  Class distribution (top 20):")
    print(f"  {'Pattern':>8} | {'Count':>8}")
    print(f"  {'-'*8}-+-{'-'*8}")
    for cls, cnt in class_dist.most_common(20):
        print(f"  {cls+1:>8} | {cnt:>8}")  # display as 1-indexed

    missing_classes = set(range(63)) - set(class_dist.keys())
    if missing_classes:
        print(f"\n  ⚠️  Missing classes (0-indexed): {sorted(missing_classes)}")
        print(f"     (1-indexed patterns: {[c+1 for c in sorted(missing_classes)]})")

    if errors:
        print(f"\n  ❌ Errors ({len(errors)}):")
        for e in errors[:10]:
            print(f"    - {e}")
    else:
        print(f"\n  ✅ No structural errors found")

    # Per-dataset contribution
    print(f"\n  Per-dataset contribution:")
    for ds, cnts in sorted(per_dataset.items()):
        print(f"    {ds}: {sum(cnts.values())} annotations across {len(cnts)} classes")

    return class_dist

# ── Main ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    # Clean out old contents
    for split in ['train', 'val', 'test']:
        for sub in ['images', 'labels']:
            d = os.path.join(OUT, split, sub)
            if os.path.exists(d):
                for f in os.listdir(d):
                    os.remove(os.path.join(d, f))
            os.makedirs(d, exist_ok=True)

    convert_grade1()
    convert_angelina()
    convert_character_label()
    convert_braille48()
    generate_data_yaml()
    validate()

    print("\n✅ Done! Unified dataset at:", OUT)
    print(f"   Total annotations: {sum(stats.values())}")
