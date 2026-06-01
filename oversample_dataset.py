# Oversample thin classes in dataset_clean/train by duplicating images
# Target: bring classes 34, 40, 43 to >= 200 samples each.

import os, shutil, random
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
DST  = os.path.join(BASE, "dataset_clean")
IMG  = os.path.join(DST, "train", "images")
LBL  = os.path.join(DST, "train", "labels")

TARGET = 200
THIN = {34, 40, 43}

# Count current distribution
train_counts = Counter()
image_class_map = {}  # base_name -> set of classes
label_files = [f for f in os.listdir(LBL) if f.endswith('.txt')]

for fname in label_files:
    with open(os.path.join(LBL, fname)) as f:
        classes = set()
        for line in f:
            cls = int(line.strip().split()[0])
            classes.add(cls)
            train_counts[cls] += 1
        image_class_map[fname] = classes

all_base_names = list(image_class_map.keys())
random.seed(42)

copies_added = 0
for cls_id in sorted(THIN):
    current = train_counts.get(cls_id, 0)
    if current >= TARGET:
        print(f"  class {cls_id}: {current} samples — already at target")
        continue
    needed = TARGET - current
    candidates = [b for b, cs in image_class_map.items() if cls_id in cs]
    if not candidates:
        print(f"  class {cls_id}: no images found!")
        continue
    # Duplicate randomly, each at most 3 times
    copies_per = max(1, needed // len(candidates))
    made = 0
    for _ in range(3):  # up to 3 rounds over candidates
        random.shuffle(candidates)
        for base_name in candidates:
            if made >= needed:
                break
            # Copy image and label with new name
            stem = os.path.splitext(base_name)[0]
            new_stem = f"oversample_{copies_added}"
            img_path = os.path.join(IMG, f"{stem}.jpg")
            new_img  = os.path.join(IMG, f"{new_stem}.jpg")
            lbl_path = os.path.join(LBL, base_name)
            new_lbl  = os.path.join(LBL, f"{new_stem}.txt")
            if os.path.exists(img_path) and not os.path.exists(new_img):
                shutil.copy2(img_path, new_img)
                shutil.copy2(lbl_path, new_lbl)
                train_counts[cls_id] += 1
                made += 1
                copies_added += 1
        if made >= needed:
            break
    print(f"  class {cls_id}: {current} -> {train_counts[cls_id]} ({made} copies)")

print(f"\nTotal oversample copies added: {copies_added}")
print("Done.")
