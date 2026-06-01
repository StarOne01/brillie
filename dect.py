import cv2
import numpy as np
from sklearn.cluster import DBSCAN

# ─────────────────────────────────────────────
# CONFIGURATION  (only touch these)
# ─────────────────────────────────────────────
IMAGE_PATH = "nandha.jpeg"
MIN_AREA   = 20     # blob min px² — lower for small/faint dots
MAX_AREA   = 900    # blob max px² — raise if dots look large
DEBUG      = True   # prints dot count, pitch, per-cell breakdown

# ─────────────────────────────────────────────
# COMPLETE BRAILLE GRADE-1 LOOKUP TABLE
# Key = frozenset of active dot positions (1–6)
# ─────────────────────────────────────────────
#   Dot layout inside a cell:
#       1 · 4
#       2 · 5
#       3 · 6
BRAILLE_MAP = {
    frozenset([1]):             'a',
    frozenset([1,2]):           'b',
    frozenset([1,4]):           'c',
    frozenset([1,4,5]):         'd',
    frozenset([1,5]):           'e',
    frozenset([1,2,4]):         'f',
    frozenset([1,2,4,5]):       'g',
    frozenset([1,2,5]):         'h',
    frozenset([2,4]):           'i',
    frozenset([2,4,5]):         'j',
    frozenset([1,3]):           'k',
    frozenset([1,2,3]):         'l',
    frozenset([1,3,4]):         'm',
    frozenset([1,3,4,5]):       'n',
    frozenset([1,3,5]):         'o',
    frozenset([1,2,3,4]):       'p',
    frozenset([1,2,3,4,5]):     'q',
    frozenset([1,2,3,5]):       'r',
    frozenset([2,3,4]):         's',
    frozenset([2,3,4,5]):       't',
    frozenset([1,3,6]):         'u',
    frozenset([1,2,3,6]):       'v',
    frozenset([2,4,5,6]):       'w',
    frozenset([1,3,4,6]):       'x',
    frozenset([1,3,4,5,6]):     'y',
    frozenset([1,3,5,6]):       'z',
    # numbers (after # indicator)
    frozenset([3,4,5,6]):       '#',
    frozenset([2]):             ',',
    frozenset([2,5]):           ':',
    frozenset([2,3]):           ';',
    frozenset([2,3,5,6]):       '.',
    frozenset([2,3,6]):         '!',
    frozenset([2,5,6]):         '"',
    frozenset([2,3,5]):         '?',
    frozenset([3,6]):           '-',
    frozenset([1,6]):           '@',   # capital indicator
    frozenset([3,4,5]):         '/',
}

# ─────────────────────────────────────────────
# STEP 1 — Detect dots as blobs
# ─────────────────────────────────────────────
def detect_dots(path):
    img  = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE in LAB space for uniform contrast boost
    lab       = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b   = cv2.split(lab)
    clahe     = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    l         = clahe.apply(l)
    enhanced  = cv2.merge([l, a, b])
    enhanced  = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    gray_enh  = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    p = cv2.SimpleBlobDetector_Params()
    p.filterByArea        = True;  p.minArea        = MIN_AREA; p.maxArea = MAX_AREA
    p.filterByCircularity = True;  p.minCircularity = 0.4
    p.filterByConvexity   = True;  p.minConvexity   = 0.6
    p.filterByInertia     = True;  p.minInertiaRatio = 0.3
    det = cv2.SimpleBlobDetector_create(p)

    # Try both polarities; keep whichever finds more dots
    kp_normal   = det.detect(gray_enh)
    kp_inverted = det.detect(cv2.bitwise_not(gray_enh))
    kp = kp_normal if len(kp_normal) >= len(kp_inverted) else kp_inverted

    coords = np.array([[k.pt[0], k.pt[1]] for k in kp], dtype=float)
    return img, coords

# ─────────────────────────────────────────────
# STEP 2 — Estimate dot pitch from nearest-
#           neighbour distances (robust)
# ─────────────────────────────────────────────
def estimate_pitch(coords):
    """
    The smallest typical distance between any two dots is the
    intra-cell dot spacing.  Use the 20th percentile of all
    nearest-neighbour distances to be robust against outliers.
    """
    if len(coords) < 2:
        return 25.0
    diff  = coords[:, None, :] - coords[None, :, :]      # N×N×2
    dists = np.sqrt((diff ** 2).sum(axis=2))              # N×N
    np.fill_diagonal(dists, np.inf)
    nn    = dists.min(axis=1)                             # nearest neighbour per dot
    return float(np.percentile(nn, 20))

# ─────────────────────────────────────────────
# STEP 3 — Group dots into text lines, then
#           into cells, then into positions
# ─────────────────────────────────────────────
def assign_dot_position(dot_x, dot_y, ref_x, ref_y, pitch):
    """
    Given a dot at (dot_x, dot_y) and the cell's top-left reference
    corner (ref_x, ref_y), return the Braille position 1–6.

    Positions:
      1(col0,row0)  4(col1,row0)
      2(col0,row1)  5(col1,row1)
      3(col0,row2)  6(col1,row2)
    """
    col = round((dot_x - ref_x) / pitch)   # 0 = left, 1 = right
    row = round((dot_y - ref_y) / pitch)   # 0 = top, 1 = mid, 2 = bot
    col = max(0, min(1, col))
    row = max(0, min(2, row))
    return row + 1 + col * 3               # maps to 1–6

def decode(coords, pitch):
    if len(coords) == 0:
        return ""

    # ── A. Find text lines: cluster y with eps = 2.2 × pitch
    #       (captures all 3 dot rows of a cell; gaps between lines are larger)
    y_lab = DBSCAN(eps=2.2 * pitch, min_samples=1).fit(
                coords[:, 1].reshape(-1, 1)).labels_
    line_ids = sorted(set(y_lab),
                      key=lambda lid: coords[y_lab == lid, 1].mean())

    result = ""
    for lid in line_ids:
        line_dots = coords[y_lab == lid]

        # ── B. Find y-row grid for this line
        #       k-means with k=3 → top / mid / bottom row y-centres
        #       (falls back to single-row if the line has few dots)
        row_ys = find_row_centres(line_dots[:, 1], pitch)

        # ── C. Find cell columns: cluster x with eps = 1.25 × pitch
        #       This groups left and right dot-columns of the same cell together
        #       while keeping adjacent cells separate (gap ≈ 1.5 × pitch between cells)
        x_lab = DBSCAN(eps=1.25 * pitch, min_samples=1).fit(
                    line_dots[:, 0].reshape(-1, 1)).labels_
        cell_ids = sorted(set(x_lab),
                          key=lambda cid: line_dots[x_lab == cid, 0].mean())

        for cid in cell_ids:
            cell_dots = line_dots[x_lab == cid]

            # Reference corner of this cell
            ref_x = cell_dots[:, 0].min()
            ref_y = row_ys[0]           # top row y-centre of the line

            active = set()
            for x, y in cell_dots:
                pos = assign_dot_position(x, y, ref_x, ref_y, pitch)
                active.add(pos)

            key  = frozenset(active)
            char = BRAILLE_MAP.get(key, f'[{sorted(active)}]')
            result += char

            if DEBUG:
                print(f"  cell x≈{ref_x:.0f}  dots={len(cell_dots)}"
                      f"  active={sorted(active)}  → '{char}'")

    return result

def find_row_centres(ys, pitch):
    """Cluster dot y-values into up to 3 row centres."""
    if len(ys) == 0:
        return [0.0, pitch, 2 * pitch]
    unique_y = np.unique(np.round(ys / (pitch * 0.6)).astype(int))
    if len(unique_y) >= 3:
        # Use actual quantised positions
        labs = DBSCAN(eps=0.7 * pitch, min_samples=1).fit(ys.reshape(-1, 1)).labels_
        centres = sorted([ys[labs == l].mean() for l in set(labs)])
        # Pad to 3 rows
        while len(centres) < 3:
            centres.append(centres[-1] + pitch)
        return centres[:3]
    else:
        # Fewer than 3 distinct rows — synthesise from minimum y
        y0 = ys.min()
        return [y0, y0 + pitch, y0 + 2 * pitch]

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
img, coords = detect_dots(IMAGE_PATH)
print(f"Dots found    : {len(coords)}")

if len(coords) == 0:
    print("No dots detected. Try lowering MIN_AREA.")
else:
    pitch = estimate_pitch(coords)
    print(f"Dot pitch     : {pitch:.1f} px")
    print(f"Expected cells: ~{len(coords) / 3:.0f}–{len(coords)}")
    print()

    text = decode(coords, pitch)

    print(f"\n{'='*40}")
    print(f"📖 Decoded: {text}")
    print(f"{'='*40}")

    # Draw dots on image for inspection
    for x, y in coords:
        cv2.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)
    cv2.imwrite("result_geometric.jpg", img)
    print("Dot positions saved → result_geometric.jpg")