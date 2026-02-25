import os
import re
import cv2
import json
import numpy as np

# ============== CONFIG ==============
ORIGINAL_DIR = r"D:\NCKH\Testing_AI\img"
DETECTED_DIR = r"D:\NCKH\Testing_AI\detected"
MERGED_DIR   = r"D:\NCKH\Testing_AI\merged"

# Nếu có manifest từ tool crop:
MANIFEST_DIR = r"D:\NCKH\Testing_AI\cropped\manifests"

# Các folder có thể chứa label YOLO (.txt)
LABEL_DIRS = [
    DETECTED_DIR,                          # cùng folder ảnh detected
    os.path.join(DETECTED_DIR, "labels"),  # detected\labels
]

PATCH_SIZE = 640
OVERLAP = 0.2
GREEN_THRESHOLD = 0.15   # nếu crop không lọc xanh -> 0.0

# Chấm đỏ tâm bbox
DOT_RADIUS = 2
DOT_COLOR_BGR = (0, 0, 255)  # đỏ
# ====================================

os.makedirs(MERGED_DIR, exist_ok=True)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
STEP = int(PATCH_SIZE * (1 - OVERLAP))

# ---------- helpers ----------
def find_original_by_stem(stem: str):
    for fn in os.listdir(ORIGINAL_DIR):
        s, ext = os.path.splitext(fn)
        if s == stem and ext.lower() in IMAGE_EXT:
            return os.path.join(ORIGINAL_DIR, fn)
    return None

def green_ratio(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    return float(np.sum(mask > 0)) / float(img_bgr.shape[0] * img_bgr.shape[1])

def compute_kept_positions(original_bgr):
    """Rebuild vị trí patch theo scan-order + filter xanh (fallback nếu không có manifest)."""
    h, w = original_bgr.shape[:2]
    kept = []
    for y in range(0, h - PATCH_SIZE + 1, STEP):
        for x in range(0, w - PATCH_SIZE + 1, STEP):
            patch = original_bgr[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            if GREEN_THRESHOLD > 0 and green_ratio(patch) < GREEN_THRESHOLD:
                continue
            kept.append((x, y))  # (x,y)
    return kept

def weight_map(h, w):
    wx = 1.0 - np.abs(np.linspace(-1, 1, w, dtype=np.float32))
    wy = 1.0 - np.abs(np.linspace(-1, 1, h, dtype=np.float32))
    return wy[:, None] * wx[None, :]

def paste_weight_wins(dst_img, dst_w, patch, top, left):
    """Ghép patch chồng overlap kiểu 'weight wins' để không bị blur."""
    ph, pw = patch.shape[:2]
    H, W = dst_img.shape[:2]
    y2 = min(top + ph, H)
    x2 = min(left + pw, W)
    ph2 = y2 - top
    pw2 = x2 - left
    if ph2 <= 0 or pw2 <= 0:
        return

    patch = patch[:ph2, :pw2]
    wmap = weight_map(ph2, pw2)

    cur_w = dst_w[top:y2, left:x2]
    mask = wmap > cur_w
    cur_w[mask] = wmap[mask]
    dst_w[top:y2, left:x2] = cur_w

    region = dst_img[top:y2, left:x2]
    region[mask] = patch[mask]
    dst_img[top:y2, left:x2] = region

def load_manifest(crop_base: str):
    """manifest map idx -> (x,y)"""
    if not MANIFEST_DIR or not os.path.isdir(MANIFEST_DIR):
        return None
    man_path = os.path.join(MANIFEST_DIR, f"{crop_base}.json")
    if not os.path.exists(man_path):
        return None
    with open(man_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mp = {}
    for p in data.get("patches", []):
        mp[int(p["idx"])] = (int(p["x"]), int(p["y"]))
    return mp

def find_label_file(stem_no_ext: str):
    """Tìm file .txt label tương ứng theo stem."""
    candidates = [
        f"{stem_no_ext}.txt",
        stem_no_ext.replace("detected_", "") + ".txt",  # fallback nếu label không có detected_
    ]
    for d in LABEL_DIRS:
        for c in candidates:
            p = os.path.join(d, c)
            if os.path.exists(p):
                return p
    return None

def read_yolo_centers(label_path: str, patch_w: int, patch_h: int):
    """
    Đọc YOLO txt: class x_center y_center w h [conf]
    -> trả list[(cx_px, cy_px)]
    """
    centers = []
    if not label_path or not os.path.exists(label_path):
        return centers
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                xc = float(parts[1])
                yc = float(parts[2])
                cx = int(round(xc * patch_w))
                cy = int(round(yc * patch_h))
                centers.append((cx, cy))
    except Exception:
        pass
    return centers

# ---------- parse detected filename ----------
# detected_crop_100_0215_0002.1.jpg  -> orig=100_0215_0002, idx=1, crop_base=crop_100_0215_0002
re_det = re.compile(r"^detected_crop_(?P<orig>.+)\.(?P<idx>\d+)$")

groups = {}  # orig_stem -> list[(img_path, idx, crop_base, stem_no_ext)]
for fn in os.listdir(DETECTED_DIR):
    ext = os.path.splitext(fn)[1].lower()
    if ext not in IMAGE_EXT:
        continue

    stem = os.path.splitext(fn)[0]
    m = re_det.match(stem)

    if not m:
        # fallback: crop_100_0215_0002.1.jpg
        if stem.startswith("crop_"):
            m2 = re.match(r"^crop_(?P<orig>.+)\.(?P<idx>\d+)$", stem)
            if not m2:
                print("[WARN] Skip (không parse được):", fn)
                continue
            orig = m2.group("orig")
            idx = int(m2.group("idx"))
        else:
            print("[WARN] Skip (không parse được):", fn)
            continue
    else:
        orig = m.group("orig")
        idx = int(m.group("idx"))

    crop_base = f"crop_{orig}"
    groups.setdefault(orig, []).append((os.path.join(DETECTED_DIR, fn), idx, crop_base, stem))

# ---------- merge ----------
for orig, items in groups.items():
    orig_path = find_original_by_stem(orig)
    if not orig_path:
        print(f"[ERROR] Không tìm thấy ảnh gốc cho orig={orig}")
        continue

    original = cv2.imread(orig_path)
    if original is None:
        print(f"[ERROR] Không đọc được ảnh gốc: {orig_path}")
        continue

    H, W = original.shape[:2]
    out = np.zeros((H, W, 3), dtype=np.uint8)
    bestw = np.zeros((H, W), dtype=np.float32)

    items.sort(key=lambda t: t[1])  # sort by idx
    crop_base = items[0][2]

    idx_to_xy = load_manifest(crop_base)

    if idx_to_xy is None:
        kept = compute_kept_positions(original)  # list[(x,y)]
        idx_to_xy = {}
        for k, (img_path, idx, _, _) in enumerate(items):
            if k >= len(kept):
                break
            idx_to_xy[idx] = kept[k]
        if len(kept) != len(items):
            print(f"[WARN] {orig}: kept={len(kept)} detected={len(items)} -> có thể lệch nếu config crop khác")

    # 1) Ghép patch ảnh detected
    for img_path, idx, _, stem_no_ext in items:
        if idx not in idx_to_xy:
            continue

        x0, y0 = idx_to_xy[idx]
        patch = cv2.imread(img_path)
        if patch is None:
            continue

        paste_weight_wins(out, bestw, patch, y0, x0)

    # 2) Vẽ chấm đỏ tâm bbox (đọc từ label YOLO)
    #    (vẽ sau cùng để chấm đỏ không bị patch khác đè)
    for img_path, idx, _, stem_no_ext in items:
        if idx not in idx_to_xy:
            continue

        x0, y0 = idx_to_xy[idx]
        patch = cv2.imread(img_path)
        if patch is None:
            continue

        ph, pw = patch.shape[:2]
        label_path = find_label_file(stem_no_ext)

        centers = read_yolo_centers(label_path, pw, ph)
        if not centers:
            # Không có label thì bỏ qua (không thể biết bbox thật)
            continue

        for (cx, cy) in centers:
            gx = x0 + cx
            gy = y0 + cy
            if 0 <= gx < W and 0 <= gy < H:
                cv2.circle(out, (gx, gy), DOT_RADIUS, DOT_COLOR_BGR, thickness=-1)

    out_path = os.path.join(MERGED_DIR, f"{orig}_merged.jpg")
    cv2.imwrite(out_path, out)
    print(f"[OK] merged: {out_path}")

print("✅ DONE MERGE ALL")