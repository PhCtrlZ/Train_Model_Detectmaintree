import os
import re
import cv2
import json
import numpy as np

# ================= CONFIG =================
INPUT_DIR  = r"D:\NCKH\Testing_AI\img"
OUTPUT_DIR = r"D:\NCKH\Testing_AI\cropped"   # folder cropped

IMG_OUT = os.path.join(OUTPUT_DIR, "images")
MAN_OUT = os.path.join(OUTPUT_DIR, "manifests")

PATCH_SIZE = 640
OVERLAP = 0.2                 # 20% overlap
GREEN_THRESHOLD = 0.15        # nếu không lọc xanh -> set 0.0
# =========================================

os.makedirs(IMG_OUT, exist_ok=True)
os.makedirs(MAN_OUT, exist_ok=True)

STEP = int(PATCH_SIZE * (1 - OVERLAP))
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def green_ratio(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    return float(np.sum(mask > 0)) / float(img_bgr.shape[0] * img_bgr.shape[1])


def make_crop_base(original_stem: str):
    """
    Rule theo mày:
      images1  -> crop1
      images12 -> crop12
    Nếu tên không đúng dạng images{n} thì fallback: crop_{stem}
    """
    m = re.match(r"^images(\d+)$", original_stem, re.IGNORECASE)
    if m:
        return f"crop{m.group(1)}"
    return f"crop_{original_stem}"


for img_name in sorted(os.listdir(INPUT_DIR)):
    if not img_name.lower().endswith(IMAGE_EXT):
        continue

    img_path = os.path.join(INPUT_DIR, img_name)
    img = cv2.imread(img_path)
    if img is None:
        print(f"[WARN] Không đọc được {img_name}")
        continue

    h, w = img.shape[:2]
    stem = os.path.splitext(img_name)[0]
    crop_base = make_crop_base(stem)

    patch_idx = 1
    manifest = {
        "original_file": img_name,
        "original_stem": stem,
        "crop_base": crop_base,
        "original_width": w,
        "original_height": h,
        "patch_size": PATCH_SIZE,
        "overlap": OVERLAP,
        "step": STEP,
        "green_threshold": GREEN_THRESHOLD,
        "patches": []  # list of {idx, file, x, y, w, h}
    }

    for y in range(0, h - PATCH_SIZE + 1, STEP):
        for x in range(0, w - PATCH_SIZE + 1, STEP):
            patch = img[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

            if GREEN_THRESHOLD > 0 and green_ratio(patch) < GREEN_THRESHOLD:
                continue

            out_name = f"{crop_base}.{patch_idx}.jpg"  # ✅ đúng format mày muốn
            out_path = os.path.join(IMG_OUT, out_name)
            cv2.imwrite(out_path, patch)

            manifest["patches"].append({
                "idx": patch_idx,
                "file": out_name,
                "x": x,
                "y": y,
                "w": PATCH_SIZE,
                "h": PATCH_SIZE
            })

            patch_idx += 1

    man_path = os.path.join(MAN_OUT, f"{crop_base}.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[OK] {img_name} -> {patch_idx-1} patches | manifest: {man_path}")

print("✅ DONE CROP")