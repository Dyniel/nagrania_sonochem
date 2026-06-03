from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "preview"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

CANDIDATES = sorted(PREVIEW.glob("temp-*_middle.png"))

print("[INFO] candidates:", len(CANDIDATES))
for p in CANDIDATES[:5]:
    print("[INFO]", p.name)

if not CANDIDATES:
    raise SystemExit("[ERROR] No temp-*_middle.png files found.")

def detect_circle(img_gray):
    h, w = img_gray.shape

    blur = cv2.GaussianBlur(img_gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=80,
        param1=70,
        param2=20,
        minRadius=25,
        maxRadius=120,
    )

    if circles is None:
        return None

    circles = np.round(circles[0]).astype(int)

    scored = []
    yy, xx = np.ogrid[:h, :w]

    for x, y, r in circles:
        if x < r or y < r or x + r >= w or y + r >= h:
            continue

        # Rurka zwykle jest w górno-środkowej części obrazu preview.
        # Odrzucamy oczywiste śmieci z tła.
        if not (150 < x < 1750 and 100 < y < 900):
            continue

        inside = (xx - x) ** 2 + (yy - y) ** 2 < (0.75 * r) ** 2
        ring = np.logical_and(
            (xx - x) ** 2 + (yy - y) ** 2 > (0.85 * r) ** 2,
            (xx - x) ** 2 + (yy - y) ** 2 < (1.15 * r) ** 2,
        )

        inside_mean = img_gray[inside].mean() if inside.any() else 0
        ring_mean = img_gray[ring].mean() if ring.any() else 0
        local_contrast = abs(float(ring_mean) - float(inside_mean))

        # Preferujemy obiekty okrągłe o sensownym kontraście.
        score = local_contrast + 0.15 * ring_mean

        scored.append((score, x, y, r))

    if not scored:
        return None

    scored.sort(reverse=True)
    _, x, y, r = scored[0]
    return int(x), int(y), int(r)

all_rois = {}

for img_path in CANDIDATES:
    print(f"[SCAN] {img_path.name}")

    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[WARN] cannot read {img_path}")
        continue

    circle = detect_circle(img)
    if circle is None:
        print(f"[WARN] no circle detected: {img_path.name}")
        continue

    cx, cy, r = circle

    margin_x = int(1.25 * r)
    margin_y = int(1.25 * r)

    x0 = max(0, cx - margin_x)
    x1 = min(img.shape[1], cx + margin_x)
    y0 = max(0, cy - margin_y)
    y1 = min(img.shape[0], cy + margin_y)

    video_name = img_path.name.replace("_middle.png", ".mp4")

    roi = {
        "mode": "auto_circle_per_video",
        "preview_file": img_path.name,
        "video_file": video_name,
        "center_x": int(cx),
        "center_y": int(cy),
        "radius": int(r),
        "circle_roi": {
            "type": "circle",
            "cx": int(cx),
            "cy": int(cy),
            "r": int(r)
        },
        "rect_roi": {
            "type": "rect",
            "x": int(x0),
            "y": int(y0),
            "w": int(x1 - x0),
            "h": int(y1 - y0)
        }
    }

    all_rois[video_name] = roi

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(img, cmap="gray")

    circle_patch = plt.Circle((cx, cy), r, fill=False, linewidth=2)
    rect_patch = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, linewidth=2)

    ax.add_patch(circle_patch)
    ax.add_patch(rect_patch)
    ax.set_title(video_name)
    ax.set_xlim(max(0, x0 - 120), min(img.shape[1], x1 + 120))
    ax.set_ylim(min(img.shape[0], y1 + 120), max(0, y0 - 120))
    ax.grid()
    fig.tight_layout()

    out_png = RESULTS / f"roi_{img_path.stem}.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print(f"[OK] {video_name}: cx={cx}, cy={cy}, r={r}, preview={out_png.name}")

out_json = RESULTS / "roi_auto_per_video.json"
with open(out_json, "w") as f:
    json.dump(all_rois, f, indent=2)

print("[DONE] saved:", out_json)
print("[DONE] detected:", len(all_rois), "of", len(CANDIDATES))
