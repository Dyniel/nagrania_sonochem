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
if not CANDIDATES:
    raise SystemExit("[ERROR] No temp-*_middle.png files found.")

def detect_outer_tube(gray):
    h, w = gray.shape

    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Jasna zewnętrzna rurka/outlet. Kropla/menisk może być ciemniejsza albo jaśniejsza,
    # ale zewnętrzna rurka tworzy największy lokalny jasny komponent.
    p85 = np.percentile(blur, 85)
    p92 = np.percentile(blur, 92)

    candidates = []

    for thr in [p85, p92, 120, 140, 160, 180]:
        mask = (blur >= thr).astype(np.uint8) * 255

        # Zamykamy przerwy w pierścieniu/obrysie.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            cx, cy = centroids[i]

            # Filtry zdroworozsądkowe dla outletu na tych kadrach.
            if area < 5000:
                continue
            if bw < 80 or bh < 80:
                continue
            if bw > 700 or bh > 700:
                continue
            if not (100 < cx < w - 100 and 100 < cy < h - 100):
                continue

            aspect = bw / max(1, bh)
            if not (0.55 < aspect < 1.8):
                continue

            comp = (labels == i).astype(np.uint8) * 255
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            cnt = max(contours, key=cv2.contourArea)
            (mx, my), radius = cv2.minEnclosingCircle(cnt)

            if radius < 45 or radius > 260:
                continue

            # Preferujemy większy zewnętrzny obrys, nie małą kroplę.
            score = area + 1500 * radius

            candidates.append({
                "score": float(score),
                "x": int(x),
                "y": int(y),
                "w": int(bw),
                "h": int(bh),
                "area": int(area),
                "cx": float(mx),
                "cy": float(my),
                "r": float(radius),
                "thr": float(thr),
            })

    if not candidates:
        return None

    candidates = sorted(candidates, key=lambda d: d["score"], reverse=True)
    best = candidates[0]

    return best

all_rois = {}

for img_path in CANDIDATES:
    print(f"[SCAN] {img_path.name}")

    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print(f"[WARN] cannot read {img_path}")
        continue

    det = detect_outer_tube(gray)
    if det is None:
        print(f"[WARN] no outer tube detected: {img_path.name}")
        continue

    cx = int(round(det["cx"]))
    cy = int(round(det["cy"]))
    r = int(round(det["r"]))

    # Używamy zewnętrznej średnicy. Dodajemy mały margines na rozmycie krawędzi.
    margin = int(0.08 * r)
    r_outer = r + margin

    x0 = max(0, cx - r_outer)
    x1 = min(gray.shape[1], cx + r_outer)
    y0 = max(0, cy - r_outer)
    y1 = min(gray.shape[0], cy + r_outer)

    video_name = img_path.name.replace("_middle.png", ".mp4")

    roi = {
        "mode": "outer_tube_fixed_per_video",
        "preview_file": img_path.name,
        "video_file": video_name,
        "center_x": int(cx),
        "center_y": int(cy),
        "outer_radius": int(r_outer),
        "raw_detected_radius": int(r),
        "circle_roi": {
            "type": "circle",
            "cx": int(cx),
            "cy": int(cy),
            "r": int(r_outer)
        },
        "rect_roi": {
            "type": "rect",
            "x": int(x0),
            "y": int(y0),
            "w": int(x1 - x0),
            "h": int(y1 - y0)
        },
        "detection": det
    }

    all_rois[video_name] = roi

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(gray, cmap="gray")

    ax.add_patch(plt.Circle((cx, cy), r_outer, fill=False, linewidth=2))
    ax.add_patch(plt.Circle((cx, cy), r, fill=False, linewidth=1, linestyle="--"))
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, linewidth=2))

    ax.set_title(video_name + " | outer tube ROI")
    ax.set_xlim(max(0, x0 - 100), min(gray.shape[1], x1 + 100))
    ax.set_ylim(min(gray.shape[0], y1 + 100), max(0, y0 - 100))
    ax.grid()
    fig.tight_layout()

    out_png = RESULTS / f"outer_tube_roi_{img_path.stem}.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print(
        f"[OK] {video_name}: cx={cx}, cy={cy}, r_outer={r_outer}, "
        f"raw_r={r}, area={det['area']}, preview={out_png.name}"
    )

out_json = RESULTS / "outer_tube_roi_per_video.json"
with open(out_json, "w") as f:
    json.dump(all_rois, f, indent=2)

print("[DONE] saved:", out_json)
print("[DONE] detected:", len(all_rois), "of", len(CANDIDATES))
