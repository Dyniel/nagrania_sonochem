from pathlib import Path
import argparse
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "preview"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

def radial_profile_edges(gray, cx, cy, r_min, r_max, n_angles=360):
    h, w = gray.shape
    angles = np.linspace(0, 2*np.pi, n_angles, endpoint=False)
    radii = np.arange(r_min, r_max + 1)

    profiles = []

    for a in angles:
        xs = cx + radii * np.cos(a)
        ys = cy + radii * np.sin(a)

        valid = (xs >= 0) & (xs < w-1) & (ys >= 0) & (ys < h-1)
        xs = xs[valid]
        ys = ys[valid]
        rr = radii[valid]

        if len(xs) < 10:
            continue

        vals = cv2.remap(
            gray,
            xs.astype(np.float32)[None, :],
            ys.astype(np.float32)[None, :],
            interpolation=cv2.INTER_LINEAR
        )[0]

        profiles.append((rr, vals.astype(np.float32)))

    if not profiles:
        return None

    common_r = np.arange(r_min, r_max + 1)
    stack = []

    for rr, vals in profiles:
        interp = np.interp(common_r, rr, vals)
        stack.append(interp)

    mean_profile = np.mean(np.stack(stack), axis=0)

    # Szukamy najsilniejszej zmiany jasności na zewnętrznej krawędzi rurki.
    smooth = cv2.GaussianBlur(mean_profile.reshape(1, -1), (1, 9), 0).ravel()
    grad = np.abs(np.gradient(smooth))

    # Pomijamy pierwsze kilka px, bo centrum/kropla może robić artefakty.
    ignore = max(5, int(0.08 * len(common_r)))
    grad[:ignore] = 0

    best_idx = int(np.argmax(grad))
    best_r = int(common_r[best_idx])

    return best_r, common_r, mean_profile, grad

def process_image(img_path, cx0, cy0, r0, search_margin):
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Cannot read {img_path}")

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Lokalna korekta centrum: szukamy dużego okrągłego obiektu tylko w okolicy centrum.
    # Ale nie pozwalamy uciec na tło.
    cx, cy = int(cx0), int(cy0)

    r_min = max(20, int(r0 - search_margin))
    r_max = int(r0 + search_margin)

    edge = radial_profile_edges(blur, cx, cy, r_min, r_max)
    if edge is None:
        r = int(r0)
    else:
        r, common_r, mean_profile, grad = edge

    # Zewnętrzna średnica rurki + minimalny margines.
    r_outer = int(round(r * 1.03))

    x0 = max(0, cx - r_outer)
    x1 = min(gray.shape[1], cx + r_outer)
    y0 = max(0, cy - r_outer)
    y1 = min(gray.shape[0], cy + r_outer)

    return gray, {
        "center_x": int(cx),
        "center_y": int(cy),
        "outer_radius": int(r_outer),
        "raw_edge_radius": int(r),
        "rect_roi": {
            "x": int(x0),
            "y": int(y0),
            "w": int(x1 - x0),
            "h": int(y1 - y0)
        },
        "circle_roi": {
            "cx": int(cx),
            "cy": int(cy),
            "r": int(r_outer)
        }
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cx", type=int, required=True)
    ap.add_argument("--cy", type=int, required=True)
    ap.add_argument("--r", type=int, required=True)
    ap.add_argument("--search-margin", type=int, default=50)
    ap.add_argument("--pattern", default="temp-*_middle.png")
    args = ap.parse_args()

    images = sorted(PREVIEW.glob(args.pattern))
    print("[INFO] images:", len(images))

    if not images:
        raise SystemExit("[ERROR] no images found")

    rois = {}

    for img_path in images:
        video_name = img_path.name.replace("_middle.png", ".mp4")
        print("[SCAN]", video_name)

        gray, roi = process_image(
            img_path,
            cx0=args.cx,
            cy0=args.cy,
            r0=args.r,
            search_margin=args.search_margin
        )

        roi["mode"] = "manual_center_radial_edge_fixed_per_video"
        roi["video_file"] = video_name
        roi["preview_file"] = img_path.name
        rois[video_name] = roi

        cx = roi["center_x"]
        cy = roi["center_y"]
        r_outer = roi["outer_radius"]
        r_raw = roi["raw_edge_radius"]
        rect = roi["rect_roi"]

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(gray, cmap="gray")

        ax.add_patch(plt.Circle((cx, cy), r_outer, fill=False, linewidth=2))
        ax.add_patch(plt.Circle((cx, cy), r_raw, fill=False, linewidth=1, linestyle="--"))
        ax.add_patch(plt.Rectangle(
            (rect["x"], rect["y"]),
            rect["w"],
            rect["h"],
            fill=False,
            linewidth=2
        ))

        ax.set_title(video_name + " | fixed outer diameter ROI")
        ax.set_xlim(max(0, rect["x"] - 80), min(gray.shape[1], rect["x"] + rect["w"] + 80))
        ax.set_ylim(min(gray.shape[0], rect["y"] + rect["h"] + 80), max(0, rect["y"] - 80))
        ax.grid()
        fig.tight_layout()

        out_png = RESULTS / f"fixed_tube_roi_{img_path.stem}.png"
        fig.savefig(out_png, dpi=180)
        plt.close(fig)

        print(f"[OK] cx={cx} cy={cy} r={r_outer} raw={r_raw} -> {out_png.name}")

    out_json = RESULTS / "fixed_tube_roi_per_video.json"
    with open(out_json, "w") as f:
        json.dump(rois, f, indent=2)

    print("[DONE]", out_json)

if __name__ == "__main__":
    main()
