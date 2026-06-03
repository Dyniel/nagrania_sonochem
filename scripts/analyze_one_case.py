from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "mp4" / "temp-06032025160801.mp4"
OUT = ROOT / "results" / "one_case_temp-06032025160801"
OUT.mkdir(parents=True, exist_ok=True)

roi = {
    "video": "temp-06032025160801.mp4",
    "cx": 393,
    "cy": 471,
    "rx": 144,
    "ry": 131,
    "angle": 0,
    "inner_ratio": 0.52
}

cap = cv2.VideoCapture(str(VIDEO))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO}")

fps = float(cap.get(cv2.CAP_PROP_FPS))
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("[INFO] video:", VIDEO)
print("[INFO] fps:", fps)
print("[INFO] frames:", n_frames)
print("[INFO] size:", width, height)

cx = int(roi["cx"])
cy = int(roi["cy"])
rx = int(roi["rx"])
ry = int(roi["ry"])
angle = float(roi["angle"])
inner_ratio = float(roi["inner_ratio"])

outer_mask = np.zeros((height, width), dtype=np.uint8)
inner_mask = np.zeros((height, width), dtype=np.uint8)

cv2.ellipse(outer_mask, (cx, cy), (rx, ry), angle, 0, 360, 255, -1)
cv2.ellipse(
    inner_mask,
    (cx, cy),
    (int(rx * inner_ratio), int(ry * inner_ratio)),
    angle,
    0,
    360,
    255,
    -1,
)

ys, xs = np.where(inner_mask > 0)
x0, x1 = xs.min(), xs.max()
y0, y1 = ys.min(), ys.max()

mask_pixels = int((inner_mask > 0).sum())
print("[INFO] inner mask pixels:", mask_pixels)
print("[INFO] crop:", x0, y0, x1, y1)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
ok, first = cap.read()
if not ok:
    raise RuntimeError("Cannot read first frame")

first_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
first_crop = first.copy()
overlay = first.copy()
overlay[outer_mask > 0] = (0, 0, 255)
overlay[inner_mask > 0] = (0, 255, 0)
blend = cv2.addWeighted(first, 0.65, overlay, 0.35, 0)

cv2.imwrite(str(OUT / "roi_overlay_first_frame.png"), blend)

sample_step = 1
rows = []
profiles = []
background_values = []

baseline_frames = min(120, n_frames)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

print("[INFO] collecting baseline...")
for i in range(baseline_frames):
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    vals = gray[inner_mask > 0].astype(np.float32)
    background_values.append(vals)

if not background_values:
    raise RuntimeError("No baseline frames read")

background_stack = np.stack(background_values, axis=0)
baseline_mean_image_value = float(background_stack.mean())
baseline_std = float(background_stack.std())
baseline_p10 = float(np.percentile(background_stack, 10))
baseline_p90 = float(np.percentile(background_stack, 90))

print("[INFO] baseline mean:", baseline_mean_image_value)
print("[INFO] baseline std:", baseline_std)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

writer_path = OUT / "overlay_preview.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(str(writer_path), fourcc, min(fps, 30), (width, height))

print("[INFO] analyzing frames...")

for frame_idx in range(n_frames):
    ok, frame = cap.read()
    if not ok:
        break

    if frame_idx % sample_step != 0:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    vals = gray[inner_mask > 0].astype(np.float32)

    mean = float(vals.mean())
    std = float(vals.std())
    p10 = float(np.percentile(vals, 10))
    p50 = float(np.percentile(vals, 50))
    p90 = float(np.percentile(vals, 90))
    contrast = p90 - p10

    mixing_index = 1.0 - (std / baseline_std) if baseline_std > 1e-8 else np.nan
    delta_mean = mean - baseline_mean_image_value
    delta_std = std - baseline_std

    crop = gray[y0:y1+1, x0:x1+1]
    crop_mask = inner_mask[y0:y1+1, x0:x1+1] > 0

    masked_crop = crop.astype(np.float32)
    masked_crop[~crop_mask] = np.nan
    profile_x = np.nanmean(masked_crop, axis=0)
    profiles.append(profile_x)

    rows.append({
        "frame": frame_idx,
        "time_s": frame_idx / fps,
        "mean": mean,
        "std": std,
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "contrast_p90_p10": contrast,
        "mixing_index": mixing_index,
        "delta_mean_vs_baseline": delta_mean,
        "delta_std_vs_baseline": delta_std,
    })

    if frame_idx % max(1, int(fps / min(fps, 30))) == 0:
        ov = frame.copy()
        edge_outer = cv2.Canny(outer_mask, 100, 200)
        edge_inner = cv2.Canny(inner_mask, 100, 200)
        ov[edge_outer > 0] = (0, 0, 255)
        ov[edge_inner > 0] = (0, 255, 0)
        writer.write(ov)

    if frame_idx % 300 == 0:
        print(f"[PROGRESS] frame {frame_idx}/{n_frames}")

cap.release()
writer.release()

df = pd.DataFrame(rows)
df.to_csv(OUT / "metrics.csv", index=False)

profiles = np.stack(profiles, axis=0)
np.save(OUT / "profiles_x.npy", profiles)

with open(OUT / "roi_used.json", "w") as f:
    json.dump({
        "roi": roi,
        "fps": fps,
        "n_frames": n_frames,
        "width": width,
        "height": height,
        "inner_mask_pixels": mask_pixels,
        "baseline_frames": baseline_frames,
        "baseline_mean": baseline_mean_image_value,
        "baseline_std": baseline_std,
    }, f, indent=2)

plt.figure(figsize=(10, 4))
plt.plot(df["time_s"], df["mean"])
plt.xlabel("Time [s]")
plt.ylabel("Mean intensity in inner mask")
plt.title("Mean intensity over time")
plt.tight_layout()
plt.savefig(OUT / "mean_intensity.png", dpi=200)
plt.close()

plt.figure(figsize=(10, 4))
plt.plot(df["time_s"], df["std"])
plt.xlabel("Time [s]")
plt.ylabel("Intensity std in inner mask")
plt.title("Intensity heterogeneity over time")
plt.tight_layout()
plt.savefig(OUT / "std_intensity.png", dpi=200)
plt.close()

plt.figure(figsize=(10, 4))
plt.plot(df["time_s"], df["mixing_index"])
plt.xlabel("Time [s]")
plt.ylabel("Mixing index")
plt.title("Mixing index: 1 - std(t)/std_baseline")
plt.axhline(0, linestyle="--", linewidth=1)
plt.tight_layout()
plt.savefig(OUT / "mixing_index.png", dpi=200)
plt.close()

plt.figure(figsize=(10, 4))
plt.plot(df["time_s"], df["contrast_p90_p10"])
plt.xlabel("Time [s]")
plt.ylabel("P90 - P10 intensity")
plt.title("Robust contrast over time")
plt.tight_layout()
plt.savefig(OUT / "contrast_p90_p10.png", dpi=200)
plt.close()

plt.figure(figsize=(10, 6))
plt.imshow(profiles, aspect="auto", cmap="gray")
plt.xlabel("Position across inner mask crop [px]")
plt.ylabel("Frame index")
plt.title("Kymograph: horizontal intensity profile")
plt.colorbar(label="Intensity")
plt.tight_layout()
plt.savefig(OUT / "kymograph_x.png", dpi=200)
plt.close()

print("[DONE] outputs:", OUT)
print("[DONE] metrics:", OUT / "metrics.csv")
print("[DONE] overlay:", OUT / "overlay_preview.mp4")
