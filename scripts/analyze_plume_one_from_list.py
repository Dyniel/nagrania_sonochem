from pathlib import Path
import os
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MP4 = ROOT / "mp4"
MASK_JSON = ROOT / "results" / "manual_masks" / "manual_masks.json"
OUT_ROOT = ROOT / "results" / "plume_batch"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

BACKGROUND_FRAMES = int(os.environ.get("BACKGROUND_FRAMES", "120"))
ANALYSIS_STEP = int(os.environ.get("ANALYSIS_STEP", "2"))
THRESHOLD_K = float(os.environ.get("THRESHOLD_K", "3.0"))
MIN_COMPONENT_AREA = int(os.environ.get("MIN_COMPONENT_AREA", "30"))
OUTPUT_VIDEO_FPS = int(os.environ.get("OUTPUT_VIDEO_FPS", "15"))
MAKE_OVERLAY_VIDEO = int(os.environ.get("MAKE_OVERLAY_VIDEO", "1"))

with open(MASK_JSON) as f:
    ROIS = json.load(f)

VIDEOS = sorted([p.name for p in MP4.glob("*.mp4")])

def robust_background(cap, n_frames):
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32))
    if not frames:
        raise RuntimeError("No frames for background.")
    stack = np.stack(frames, axis=0)
    bg = np.median(stack, axis=0).astype(np.float32)
    mad = np.median(np.abs(stack - bg[None, :, :]), axis=0).astype(np.float32)
    noise = 1.4826 * mad
    return bg, noise

def load_mask(path, shape):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Cannot read mask: {path}")
    if mask.shape != shape:
        raise RuntimeError(f"Mask shape {mask.shape} != frame shape {shape}: {path}")
    return mask > 0

def keep_components(binary, min_area):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    clean = np.zeros_like(binary, dtype=np.uint8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 1
    return clean.astype(bool)

def weighted_centroid(signal, mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.nan, np.nan
    weights = np.abs(signal[ys, xs].astype(np.float64))
    s = weights.sum()
    if s <= 1e-8:
        return float(xs.mean()), float(ys.mean())
    return float((xs * weights).sum() / s), float((ys * weights).sum() / s)

def weighted_spread(signal, mask, cx, cy):
    ys, xs = np.where(mask)
    if len(xs) == 0 or not np.isfinite(cx) or not np.isfinite(cy):
        return np.nan, np.nan, np.nan
    weights = np.abs(signal[ys, xs].astype(np.float64))
    s = weights.sum()
    if s <= 1e-8:
        return np.nan, np.nan, np.nan
    dx = xs - cx
    dy = ys - cy
    sx = np.sqrt((weights * dx * dx).sum() / s)
    sy = np.sqrt((weights * dy * dy).sum() / s)
    sr = np.sqrt((weights * (dx * dx + dy * dy)).sum() / s)
    return float(sx), float(sy), float(sr)

def entropy_signal(values, bins=64):
    values = np.abs(values.astype(np.float32))
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    vmax = values.max()
    if vmax <= 1e-8:
        return 0.0
    hist, _ = np.histogram(values, bins=bins, range=(0, vmax), density=False)
    p = hist.astype(np.float64)
    p = p / max(1.0, p.sum())
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def plot_col(df, out, col, ylabel, title, fname):
    plt.figure(figsize=(10, 4))
    plt.plot(df["time_s"], df[col])
    plt.xlabel("Time [s]")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out / fname, dpi=160)
    plt.close()

def analyze_video(video_name):
    if video_name not in ROIS:
        raise RuntimeError(f"No ROI for {video_name}")

    video_path = MP4 / video_name
    out = OUT_ROOT / video_name.replace(".mp4", "")
    out.mkdir(parents=True, exist_ok=True)

    done_flag = out / "_DONE"
    if done_flag.exists() and (out / "plume_metrics.csv").exists():
        print(f"[SKIP] already done: {video_name}", flush=True)
        return

    print(f"[START VIDEO] {video_name}", flush=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    roi = ROIS[video_name]
    inner_mask = load_mask(ROOT / roi["inner_mask_file"], (height, width))
    outer_mask = load_mask(ROOT / roi["mask_file"], (height, width))

    ys, xs = np.where(inner_mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    print(f"[INFO] fps={fps} frames={n_frames} size={width}x{height} step={ANALYSIS_STEP}", flush=True)

    bg, noise = robust_background(cap, min(BACKGROUND_FRAMES, n_frames))
    local_noise = float(np.median(noise[inner_mask]))
    threshold = max(5.0, THRESHOLD_K * local_noise)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, first = cap.read()
    if ok:
        ov = first.copy()
        ov[outer_mask] = (0, 0, 255)
        ov[inner_mask] = (0, 255, 0)
        ov = cv2.addWeighted(first, 0.65, ov, 0.35, 0)
        cv2.imwrite(str(out / "roi_overlay_first_frame.png"), ov)

    cv2.imwrite(str(out / "background_median.png"), np.clip(bg, 0, 255).astype(np.uint8))

    writer = None
    if MAKE_OVERLAY_VIDEO:
        writer = cv2.VideoWriter(
            str(out / "plume_overlay.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            OUTPUT_VIDEO_FPS,
            (width, height),
        )

    rows = []
    profiles_delta = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    write_stride = max(1, int(round(fps / OUTPUT_VIDEO_FPS)))

    for frame_idx in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % ANALYSIS_STEP != 0:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        delta = gray - bg
        abs_delta = np.abs(delta)

        plume = np.logical_and(inner_mask, abs_delta > threshold).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        plume = cv2.morphologyEx(plume, cv2.MORPH_OPEN, kernel, iterations=1)
        plume = cv2.morphologyEx(plume, cv2.MORPH_CLOSE, kernel, iterations=1)
        plume = keep_components(plume, MIN_COMPONENT_AREA)

        area = int(plume.sum())
        vals_inner = gray[inner_mask]
        delta_inner = delta[inner_mask]
        abs_delta_inner = abs_delta[inner_mask]

        if area > 0:
            plume_delta = delta[plume]
            plume_abs = abs_delta[plume]
            total_abs = float(plume_abs.sum())
            signed = float(plume_delta.sum())
            mean_abs = float(plume_abs.mean())
            peak_abs = float(plume_abs.max())
            cx, cy = weighted_centroid(abs_delta, plume)
            sx, sy, sr = weighted_spread(abs_delta, plume, cx, cy)
            ysp, xsp = np.where(plume)
            front_x, tail_x = float(xsp.max()), float(xsp.min())
            front_y, tail_y = float(ysp.max()), float(ysp.min())
            length_x = front_x - tail_x
            length_y = front_y - tail_y
            uniformity = float(1.0 - plume_abs.std() / (plume_abs.mean() + 1e-8))
            entropy = entropy_signal(plume_abs)
        else:
            total_abs = signed = mean_abs = peak_abs = 0.0
            cx = cy = sx = sy = sr = np.nan
            front_x = tail_x = front_y = tail_y = length_x = length_y = np.nan
            uniformity = entropy = np.nan

        crop_delta = delta[y0:y1+1, x0:x1+1].copy()
        crop_mask = inner_mask[y0:y1+1, x0:x1+1]
        crop_delta[~crop_mask] = np.nan
        profiles_delta.append(np.nanmean(crop_delta, axis=0))

        rows.append({
            "video": video_name,
            "frame": int(frame_idx),
            "time_s": float(frame_idx / fps),
            "inner_mean": float(vals_inner.mean()),
            "inner_std": float(vals_inner.std()),
            "inner_contrast_p90_p10": float(np.percentile(vals_inner, 90) - np.percentile(vals_inner, 10)),
            "delta_abs_sum_inner": float(abs_delta_inner.sum()),
            "delta_abs_mean_inner": float(abs_delta_inner.mean()),
            "delta_signed_sum_inner": float(delta_inner.sum()),
            "plume_area_px": area,
            "plume_area_fraction_inner": float(area / max(1, int(inner_mask.sum()))),
            "plume_total_abs_signal": total_abs,
            "plume_signed_signal": signed,
            "plume_mean_abs_signal": mean_abs,
            "plume_peak_abs_signal": peak_abs,
            "plume_centroid_x": cx,
            "plume_centroid_y": cy,
            "plume_spread_x": sx,
            "plume_spread_y": sy,
            "plume_spread_r": sr,
            "plume_front_x": front_x,
            "plume_tail_x": tail_x,
            "plume_length_x": length_x,
            "plume_front_y": front_y,
            "plume_tail_y": tail_y,
            "plume_length_y": length_y,
            "plume_uniformity": uniformity,
            "plume_entropy": entropy,
        })

        if writer is not None and frame_idx % write_stride == 0:
            heat = np.clip(abs_delta * 4, 0, 255).astype(np.uint8)
            heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
            ov = cv2.addWeighted(frame, 0.78, heat_color, 0.22, 0)

            plume_u8 = (plume.astype(np.uint8) * 255)
            contours, _ = cv2.findContours(plume_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, contours, -1, (0, 255, 255), 2)

            edge_outer = cv2.Canny((outer_mask.astype(np.uint8) * 255), 100, 200)
            edge_inner = cv2.Canny((inner_mask.astype(np.uint8) * 255), 100, 200)
            ov[edge_outer > 0] = (0, 0, 255)
            ov[edge_inner > 0] = (0, 255, 0)

            if area > 0 and np.isfinite(cx):
                cv2.circle(ov, (int(round(cx)), int(round(cy))), 5, (255, 0, 255), -1)

            cv2.putText(
                ov,
                f"{video_name} t={frame_idx/fps:.2f}s area={area} signal={total_abs:.0f}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(ov)

        if frame_idx % 600 == 0:
            print(f"[PROGRESS] {video_name} frame={frame_idx}/{n_frames}", flush=True)

    cap.release()
    if writer is not None:
        writer.release()

    df = pd.DataFrame(rows)
    df.to_csv(out / "plume_metrics.csv", index=False)

    profiles_delta = np.stack(profiles_delta, axis=0)
    np.save(out / "profiles_delta_x.npy", profiles_delta)

    with open(out / "config_used.json", "w") as f:
        json.dump({
            "video": video_name,
            "fps": fps,
            "n_frames": n_frames,
            "width": width,
            "height": height,
            "background_frames": min(BACKGROUND_FRAMES, n_frames),
            "analysis_step": ANALYSIS_STEP,
            "threshold_k": THRESHOLD_K,
            "threshold_abs_delta": threshold,
            "min_component_area": MIN_COMPONENT_AREA,
            "inner_mask_pixels": int(inner_mask.sum()),
            "make_overlay_video": MAKE_OVERLAY_VIDEO,
            "roi": roi,
        }, f, indent=2)

    plot_col(df, out, "inner_mean", "Intensity", "Mean intensity", "inner_mean.png")
    plot_col(df, out, "inner_std", "Std", "Intensity heterogeneity", "inner_std.png")
    plot_col(df, out, "delta_abs_sum_inner", "Sum |delta|", "Total optical perturbation", "delta_abs_sum_inner.png")
    plot_col(df, out, "plume_area_px", "Area [px]", "Detected plume area", "plume_area.png")
    plot_col(df, out, "plume_total_abs_signal", "Integrated |delta|", "Integrated plume signal", "plume_total_abs_signal.png")
    plot_col(df, out, "plume_spread_r", "Spread [px]", "Plume radial spread", "plume_spread_r.png")
    plot_col(df, out, "plume_uniformity", "1 - std/mean", "Plume uniformity", "plume_uniformity.png")

    vmax = np.nanpercentile(np.abs(profiles_delta), 99)
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    plt.figure(figsize=(10, 6))
    plt.imshow(profiles_delta, aspect="auto", cmap="seismic", vmin=-vmax, vmax=vmax)
    plt.xlabel("Position across inner mask crop [px]")
    plt.ylabel("Sample index")
    plt.title("Delta kymograph")
    plt.colorbar(label="Delta intensity")
    plt.tight_layout()
    plt.savefig(out / "kymograph_delta_x.png", dpi=160)
    plt.close()

    summary = {
        "video": video_name,
        "duration_s": float(n_frames / fps),
        "fps": fps,
        "n_frames": n_frames,
        "analysis_step": ANALYSIS_STEP,
        "threshold_abs_delta": threshold,
        "inner_mask_pixels": int(inner_mask.sum()),
        "max_plume_area_px": float(df["plume_area_px"].max()),
        "max_plume_total_abs_signal": float(df["plume_total_abs_signal"].max()),
        "mean_plume_total_abs_signal": float(df["plume_total_abs_signal"].mean()),
        "max_plume_spread_r": float(df["plume_spread_r"].max(skipna=True)),
        "mean_plume_spread_r": float(df["plume_spread_r"].mean(skipna=True)),
        "mean_inner_std": float(df["inner_std"].mean()),
        "max_delta_abs_sum_inner": float(df["delta_abs_sum_inner"].max()),
    }

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    done_flag.write_text("done\n")
    print(f"[DONE VIDEO] {video_name}", flush=True)

def main():
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID", None)

    if task_id is None:
        idx = int(os.environ.get("VIDEO_INDEX", "0"))
    else:
        idx = int(task_id)

    if idx < 0 or idx >= len(VIDEOS):
        raise SystemExit(f"Bad index {idx}; available 0..{len(VIDEOS)-1}")

    video_name = VIDEOS[idx]
    print(f"[TASK] idx={idx} video={video_name}", flush=True)
    analyze_video(video_name)

if __name__ == "__main__":
    main()
