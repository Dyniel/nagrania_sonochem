from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

VIDEO_NAME = "temp-06072025182009_0030_0113.mp4"
CASE = VIDEO_NAME.replace(".mp4", "")
VIDEO_PATH = ROOT / "mp4" / VIDEO_NAME
MASK_JSON = ROOT / "results" / "manual_masks" / "manual_masks.json"

OUT = ROOT / "results" / "test_clip_final" / CASE
OUT.mkdir(parents=True, exist_ok=True)

ORIGINAL_OFFSET_S = 30.0

BACKGROUND_FRAMES = 120
OUTPUT_VIDEO_FPS = 15
THRESHOLD_K = 3.0
MIN_COMPONENT_AREA = 30
HEAT_SCALE = 4.0

with open(MASK_JSON) as f:
    MASKS = json.load(f)

if VIDEO_NAME not in MASKS:
    raise RuntimeError(f"Missing ROI in {MASK_JSON}: {VIDEO_NAME}")

ROI = MASKS[VIDEO_NAME]

def load_mask(rel_path, shape):
    path = ROOT / rel_path
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Cannot read mask: {path}")
    if mask.shape != shape:
        raise RuntimeError(f"Mask shape mismatch: {mask.shape} vs {shape}")
    return mask > 0

def robust_background(cap, n_frames):
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        frames.append(gray)

    if not frames:
        raise RuntimeError("No frames for background.")

    stack = np.stack(frames, axis=0)
    bg = np.median(stack, axis=0).astype(np.float32)
    mad = np.median(np.abs(stack - bg[None, :, :]), axis=0).astype(np.float32)
    noise = 1.4826 * mad
    return bg, noise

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

def smooth_box(y, window):
    y = np.asarray(y, dtype=float)
    window = int(max(1, window))
    if window <= 1:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="same")

def first_crossing(t, y, level, min_t=0.0):
    idx = np.where((t >= min_t) & (y >= level))[0]
    if len(idx) == 0:
        return None
    return int(idx[0])

def profile_metrics(profile):
    y = np.asarray(profile, dtype=float).copy()
    y[~np.isfinite(y)] = 0
    y[y < 0] = 0

    x = np.arange(len(y), dtype=float)
    total = float(y.sum())

    if total <= 1e-8:
        return {
            "profile_total_signal": 0.0,
            "profile_centroid_x": np.nan,
            "profile_sigma_x_px": np.nan,
            "profile_sigma2_x_px2": np.nan,
            "profile_fwhm_px": np.nan,
            "profile_effective_width_px": np.nan,
            "profile_entropy_bits": np.nan,
            "profile_occupied_width_px": 0,
        }

    p = y / total
    cx = float((x * p).sum())
    sigma2 = float(((x - cx) ** 2 * p).sum())
    sigma = float(np.sqrt(sigma2))

    peak = float(y.max())
    half = 0.5 * peak
    above_half = y >= half

    if above_half.any():
        xx = x[above_half]
        fwhm = float(xx.max() - xx.min() + 1)
    else:
        fwhm = np.nan

    effective_width = float((y.sum() ** 2) / (np.sum(y ** 2) + 1e-8))

    p_nonzero = p[p > 0]
    entropy = float(-(p_nonzero * np.log2(p_nonzero)).sum())

    occupied_width = int((y > 0.1 * peak).sum()) if peak > 0 else 0

    return {
        "profile_total_signal": total,
        "profile_centroid_x": cx,
        "profile_sigma_x_px": sigma,
        "profile_sigma2_x_px2": sigma2,
        "profile_fwhm_px": fwhm,
        "profile_effective_width_px": effective_width,
        "profile_entropy_bits": entropy,
        "profile_occupied_width_px": occupied_width,
    }

print("[INFO] video:", VIDEO_PATH)

cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

fps = float(cap.get(cv2.CAP_PROP_FPS))
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
duration_s = n_frames / fps

print("[INFO] fps:", fps)
print("[INFO] frames:", n_frames)
print("[INFO] duration:", duration_s)
print("[INFO] size:", width, height)

inner_mask = load_mask(ROI["inner_mask_file"], (height, width))
outer_mask = load_mask(ROI["mask_file"], (height, width))

inner_pixels = int(inner_mask.sum())
outer_pixels = int(outer_mask.sum())

ys, xs = np.where(inner_mask)
crop_x0, crop_x1 = int(xs.min()), int(xs.max())
crop_y0, crop_y1 = int(ys.min()), int(ys.max())

print("[INFO] inner pixels:", inner_pixels)
print("[INFO] crop:", crop_x0, crop_y0, crop_x1, crop_y1)

print("[INFO] building background...")
bg, noise = robust_background(cap, min(BACKGROUND_FRAMES, n_frames))

local_noise = float(np.median(noise[inner_mask]))
threshold = max(5.0, THRESHOLD_K * local_noise)

cv2.imwrite(str(OUT / "background_median.png"), np.clip(bg, 0, 255).astype(np.uint8))

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
ok, first = cap.read()
if not ok:
    raise RuntimeError("Cannot read first frame.")

roi_overlay = first.copy()
roi_overlay[outer_mask] = (0, 0, 255)
roi_overlay[inner_mask] = (0, 255, 0)
roi_overlay = cv2.addWeighted(first, 0.65, roi_overlay, 0.35, 0)
cv2.imwrite(str(OUT / "roi_overlay_first_frame.png"), roi_overlay)

writer = cv2.VideoWriter(
    str(OUT / "overlay_analysis.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    OUTPUT_VIDEO_FPS,
    (width, height),
)

rows = []
profiles_delta = []
profiles_abs_delta = []

write_stride = max(1, int(round(fps / OUTPUT_VIDEO_FPS)))

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

print("[INFO] analyzing frames...")

for frame_idx in range(n_frames):
    ok, frame = cap.read()
    if not ok:
        break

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

        pcx, pcy = weighted_centroid(abs_delta, plume)
        psx, psy, psr = weighted_spread(abs_delta, plume, pcx, pcy)

        ysp, xsp = np.where(plume)
        front_x, tail_x = float(xsp.max()), float(xsp.min())
        front_y, tail_y = float(ysp.max()), float(ysp.min())

        length_x = front_x - tail_x
        length_y = front_y - tail_y

        uniformity = float(1.0 - plume_abs.std() / (plume_abs.mean() + 1e-8))
        ent = entropy_signal(plume_abs)

    else:
        total_abs = signed = mean_abs = peak_abs = 0.0
        pcx = pcy = psx = psy = psr = np.nan
        front_x = tail_x = front_y = tail_y = length_x = length_y = np.nan
        uniformity = ent = np.nan

    crop_delta = delta[crop_y0:crop_y1 + 1, crop_x0:crop_x1 + 1].copy()
    crop_abs_delta = abs_delta[crop_y0:crop_y1 + 1, crop_x0:crop_x1 + 1].copy()
    crop_mask = inner_mask[crop_y0:crop_y1 + 1, crop_x0:crop_x1 + 1]

    crop_delta[~crop_mask] = np.nan
    crop_abs_delta[~crop_mask] = np.nan

    profile_delta = np.nanmean(crop_delta, axis=0)
    profile_abs_delta = np.nanmean(crop_abs_delta, axis=0)

    profiles_delta.append(profile_delta)
    profiles_abs_delta.append(profile_abs_delta)

    rows.append({
        "video": VIDEO_NAME,
        "frame": int(frame_idx),
        "time_clip_s": float(frame_idx / fps),
        "time_original_s": float(ORIGINAL_OFFSET_S + frame_idx / fps),

        "inner_mean": float(vals_inner.mean()),
        "inner_std": float(vals_inner.std()),
        "inner_p10": float(np.percentile(vals_inner, 10)),
        "inner_p50": float(np.percentile(vals_inner, 50)),
        "inner_p90": float(np.percentile(vals_inner, 90)),
        "inner_contrast_p90_p10": float(np.percentile(vals_inner, 90) - np.percentile(vals_inner, 10)),

        "delta_abs_sum_inner": float(abs_delta_inner.sum()),
        "delta_abs_mean_inner": float(abs_delta_inner.mean()),
        "delta_signed_sum_inner": float(delta_inner.sum()),
        "delta_signed_mean_inner": float(delta_inner.mean()),

        "plume_area_px": area,
        "plume_area_fraction_inner": float(area / max(1, inner_pixels)),
        "plume_total_abs_signal": total_abs,
        "plume_signed_signal": signed,
        "plume_mean_abs_signal": mean_abs,
        "plume_peak_abs_signal": peak_abs,
        "plume_centroid_x": pcx,
        "plume_centroid_y": pcy,
        "plume_spread_x": psx,
        "plume_spread_y": psy,
        "plume_spread_r": psr,
        "plume_front_x": front_x,
        "plume_tail_x": tail_x,
        "plume_length_x": length_x,
        "plume_front_y": front_y,
        "plume_tail_y": tail_y,
        "plume_length_y": length_y,
        "plume_uniformity": uniformity,
        "plume_entropy": ent,
    })

    if frame_idx % write_stride == 0:
        heat = np.clip(abs_delta * HEAT_SCALE, 0, 255).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
        ov = cv2.addWeighted(frame, 0.78, heat_color, 0.22, 0)

        plume_u8 = (plume.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(plume_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, contours, -1, (0, 255, 255), 2)

        edge_outer = cv2.Canny((outer_mask.astype(np.uint8) * 255), 100, 200)
        edge_inner = cv2.Canny((inner_mask.astype(np.uint8) * 255), 100, 200)

        ov[edge_outer > 0] = (0, 0, 255)
        ov[edge_inner > 0] = (0, 255, 0)

        if area > 0 and np.isfinite(pcx):
            cv2.circle(ov, (int(round(pcx)), int(round(pcy))), 5, (255, 0, 255), -1)

        cv2.putText(
            ov,
            f"t={frame_idx/fps:.2f}s orig={ORIGINAL_OFFSET_S + frame_idx/fps:.2f}s area={area}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(ov)

    if frame_idx % 600 == 0:
        print(f"[PROGRESS] {frame_idx}/{n_frames}")

cap.release()
writer.release()

df = pd.DataFrame(rows)
profiles_delta = np.stack(profiles_delta, axis=0)
profiles_abs_delta = np.stack(profiles_abs_delta, axis=0)

# Baseline dla sygnałów
t = df["time_clip_s"].to_numpy(dtype=float)
S = df["delta_abs_sum_inner"].to_numpy(dtype=float)

baseline_mask = t <= 2.0
if baseline_mask.sum() < 5:
    baseline_mask = np.arange(len(t)) < min(BACKGROUND_FRAMES, len(t))

base_med = float(np.median(S[baseline_mask]))
base_mad = float(np.median(np.abs(S[baseline_mask] - base_med)))
base_sigma = max(1.4826 * base_mad, float(np.std(S[baseline_mask]) + 1e-8))

# Smooth box 0.5s
dt = float(np.median(np.diff(t)))
fs_eff = 1.0 / dt
smooth_win = max(1, int(round(0.5 * fs_eff)))
S_smooth = smooth_box(S, smooth_win)

late_mask = t >= np.percentile(t, 80)
plateau_med = float(np.median(S_smooth[late_mask]))

amp = plateau_med - base_med
if amp <= 0:
    plateau_med = float(np.percentile(S_smooth, 90))
    amp = plateau_med - base_med

level_10 = base_med + 0.10 * amp
level_50 = base_med + 0.50 * amp
level_90 = base_med + 0.90 * amp

i10 = first_crossing(t, S_smooth, level_10, min_t=0.0)
i50 = first_crossing(t, S_smooth, level_50, min_t=0.0)
i90 = first_crossing(t, S_smooth, level_90, min_t=0.0)

if i10 is None:
    i10 = int(np.argmax(np.gradient(S_smooth)))
if i50 is None:
    i50 = i10
if i90 is None:
    i90 = int(np.argmax(S_smooth))

t10 = float(t[i10])
t50 = float(t[i50])
t90 = float(t[i90])

rise_10_90 = t90 - t10
rise_10_50 = t50 - t10
rise_50_90 = t90 - t50

# Dispersion profiles: abs(delta) - baseline_profile
baseline_profile = np.nanmedian(profiles_abs_delta[baseline_mask], axis=0)
signal_profiles = profiles_abs_delta - baseline_profile[None, :]
signal_profiles[signal_profiles < 0] = 0

disp_rows = []
for i in range(len(df)):
    pm = profile_metrics(signal_profiles[i])
    pm.update({
        "frame": int(df.loc[i, "frame"]),
        "time_clip_s": float(df.loc[i, "time_clip_s"]),
        "time_original_s": float(df.loc[i, "time_original_s"]),
        "time_from_t50_s": float(df.loc[i, "time_clip_s"] - t50),
    })
    disp_rows.append(pm)

disp = pd.DataFrame(disp_rows)

# Fit sigma2 after t50, especially rapid phase 0-3s and 0-5s.
def fit_sigma2(start, end):
    m = (disp["time_from_t50_s"] >= start) & (disp["time_from_t50_s"] <= end)
    m &= np.isfinite(disp["profile_sigma2_x_px2"])
    if m.sum() < 5:
        return None
    tt = disp.loc[m, "time_from_t50_s"].to_numpy()
    yy = disp.loc[m, "profile_sigma2_x_px2"].to_numpy()
    slope, intercept = np.polyfit(tt, yy, 1)
    return {
        "window_s": [start, end],
        "slope_px2_s": float(slope),
        "apparent_D_px2_s": float(slope / 2.0),
        "n_points": int(m.sum()),
    }

fit_0_1 = fit_sigma2(0, 1)
fit_0_2 = fit_sigma2(0, 2)
fit_0_3 = fit_sigma2(0, 3)
fit_0_5 = fit_sigma2(0, 5)

summary = {
    "case": CASE,
    "video_name": VIDEO_NAME,
    "original_offset_s": ORIGINAL_OFFSET_S,

    "fps": fps,
    "n_frames": n_frames,
    "duration_clip_s": duration_s,
    "duration_original_start_s": ORIGINAL_OFFSET_S,
    "duration_original_end_s": ORIGINAL_OFFSET_S + duration_s,

    "roi": ROI,
    "inner_mask_pixels": inner_pixels,
    "outer_mask_pixels": outer_pixels,

    "background_frames": min(BACKGROUND_FRAMES, n_frames),
    "threshold_k": THRESHOLD_K,
    "delta_threshold": threshold,

    "baseline_signal_median": base_med,
    "baseline_signal_sigma": base_sigma,
    "plateau_signal_median": plateau_med,
    "amplitude_plateau_vs_baseline": amp,

    "t10_clip_s": t10,
    "t50_clip_s": t50,
    "t90_clip_s": t90,
    "t10_original_s": ORIGINAL_OFFSET_S + t10,
    "t50_original_s": ORIGINAL_OFFSET_S + t50,
    "t90_original_s": ORIGINAL_OFFSET_S + t90,

    "rise_time_10_90_s": rise_10_90,
    "rise_time_10_50_s": rise_10_50,
    "rise_time_50_90_s": rise_50_90,

    "max_profile_sigma_x_px": float(disp["profile_sigma_x_px"].max(skipna=True)),
    "max_profile_sigma2_x_px2": float(disp["profile_sigma2_x_px2"].max(skipna=True)),
    "max_effective_width_px": float(disp["profile_effective_width_px"].max(skipna=True)),
    "max_fwhm_px": float(disp["profile_fwhm_px"].max(skipna=True)),
    "max_entropy_bits": float(disp["profile_entropy_bits"].max(skipna=True)),
    "max_profile_total_signal": float(disp["profile_total_signal"].max(skipna=True)),

    "sigma2_fit_0_1s_from_t50": fit_0_1,
    "sigma2_fit_0_2s_from_t50": fit_0_2,
    "sigma2_fit_0_3s_from_t50": fit_0_3,
    "sigma2_fit_0_5s_from_t50": fit_0_5,
}

df.to_csv(OUT / "metrics_timeseries.csv", index=False)
disp.to_csv(OUT / "dispersion_timeseries.csv", index=False)
np.save(OUT / "profiles_delta_x.npy", profiles_delta)
np.save(OUT / "profiles_abs_delta_x.npy", profiles_abs_delta)
np.save(OUT / "profiles_signal_x.npy", signal_profiles)

with open(OUT / "analysis_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Plots
def save_line(x, y, xlabel, ylabel, title, fname, vlines=None):
    plt.figure(figsize=(10, 4))
    plt.plot(x, y)
    if vlines:
        for val, label in vlines:
            plt.axvline(val, linestyle="--", linewidth=1)
            if label:
                plt.text(val, np.nanmax(y), label, rotation=90, va="top", fontsize=8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=220)
    plt.close()

save_line(
    df["time_clip_s"], df["inner_mean"],
    "Time in clip [s]", "Mean intensity",
    "Mean intensity in fixed inner ROI",
    "inner_mean.png",
    vlines=[(t50, "t50"), (t90, "t90")]
)

save_line(
    df["time_clip_s"], df["delta_abs_sum_inner"],
    "Time in clip [s]", "Sum |delta|",
    "Optical tracer perturbation in fixed ROI",
    "delta_abs_sum_inner.png",
    vlines=[(t10, "t10"), (t50, "t50"), (t90, "t90")]
)

plt.figure(figsize=(10, 4))
plt.plot(t, S, alpha=0.35, label="raw")
plt.plot(t, S_smooth, linewidth=2, label="smoothed")
plt.axhline(base_med, linestyle="--", linewidth=1, label="baseline")
plt.axhline(plateau_med, linestyle="--", linewidth=1, label="plateau")
plt.axhline(level_10, linestyle=":", linewidth=1, label="10%")
plt.axhline(level_50, linestyle=":", linewidth=1, label="50%")
plt.axhline(level_90, linestyle=":", linewidth=1, label="90%")
plt.axvline(t10, linestyle="--", linewidth=1)
plt.axvline(t50, linestyle="--", linewidth=1)
plt.axvline(t90, linestyle="--", linewidth=1)
plt.xlabel("Time in clip [s]")
plt.ylabel("Sum |delta|")
plt.title("Event-based dye arrival: baseline to plateau")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "onset_signal.png", dpi=220)
plt.close()

save_line(
    disp["time_clip_s"], disp["profile_sigma_x_px"],
    "Time in clip [s]", "sigma_x [px]",
    "Spatial spread of optical tracer profile",
    "dispersion_sigma_x.png",
    vlines=[(t50, "t50"), (t90, "t90")]
)

save_line(
    disp["time_clip_s"], disp["profile_sigma2_x_px2"],
    "Time in clip [s]", "sigma_x² [px²]",
    "Second moment of optical tracer profile",
    "dispersion_sigma2.png",
    vlines=[(t50, "t50"), (t90, "t90")]
)

save_line(
    disp["time_clip_s"], disp["profile_effective_width_px"],
    "Time in clip [s]", "Effective width [px]",
    "Effective width of optical tracer profile",
    "effective_width.png",
    vlines=[(t50, "t50"), (t90, "t90")]
)

save_line(
    disp["time_clip_s"], disp["profile_entropy_bits"],
    "Time in clip [s]", "Entropy [bits]",
    "Spatial entropy of optical tracer profile",
    "entropy.png",
    vlines=[(t50, "t50"), (t90, "t90")]
)

save_line(
    disp["time_clip_s"], disp["profile_fwhm_px"],
    "Time in clip [s]", "FWHM [px]",
    "FWHM of optical tracer profile",
    "fwhm.png",
    vlines=[(t50, "t50"), (t90, "t90")]
)

vmax = np.nanpercentile(np.abs(profiles_delta), 99)
if not np.isfinite(vmax) or vmax <= 0:
    vmax = 1.0

plt.figure(figsize=(10, 6))
plt.imshow(profiles_delta, aspect="auto", cmap="seismic", vmin=-vmax, vmax=vmax)
plt.axhline(i50, linestyle="--", linewidth=1)
plt.axhline(i90, linestyle="--", linewidth=1)
plt.xlabel("Position across inner ROI [px]")
plt.ylabel("Frame index")
plt.title("Delta kymograph: frame - baseline")
plt.colorbar(label="Delta intensity")
plt.tight_layout()
plt.savefig(OUT / "kymograph_delta.png", dpi=220)
plt.close()

vmax_signal = np.nanpercentile(signal_profiles, 99)
if not np.isfinite(vmax_signal) or vmax_signal <= 0:
    vmax_signal = 1.0

plt.figure(figsize=(10, 6))
plt.imshow(signal_profiles, aspect="auto", cmap="inferno", vmin=0, vmax=vmax_signal)
plt.axhline(i50, linestyle="--", linewidth=1)
plt.axhline(i90, linestyle="--", linewidth=1)
plt.xlabel("Position across inner ROI [px]")
plt.ylabel("Frame index")
plt.title("Positive optical tracer signal kymograph")
plt.colorbar(label="|delta|-baseline profile")
plt.tight_layout()
plt.savefig(OUT / "kymograph_signal.png", dpi=220)
plt.close()

plt.figure(figsize=(10, 4))
plt.plot(disp["time_from_t50_s"], disp["profile_sigma2_x_px2"], label="sigma_x²")
for fit in [fit_0_1, fit_0_2, fit_0_3, fit_0_5]:
    if fit is not None:
        start, end = fit["window_s"]
        m = (disp["time_from_t50_s"] >= start) & (disp["time_from_t50_s"] <= end)
        tt = disp.loc[m, "time_from_t50_s"].to_numpy()
        yy = disp.loc[m, "profile_sigma2_x_px2"].to_numpy()
        if len(tt) >= 5:
            slope = fit["slope_px2_s"]
            intercept = np.polyfit(tt, yy, 1)[1]
            plt.plot(tt, slope * tt + intercept, label=f"{start}-{end}s Dapp={fit['apparent_D_px2_s']:.2f}")
plt.axvline(0, linestyle="--", linewidth=1)
plt.xlabel("Time from t50 [s]")
plt.ylabel("sigma_x² [px²]")
plt.title("Apparent optical dispersion from second-moment growth")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "dispersion_sigma2_fit.png", dpi=220)
plt.close()

# Report values
report = []
report.append(f"CASE: {CASE}")
report.append("")
report.append("Fixed-ROI optical tracer analysis")
report.append(f"Clip duration: {duration_s:.3f} s")
report.append(f"Original time window: {ORIGINAL_OFFSET_S:.3f}–{ORIGINAL_OFFSET_S + duration_s:.3f} s")
report.append(f"Inner mask pixels: {inner_pixels}")
report.append("")
report.append("Event-based dye arrival:")
report.append(f"baseline median signal: {base_med:.3f}")
report.append(f"plateau median signal: {plateau_med:.3f}")
report.append(f"amplitude plateau vs baseline: {amp:.3f}")
report.append(f"t10 clip/original: {t10:.3f} s / {ORIGINAL_OFFSET_S + t10:.3f} s")
report.append(f"t50 clip/original: {t50:.3f} s / {ORIGINAL_OFFSET_S + t50:.3f} s")
report.append(f"t90 clip/original: {t90:.3f} s / {ORIGINAL_OFFSET_S + t90:.3f} s")
report.append(f"rise 10–90%: {rise_10_90:.3f} s")
report.append(f"rise 10–50%: {rise_10_50:.3f} s")
report.append(f"rise 50–90%: {rise_50_90:.3f} s")
report.append("")
report.append("Spatial spreading / apparent dispersion:")
report.append(f"max sigma_x: {summary['max_profile_sigma_x_px']:.3f} px")
report.append(f"max sigma_x^2: {summary['max_profile_sigma2_x_px2']:.3f} px^2")
report.append(f"max effective width: {summary['max_effective_width_px']:.3f} px")
report.append(f"max FWHM: {summary['max_fwhm_px']:.3f} px")
report.append(f"max entropy: {summary['max_entropy_bits']:.3f} bits")
for label, fit in [
    ("0–1 s after t50", fit_0_1),
    ("0–2 s after t50", fit_0_2),
    ("0–3 s after t50", fit_0_3),
    ("0–5 s after t50", fit_0_5),
]:
    if fit is not None:
        report.append(f"D_app {label}: {fit['apparent_D_px2_s']:.3f} px^2/s")
report.append("")
report.append("Interpretation:")
report.append(
    "The tracer signal is modeled as a baseline-to-plateau optical transition "
    "inside a fixed tube-core ROI. The method separates slow pre-transition drift "
    "from the rapid filling phase using t10/t50/t90 metrics and quantifies spatial "
    "spreading using profile second moments, effective width, FWHM, and entropy."
)

(OUT / "report_values.txt").write_text("\n".join(report))

print("[DONE] saved:", OUT)
print("[SUMMARY]")
print("\n".join(report))
