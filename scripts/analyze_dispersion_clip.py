from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

ROOT = Path(__file__).resolve().parents[1]
CASE = "temp-06072025182009_0030_0113"
IN_DIR = ROOT / "results" / "plume_batch" / CASE
OUT = ROOT / "results" / "dispersion_analysis" / CASE
OUT.mkdir(parents=True, exist_ok=True)

METRICS = IN_DIR / "plume_metrics.csv"
CONFIG = IN_DIR / "config_used.json"
PROFILES = IN_DIR / "profiles_delta_x.npy"

df = pd.read_csv(METRICS)

with open(CONFIG) as f:
    cfg = json.load(f)

profiles_delta = np.load(PROFILES)

# Jeżeli profiles są co klatkę, długość powinna zgadzać się z df.
n = min(len(df), len(profiles_delta))
df = df.iloc[:n].copy().reset_index(drop=True)
profiles_delta = profiles_delta[:n]

t = df["time_s"].to_numpy()

# Sygnał wejścia barwnika: używamy delta_abs_sum_inner.
S = df["delta_abs_sum_inner"].to_numpy(dtype=float)

# Baseline: pierwsze 2 sekundy klipu.
baseline_mask = t <= 2.0
if baseline_mask.sum() < 5:
    baseline_mask = np.arange(len(t)) < min(120, len(t))

base_med = float(np.median(S[baseline_mask]))
base_mad = float(np.median(np.abs(S[baseline_mask] - base_med)))
base_sigma = max(1.4826 * base_mad, float(np.std(S[baseline_mask]) + 1e-8))

threshold = base_med + 6.0 * base_sigma

# Wygładzanie do onsetu.
win = max(1, int(round(0.5 / np.median(np.diff(t)))))
kernel = np.ones(win) / win
S_smooth = np.convolve(S, kernel, mode="same")

above = np.logical_and(S_smooth > threshold, t > 2.0)
persist = max(1, int(round(1.0 / np.median(np.diff(t)))))

onset_idx = None
for i in range(len(above) - persist + 1):
    if np.all(above[i:i+persist]):
        onset_idx = i
        break

if onset_idx is None:
    onset_idx = int(np.argmax(S_smooth))
    print("[WARN] no persistent onset found; using max signal index")

onset_time = float(t[onset_idx])
print("[INFO] onset_time_clip_s:", onset_time)
print("[INFO] onset_time_original_s:", 30.0 + onset_time)

# Pracujemy na dodatnim "ciemnym" albo jasnym sygnale jako abs(delta).
# profiles_delta może być ujemne po wejściu barwnika; bierzemy abs i odejmujemy baseline profile.
abs_profiles = np.abs(profiles_delta.astype(float))

baseline_profile = np.nanmedian(abs_profiles[baseline_mask[:len(abs_profiles)]], axis=0)
signal_profiles = abs_profiles - baseline_profile[None, :]
signal_profiles[signal_profiles < 0] = 0

x = np.arange(signal_profiles.shape[1], dtype=float)

rows = []

for i in range(len(df)):
    y = signal_profiles[i].copy()
    y[~np.isfinite(y)] = 0

    total = float(y.sum())

    if total <= 1e-8:
        cx = np.nan
        sigma_x = np.nan
        sigma2_x = np.nan
        fwhm_px = np.nan
        effective_width_px = np.nan
        entropy = np.nan
        occupied_width_px = 0
    else:
        p = y / total
        cx = float((x * p).sum())
        sigma2_x = float(((x - cx) ** 2 * p).sum())
        sigma_x = float(np.sqrt(sigma2_x))

        peak = float(y.max())
        half = 0.5 * peak
        above_half = y >= half
        if above_half.any():
            xx = x[above_half]
            fwhm_px = float(xx.max() - xx.min() + 1)
        else:
            fwhm_px = np.nan

        # Effective width: inverse participation ratio.
        # Im większe, tym bardziej rozlany sygnał.
        effective_width_px = float((y.sum() ** 2) / (np.sum(y ** 2) + 1e-8))

        p_nonzero = p[p > 0]
        entropy = float(-(p_nonzero * np.log2(p_nonzero)).sum())

        occupied_width_px = int((y > 0.1 * peak).sum()) if peak > 0 else 0

    rows.append({
        "frame": int(df.loc[i, "frame"]),
        "time_s": float(t[i]),
        "time_from_onset_s": float(t[i] - onset_time),
        "profile_total_signal": total,
        "profile_centroid_x": cx,
        "profile_sigma_x_px": sigma_x,
        "profile_sigma2_x_px2": sigma2_x,
        "profile_fwhm_px": fwhm_px,
        "profile_effective_width_px": effective_width_px,
        "profile_entropy_bits": entropy,
        "profile_occupied_width_px": occupied_width_px,
        "plume_area_px": float(df.loc[i, "plume_area_px"]),
        "plume_total_abs_signal": float(df.loc[i, "plume_total_abs_signal"]),
        "plume_spread_r": float(df.loc[i, "plume_spread_r"]) if np.isfinite(df.loc[i, "plume_spread_r"]) else np.nan,
        "delta_abs_sum_inner": float(df.loc[i, "delta_abs_sum_inner"]),
    })

dd = pd.DataFrame(rows)

# Apparent dispersion rate: slope sigma^2 vs time after onset.
# Bierzemy pierwsze 10 sekund po onset, bo później jest plateau.
fit_mask = (dd["time_from_onset_s"] >= 0) & (dd["time_from_onset_s"] <= 10)
fit_mask &= np.isfinite(dd["profile_sigma2_x_px2"])

if fit_mask.sum() >= 5:
    tt = dd.loc[fit_mask, "time_from_onset_s"].to_numpy()
    yy = dd.loc[fit_mask, "profile_sigma2_x_px2"].to_numpy()
    slope, intercept = np.polyfit(tt, yy, 1)

    # Dla klasycznej 1D dyfuzji sigma^2 = 2Dt.
    # Tu to tylko apparent optical dispersion coefficient in px^2/s.
    apparent_D_px2_s = float(slope / 2.0)
else:
    slope = np.nan
    intercept = np.nan
    apparent_D_px2_s = np.nan

summary = {
    "case": CASE,
    "onset_time_clip_s": onset_time,
    "onset_time_original_s": 30.0 + onset_time,
    "baseline_signal_median": base_med,
    "baseline_signal_sigma": base_sigma,
    "onset_threshold": threshold,
    "sigma2_slope_px2_s_first_10s": float(slope) if np.isfinite(slope) else None,
    "apparent_D_px2_s_first_10s": apparent_D_px2_s if np.isfinite(apparent_D_px2_s) else None,
    "max_sigma_x_px": float(dd["profile_sigma_x_px"].max(skipna=True)),
    "max_effective_width_px": float(dd["profile_effective_width_px"].max(skipna=True)),
    "max_entropy_bits": float(dd["profile_entropy_bits"].max(skipna=True)),
    "max_fwhm_px": float(dd["profile_fwhm_px"].max(skipna=True)),
    "max_profile_total_signal": float(dd["profile_total_signal"].max(skipna=True)),
}

dd.to_csv(OUT / "dispersion_metrics.csv", index=False)

with open(OUT / "dispersion_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))

# Plots

def plot_line(col, ylabel, title, fname, onset=True):
    plt.figure(figsize=(10, 4))
    plt.plot(dd["time_s"], dd[col])
    if onset:
        plt.axvline(onset_time, linestyle="--", linewidth=1)
    plt.xlabel("Time in clip [s]")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=220)
    plt.close()

plot_line(
    "profile_sigma_x_px",
    "sigma_x [px]",
    "Tracer profile spatial spread over time",
    "dispersion_sigma_x.png",
)

plot_line(
    "profile_sigma2_x_px2",
    "sigma_x² [px²]",
    "Second moment of tracer profile",
    "dispersion_sigma2_x.png",
)

plot_line(
    "profile_effective_width_px",
    "Effective width [px]",
    "Effective optical spreading width",
    "dispersion_effective_width.png",
)

plot_line(
    "profile_fwhm_px",
    "FWHM [px]",
    "Full width at half maximum of tracer profile",
    "dispersion_fwhm.png",
)

plot_line(
    "profile_entropy_bits",
    "Entropy [bits]",
    "Spatial entropy of tracer profile",
    "dispersion_entropy.png",
)

plot_line(
    "profile_total_signal",
    "Total profile signal",
    "Integrated tracer signal in profile",
    "dispersion_profile_total_signal.png",
)

# sigma² fit plot
plt.figure(figsize=(10, 4))
plt.plot(dd["time_from_onset_s"], dd["profile_sigma2_x_px2"], label="sigma_x²")
if fit_mask.sum() >= 5:
    tt = dd.loc[fit_mask, "time_from_onset_s"].to_numpy()
    yyfit = slope * tt + intercept
    plt.plot(tt, yyfit, label=f"fit 0-10s: slope={slope:.2f} px²/s")
plt.axvline(0, linestyle="--", linewidth=1)
plt.xlabel("Time from onset [s]")
plt.ylabel("sigma_x² [px²]")
plt.title("Apparent dispersion from second moment growth")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "dispersion_sigma2_fit.png", dpi=220)
plt.close()

# Kymograph of positive tracer signal
vmax = np.nanpercentile(signal_profiles, 99)
if not np.isfinite(vmax) or vmax <= 0:
    vmax = 1.0

plt.figure(figsize=(10, 6))
plt.imshow(signal_profiles, aspect="auto", cmap="inferno", vmin=0, vmax=vmax)
plt.axhline(onset_idx, linestyle="--", linewidth=1)
plt.xlabel("Position across profile [px]")
plt.ylabel("Frame/sample index")
plt.title("Tracer spreading kymograph: positive |delta|-baseline signal")
plt.colorbar(label="Optical tracer signal")
plt.tight_layout()
plt.savefig(OUT / "dispersion_kymograph_signal.png", dpi=220)
plt.close()

print("[DONE] saved:", OUT)
