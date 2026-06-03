from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks

ROOT = Path(__file__).resolve().parents[1]
CASE = "temp-06072025182009_0030_0113"
IN_DIR = ROOT / "results" / "plume_batch" / CASE
OUT = ROOT / "results" / "step_onset_analysis" / CASE
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(IN_DIR / "plume_metrics.csv")

t = df["time_s"].to_numpy(float)

# Główny sygnał skoku barwnika.
S_raw = df["delta_abs_sum_inner"].to_numpy(float)

dt = float(np.median(np.diff(t)))
fs = 1.0 / dt

# Smooth 0.5 s
win = max(5, int(round(0.5 * fs)))
if win % 2 == 0:
    win += 1
if win < len(S_raw):
    S = savgol_filter(S_raw, win, 2)
else:
    S = S_raw.copy()

# Baseline z początku.
baseline_mask = t <= 2.0
base_med = float(np.median(S[baseline_mask]))
base_mad = float(np.median(np.abs(S[baseline_mask] - base_med)))
base_sigma = max(1.4826 * base_mad, float(np.std(S[baseline_mask]) + 1e-8))

# Plateau z końca filmu.
late_mask = t >= np.percentile(t, 80)
plateau_med = float(np.median(S[late_mask]))

amp = plateau_med - base_med

if amp <= 0:
    # awaryjnie, gdy sygnał jest odwrotny
    plateau_med = float(np.percentile(S, 90))
    amp = plateau_med - base_med

level_10 = base_med + 0.10 * amp
level_50 = base_med + 0.50 * amp
level_90 = base_med + 0.90 * amp

def first_crossing(level, min_t=2.0):
    idx = np.where((t >= min_t) & (S >= level))[0]
    return int(idx[0]) if len(idx) else None

i10 = first_crossing(level_10)
i50 = first_crossing(level_50)
i90 = first_crossing(level_90)

if i10 is None:
    i10 = int(np.argmax(np.gradient(S)))
if i50 is None:
    i50 = i10
if i90 is None:
    i90 = int(np.argmax(S))

t10 = float(t[i10])
t50 = float(t[i50])
t90 = float(t[i90])

rise_10_90 = t90 - t10
rise_10_50 = t50 - t10
rise_50_90 = t90 - t50

# Slope między 10 a 90%.
fit_mask = (t >= t10) & (t <= t90)
if fit_mask.sum() >= 5:
    slope, intercept = np.polyfit(t[fit_mask], S[fit_mask], 1)
else:
    slope = np.nan
    intercept = np.nan

# Pochodna do wykrywania impulsów/kropla-kropla.
dS = np.gradient(S, t)

# Wykrywamy lokalne maksima pochodnej, bo krople mogą być skokami, nie pikami wartości.
d_base = dS[baseline_mask]
d_med = float(np.median(d_base))
d_mad = float(np.median(np.abs(d_base - d_med)))
d_sigma = max(1.4826 * d_mad, float(np.std(d_base) + 1e-8))

deriv_threshold = d_med + 5.0 * d_sigma
min_distance = max(1, int(round(0.4 * fs)))

deriv_peaks, deriv_props = find_peaks(
    dS,
    height=deriv_threshold,
    distance=min_distance,
    prominence=max(3.0 * d_sigma, 1e-8),
)

# Ograniczamy do czasu po baseline.
deriv_peaks = np.array([p for p in deriv_peaks if t[p] >= 2.0], dtype=int)

events = []
for k, p in enumerate(deriv_peaks):
    events.append({
        "event_id": int(k),
        "frame": int(df.loc[p, "frame"]),
        "t_clip_s": float(t[p]),
        "t_original_s": float(30.0 + t[p]),
        "dS_dt": float(dS[p]),
        "signal_value": float(S[p]),
        "delta_abs_sum_inner": float(df.loc[p, "delta_abs_sum_inner"]),
        "plume_area_px": float(df.loc[p, "plume_area_px"]),
        "plume_total_abs_signal": float(df.loc[p, "plume_total_abs_signal"]),
        "plume_spread_r": float(df.loc[p, "plume_spread_r"]) if np.isfinite(df.loc[p, "plume_spread_r"]) else np.nan,
    })

ev = pd.DataFrame(events)

if len(ev) >= 2:
    ev["inter_event_interval_s"] = ev["t_clip_s"].diff()
    median_interval = float(ev["inter_event_interval_s"].dropna().median())
    freq_hz = float(1.0 / median_interval) if median_interval > 0 else np.nan
else:
    median_interval = np.nan
    freq_hz = np.nan

summary = {
    "case": CASE,
    "signal": "delta_abs_sum_inner",
    "baseline_median": base_med,
    "baseline_sigma": base_sigma,
    "plateau_median": plateau_med,
    "amplitude_plateau_vs_baseline": amp,
    "t10_clip_s": t10,
    "t50_clip_s": t50,
    "t90_clip_s": t90,
    "t10_original_s": 30.0 + t10,
    "t50_original_s": 30.0 + t50,
    "t90_original_s": 30.0 + t90,
    "rise_time_10_90_s": rise_10_90,
    "rise_time_10_50_s": rise_10_50,
    "rise_time_50_90_s": rise_50_90,
    "linear_slope_10_90_signal_per_s": float(slope) if np.isfinite(slope) else None,
    "n_derivative_events": int(len(ev)),
    "median_derivative_event_interval_s": median_interval,
    "median_derivative_event_frequency_hz": freq_hz,
}

with open(OUT / "step_onset_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

ev.to_csv(OUT / "derivative_events.csv", index=False)

print(json.dumps(summary, indent=2))
if len(ev):
    print(ev.to_string(index=False))

# Plot step signal
plt.figure(figsize=(12, 5))
plt.plot(t, S_raw, alpha=0.3, label="raw")
plt.plot(t, S, linewidth=2, label="smoothed")
plt.axhline(base_med, linestyle="--", linewidth=1, label="baseline")
plt.axhline(plateau_med, linestyle="--", linewidth=1, label="plateau")
plt.axhline(level_10, linestyle=":", linewidth=1, label="10%")
plt.axhline(level_50, linestyle=":", linewidth=1, label="50%")
plt.axhline(level_90, linestyle=":", linewidth=1, label="90%")
plt.axvline(t10, linestyle="--", linewidth=1)
plt.axvline(t50, linestyle="--", linewidth=1)
plt.axvline(t90, linestyle="--", linewidth=1)
plt.xlabel("Time in clip [s]")
plt.ylabel("delta_abs_sum_inner")
plt.title("Step-like dye onset: baseline to plateau")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "step_onset_signal.png", dpi=220)
plt.close()

# Plot derivative
plt.figure(figsize=(12, 5))
plt.plot(t, dS, linewidth=1.5, label="dS/dt")
plt.axhline(deriv_threshold, linestyle="--", linewidth=1, label="derivative threshold")
if len(deriv_peaks):
    plt.scatter(t[deriv_peaks], dS[deriv_peaks], label="derivative events")
plt.xlabel("Time in clip [s]")
plt.ylabel("dS/dt")
plt.title("Derivative-based event detection")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "step_derivative_events.png", dpi=220)
plt.close()

print("[DONE] saved:", OUT)
