from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter

ROOT = Path(__file__).resolve().parents[1]
CASE = "temp-06072025182009_0030_0113"
IN_DIR = ROOT / "results" / "plume_batch" / CASE
OUT = ROOT / "results" / "drop_event_analysis" / CASE
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(IN_DIR / "plume_metrics.csv")

t = df["time_s"].to_numpy(dtype=float)

# Najlepszy sygnał eventów. Możesz zmienić na plume_total_abs_signal,
# jeśli chcesz bardziej segmentacyjnie niż globalnie optycznie.
signal_name = "delta_abs_sum_inner"
S_raw = df[signal_name].to_numpy(dtype=float)

dt = float(np.median(np.diff(t)))
fs = 1.0 / dt

# Wygładzanie. Dla 60 FPS i kropli ~sekundowych okno 0.25–0.5 s jest OK.
smooth_s = 0.35
win = max(5, int(round(smooth_s * fs)))
if win % 2 == 0:
    win += 1

if win < len(S_raw):
    S = savgol_filter(S_raw, window_length=win, polyorder=2)
else:
    S = S_raw.copy()

# Baseline z pierwszych 2 s.
baseline_mask = t <= 2.0
if baseline_mask.sum() < 5:
    baseline_mask = np.arange(len(t)) < min(120, len(t))

base = S[baseline_mask]
base_med = float(np.median(base))
base_mad = float(np.median(np.abs(base - base_med)))
base_sigma = max(1.4826 * base_mad, float(np.std(base) + 1e-8))

# Peak detection.
# Minimalny dystans między kroplami: 0.5 s. Zmień na 1.0 jeśli łapie za dużo.
min_distance_s = 0.5
min_distance = max(1, int(round(min_distance_s * fs)))

prominence = max(5.0 * base_sigma, 0.05 * (np.nanmax(S) - base_med))
height = base_med + 4.0 * base_sigma

peaks, props = find_peaks(
    S,
    height=height,
    prominence=prominence,
    distance=min_distance
)

# Dla każdego peaku szukamy lokalnego onsetu jako ostatniego punktu przed peakiem,
# gdzie sygnał był blisko baseline + 2 sigma.
onset_level = base_med + 2.0 * base_sigma
end_level = base_med + 2.0 * base_sigma

events = []

for k, pidx in enumerate(peaks):
    # left onset
    left = pidx
    while left > 0 and S[left] > onset_level:
        left -= 1

    # right end
    right = pidx
    while right < len(S) - 1 and S[right] > end_level:
        right += 1

    # lokalne ograniczenie, żeby eventy się nie zjadały:
    # jeśli między peakami nie wróciło do baseline, event może być plateau.
    t_onset = float(t[left])
    t_peak = float(t[pidx])
    t_end = float(t[right])

    amp = float(S[pidx] - base_med)
    raw_peak = float(S_raw[pidx])
    peak_value = float(S[pidx])

    rise_time = float(t_peak - t_onset)
    decay_time = float(t_end - t_peak)
    duration = float(t_end - t_onset)

    segment_mask = (t >= t_onset) & (t <= t_end)
    auc = float(np.trapz(np.maximum(S[segment_mask] - base_med, 0), t[segment_mask])) if segment_mask.sum() >= 2 else 0.0

    row = {
        "event_id": int(k),
        "frame_onset": int(df.loc[left, "frame"]),
        "frame_peak": int(df.loc[pidx, "frame"]),
        "frame_end": int(df.loc[right, "frame"]),

        "t_onset_clip_s": t_onset,
        "t_peak_clip_s": t_peak,
        "t_end_clip_s": t_end,

        "t_onset_original_s": 30.0 + t_onset,
        "t_peak_original_s": 30.0 + t_peak,
        "t_end_original_s": 30.0 + t_end,

        "peak_value": peak_value,
        "raw_peak_value": raw_peak,
        "amplitude_vs_baseline": amp,
        "prominence": float(props["prominences"][k]) if "prominences" in props else np.nan,

        "rise_time_s": rise_time,
        "decay_time_s": decay_time,
        "duration_s": duration,
        "auc_signal": auc,

        "plume_area_at_peak": float(df.loc[pidx, "plume_area_px"]),
        "plume_total_abs_signal_at_peak": float(df.loc[pidx, "plume_total_abs_signal"]),
        "plume_spread_r_at_peak": float(df.loc[pidx, "plume_spread_r"]) if np.isfinite(df.loc[pidx, "plume_spread_r"]) else np.nan,
        "plume_uniformity_at_peak": float(df.loc[pidx, "plume_uniformity"]) if np.isfinite(df.loc[pidx, "plume_uniformity"]) else np.nan,
    }
    events.append(row)

ev = pd.DataFrame(events)

if len(ev) >= 2:
    ev["inter_drop_interval_s"] = ev["t_onset_clip_s"].diff()
    median_interval = float(ev["inter_drop_interval_s"].dropna().median())
    mean_interval = float(ev["inter_drop_interval_s"].dropna().mean())
    std_interval = float(ev["inter_drop_interval_s"].dropna().std())
    cv_interval = float(std_interval / mean_interval) if mean_interval > 0 else np.nan
    freq_hz = float(1.0 / median_interval) if median_interval > 0 else np.nan
else:
    median_interval = np.nan
    mean_interval = np.nan
    std_interval = np.nan
    cv_interval = np.nan
    freq_hz = np.nan

summary = {
    "case": CASE,
    "signal_name": signal_name,
    "n_events": int(len(ev)),
    "baseline_median": base_med,
    "baseline_sigma": base_sigma,
    "height_threshold": float(height),
    "prominence_threshold": float(prominence),
    "median_inter_drop_interval_s": median_interval,
    "mean_inter_drop_interval_s": mean_interval,
    "std_inter_drop_interval_s": std_interval,
    "cv_inter_drop_interval": cv_interval,
    "median_drop_frequency_hz": freq_hz,
}

ev.to_csv(OUT / "drop_events.csv", index=False)
with open(OUT / "drop_event_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
if len(ev):
    print(ev[[
        "event_id",
        "t_onset_clip_s",
        "t_peak_clip_s",
        "t_onset_original_s",
        "t_peak_original_s",
        "amplitude_vs_baseline",
        "rise_time_s",
        "duration_s",
        "inter_drop_interval_s" if "inter_drop_interval_s" in ev.columns else "event_id",
        "plume_spread_r_at_peak"
    ]].to_string(index=False))

# Plot signal + peaks
plt.figure(figsize=(12, 5))
plt.plot(t, S_raw, alpha=0.35, label="raw")
plt.plot(t, S, linewidth=2, label="smoothed")
plt.axhline(base_med, linestyle="--", linewidth=1, label="baseline median")
plt.axhline(height, linestyle="--", linewidth=1, label="peak height threshold")

if len(peaks):
    plt.scatter(t[peaks], S[peaks], zorder=5, label="detected peaks")
    for _, row in ev.iterrows():
        plt.axvline(row["t_onset_clip_s"], linestyle=":", linewidth=1)
        plt.text(row["t_peak_clip_s"], row["peak_value"], str(int(row["event_id"])), fontsize=8)

plt.xlabel("Time in clip [s]")
plt.ylabel(signal_name)
plt.title("Drop/event detection from optical signal")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "drop_event_detection.png", dpi=220)
plt.close()

# Inter-drop intervals
if len(ev) >= 2:
    plt.figure(figsize=(10, 4))
    plt.plot(ev["event_id"], ev["inter_drop_interval_s"], marker="o")
    plt.axhline(median_interval, linestyle="--", linewidth=1, label=f"median={median_interval:.3f}s")
    plt.xlabel("Event ID")
    plt.ylabel("Inter-drop interval [s]")
    plt.title("Drop-to-drop timing")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "inter_drop_intervals.png", dpi=220)
    plt.close()

# Amplitude vs event
if len(ev):
    plt.figure(figsize=(10, 4))
    plt.plot(ev["event_id"], ev["amplitude_vs_baseline"], marker="o")
    plt.xlabel("Event ID")
    plt.ylabel("Amplitude vs baseline")
    plt.title("Drop/event amplitude sequence")
    plt.tight_layout()
    plt.savefig(OUT / "drop_amplitudes.png", dpi=220)
    plt.close()

print("[DONE] saved:", OUT)
