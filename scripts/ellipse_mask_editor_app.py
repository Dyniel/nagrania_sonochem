from pathlib import Path
import json
import numpy as np
from PIL import Image
import streamlit as st
import cv2

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "preview"
RESULTS = ROOT / "results"
MASK_DIR = RESULTS / "manual_masks"
MASK_DIR.mkdir(parents=True, exist_ok=True)

JSON_PATH = MASK_DIR / "manual_masks.json"

st.set_page_config(layout="wide")
st.title("Fixed tube/outlet ellipse mask editor")

images = sorted(PREVIEW.glob("temp-*_middle.png"))
if not images:
    st.error("No preview/temp-*_middle.png files found.")
    st.stop()

if JSON_PATH.exists():
    with open(JSON_PATH) as f:
        masks_db = json.load(f)
else:
    masks_db = {}

names = [p.name for p in images]
video_names = [p.name.replace("_middle.png", ".mp4") for p in images]

if "selected_idx" not in st.session_state:
    st.session_state.selected_idx = 0

if "last_roi" not in st.session_state:
    st.session_state.last_roi = None

def save_db():
    with open(JSON_PATH, "w") as f:
        json.dump(masks_db, f, indent=2)

def current_video_name():
    return names[st.session_state.selected_idx].replace("_middle.png", ".mp4")

def load_defaults(video_name, w, h):
    if video_name in masks_db and "ellipse_roi" in masks_db[video_name]:
        er = masks_db[video_name]["ellipse_roi"]
        inner = masks_db[video_name].get("inner_signal_mask", {})
        return {
            "cx": int(er["cx"]),
            "cy": int(er["cy"]),
            "rx": int(er["rx"]),
            "ry": int(er["ry"]),
            "angle": int(er.get("angle", 0)),
            "inner_ratio": float(inner.get("inner_ratio", 0.52)),
        }

    if st.session_state.last_roi is not None:
        return dict(st.session_state.last_roi)

    return {
        "cx": w // 2,
        "cy": h // 2,
        "rx": 120,
        "ry": 110,
        "angle": 0,
        "inner_ratio": 0.52,
    }

def set_params_from_defaults(defaults):
    for k, v in defaults.items():
        st.session_state[k] = v

def go_next_unsaved():
    for i, vn in enumerate(video_names):
        if vn not in masks_db:
            st.session_state.selected_idx = i
            return
    st.session_state.selected_idx = min(st.session_state.selected_idx + 1, len(names) - 1)

col_top1, col_top2, col_top3, col_top4 = st.columns([3, 1, 1, 1])

with col_top1:
    selected_name = st.selectbox(
        "Preview frame",
        names,
        index=st.session_state.selected_idx,
        key="select_frame"
    )
    st.session_state.selected_idx = names.index(selected_name)

with col_top2:
    if st.button("Next"):
        st.session_state.selected_idx = min(st.session_state.selected_idx + 1, len(names) - 1)
        st.rerun()

with col_top3:
    if st.button("Next unsaved"):
        go_next_unsaved()
        st.rerun()

with col_top4:
    if st.button("Previous"):
        st.session_state.selected_idx = max(st.session_state.selected_idx - 1, 0)
        st.rerun()

selected = names[st.session_state.selected_idx]
img_path = PREVIEW / selected
video_name = selected.replace("_middle.png", ".mp4")
stem = video_name.replace(".mp4", "")

img = Image.open(img_path).convert("RGB")
rgb = np.array(img)
h, w = rgb.shape[:2]

defaults = load_defaults(video_name, w, h)

st.write(f"Video: `{video_name}`")
st.write(f"Index: `{st.session_state.selected_idx + 1} / {len(names)}`")
st.write(f"Saved masks: `{len(masks_db)} / {len(images)}`")

if video_name in masks_db:
    st.success("Mask already saved for this video.")
else:
    st.warning("No mask saved for this video yet.")

col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("Ellipse parameters")

    copy_previous = st.button("Copy previous saved ROI")
    if copy_previous:
        prev_found = False
        for j in range(st.session_state.selected_idx - 1, -1, -1):
            prev_video = video_names[j]
            if prev_video in masks_db:
                er = masks_db[prev_video]["ellipse_roi"]
                inner = masks_db[prev_video].get("inner_signal_mask", {})
                st.session_state.cx = int(er["cx"])
                st.session_state.cy = int(er["cy"])
                st.session_state.rx = int(er["rx"])
                st.session_state.ry = int(er["ry"])
                st.session_state.angle = int(er.get("angle", 0))
                st.session_state.inner_ratio = float(inner.get("inner_ratio", 0.52))
                prev_found = True
                break
        if not prev_found:
            st.warning("No previous saved ROI found.")

    cx = st.slider("cx", 0, w - 1, int(st.session_state.get("cx", defaults["cx"])), 1, key="cx")
    cy = st.slider("cy", 0, h - 1, int(st.session_state.get("cy", defaults["cy"])), 1, key="cy")
    rx = st.slider("rx", 10, 400, int(st.session_state.get("rx", defaults["rx"])), 1, key="rx")
    ry = st.slider("ry", 10, 400, int(st.session_state.get("ry", defaults["ry"])), 1, key="ry")
    angle = st.slider("angle", -90, 90, int(st.session_state.get("angle", defaults["angle"])), 1, key="angle")
    inner_ratio = st.slider(
        "inner analysis ratio",
        0.50,
        1.00,
        float(st.session_state.get("inner_ratio", defaults["inner_ratio"])),
        0.01,
        key="inner_ratio"
    )
    zoom = st.slider("zoom crop", 100, 900, 320, 10)

    save = st.button("Save mask", type="primary")
    save_next = st.button("Save and next unsaved", type="primary")

mask = np.zeros((h, w), dtype=np.uint8)
cv2.ellipse(mask, (int(cx), int(cy)), (int(rx), int(ry)), float(angle), 0, 360, 255, -1)

inner_mask = np.zeros((h, w), dtype=np.uint8)
cv2.ellipse(
    inner_mask,
    (int(cx), int(cy)),
    (int(rx * inner_ratio), int(ry * inner_ratio)),
    float(angle),
    0,
    360,
    255,
    -1,
)

overlay = rgb.copy()
overlay[mask > 0] = [255, 0, 0]
blended = (0.65 * rgb + 0.35 * overlay).astype(np.uint8)

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
inner_contours, _ = cv2.findContours(inner_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(blended, contours, -1, (255, 0, 0), 3)
cv2.drawContours(blended, inner_contours, -1, (0, 255, 0), 2)

x0 = max(0, int(cx - zoom))
x1 = min(w, int(cx + zoom))
y0 = max(0, int(cy - zoom))
y1 = min(h, int(cy + zoom))
crop = blended[y0:y1, x0:x1]

with col_right:
    st.subheader("Preview")
    st.image(crop, caption="Red = outer fixed tube mask, green = inner analysis mask", use_column_width=True)

    st.code(json.dumps({
        "video": video_name,
        "cx": int(cx),
        "cy": int(cy),
        "rx": int(rx),
        "ry": int(ry),
        "angle": int(angle),
        "inner_ratio": float(inner_ratio),
    }, indent=2))

def save_current():
    mask_path = MASK_DIR / f"{stem}_mask.png"
    inner_mask_path = MASK_DIR / f"{stem}_inner_mask.png"
    overlay_path = MASK_DIR / f"{stem}_overlay.png"

    Image.fromarray(mask).save(mask_path)
    Image.fromarray(inner_mask).save(inner_mask_path)
    Image.fromarray(blended).save(overlay_path)

    roi_entry = {
        "mode": "manual_fixed_ellipse_mask",
        "preview_file": selected,
        "video_file": video_name,
        "mask_file": str(mask_path.relative_to(ROOT)),
        "inner_mask_file": str(inner_mask_path.relative_to(ROOT)),
        "overlay_file": str(overlay_path.relative_to(ROOT)),
        "ellipse_roi": {
            "type": "ellipse",
            "cx": int(cx),
            "cy": int(cy),
            "rx": int(rx),
            "ry": int(ry),
            "angle": int(angle),
        },
        "inner_signal_mask": {
            "type": "ellipse",
            "cx": int(cx),
            "cy": int(cy),
            "rx": int(rx * inner_ratio),
            "ry": int(ry * inner_ratio),
            "angle": int(angle),
            "inner_ratio": float(inner_ratio),
        },
        "image_width": int(w),
        "image_height": int(h),
    }

    masks_db[video_name] = roi_entry
    st.session_state.last_roi = {
        "cx": int(cx),
        "cy": int(cy),
        "rx": int(rx),
        "ry": int(ry),
        "angle": int(angle),
        "inner_ratio": float(inner_ratio),
    }
    save_db()

if save:
    save_current()
    st.success(f"Saved mask for {video_name}")

if save_next:
    save_current()
    go_next_unsaved()
    st.rerun()

st.subheader("Missing masks")
expected = video_names
missing = [v for v in expected if v not in masks_db]

st.write(f"Missing: {len(missing)}")
st.code("\n".join(missing[:50]) if missing else "All masks saved.")
