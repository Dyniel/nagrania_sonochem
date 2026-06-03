from pathlib import Path
import json
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import cv2

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "preview"
RESULTS = ROOT / "results"
MASK_DIR = RESULTS / "manual_masks"
MASK_DIR.mkdir(parents=True, exist_ok=True)

JSON_PATH = MASK_DIR / "manual_masks.json"

st.set_page_config(layout="wide")
st.title("Fixed tube/outlet mask editor")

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

selected = st.selectbox("Preview frame", names)
img_path = PREVIEW / selected
video_name = selected.replace("_middle.png", ".mp4")
stem = video_name.replace(".mp4", "")

img = Image.open(img_path).convert("RGB")
w, h = img.size

st.write(f"Video: `{video_name}`")
st.write(f"Image size: `{w} x {h}`")
st.write(f"Saved masks: `{len(masks_db)} / {len(images)}`")

scale = st.slider("Display scale", min_value=0.25, max_value=1.0, value=0.5, step=0.05)
canvas_w = int(w * scale)
canvas_h = int(h * scale)

display_img = img.resize((canvas_w, canvas_h))

st.warning(
    "Draw polygon around the fixed external tube/outlet geometry. "
    "Do not follow the droplet. The saved mask will be fixed for the whole video."
)

canvas_result = st_canvas(
    fill_color="rgba(255, 0, 0, 0.25)",
    stroke_width=2,
    stroke_color="#ff0000",
    background_image=display_img,
    update_streamlit=True,
    height=canvas_h,
    width=canvas_w,
    drawing_mode="polygon",
    key=f"canvas_{selected}",
)

col1, col2, col3 = st.columns(3)

def extract_polygon_points(canvas_json):
    if canvas_json is None:
        return None

    objects = canvas_json.get("objects", [])
    if not objects:
        return None

    obj = objects[-1]

    pts = []

    if "path" in obj:
        for item in obj["path"]:
            if len(item) >= 3 and item[0] in ["M", "L"]:
                pts.append([float(item[1]) / scale, float(item[2]) / scale])

    elif "points" in obj:
        left = float(obj.get("left", 0))
        top = float(obj.get("top", 0))
        for p in obj["points"]:
            pts.append([(left + float(p["x"])) / scale, (top + float(p["y"])) / scale])

    if len(pts) < 3:
        return None

    return pts

with col1:
    save = st.button("Save mask", type="primary")

with col2:
    if video_name in masks_db:
        st.success("Mask already saved for this video.")
    else:
        st.info("No mask saved yet for this video.")

with col3:
    st.write("Output:")
    st.code(str(MASK_DIR.relative_to(ROOT)))

if save:
    pts = extract_polygon_points(canvas_result.json_data)

    if pts is None:
        st.error("No valid polygon detected. Draw a closed polygon first.")
        st.stop()

    gray = np.array(Image.open(img_path).convert("L"))
    hh, ww = gray.shape

    contour = np.array(pts, dtype=np.int32)
    mask = np.zeros((hh, ww), dtype=np.uint8)
    cv2.fillPoly(mask, [contour], 255)

    mask_path = MASK_DIR / f"{stem}_mask.png"
    overlay_path = MASK_DIR / f"{stem}_overlay.png"

    Image.fromarray(mask).save(mask_path)

    rgb = np.array(Image.open(img_path).convert("RGB"))
    overlay = rgb.copy()
    overlay[mask > 0] = [255, 0, 0]
    blended = (0.65 * rgb + 0.35 * overlay).astype(np.uint8)
    Image.fromarray(blended).save(overlay_path)

    masks_db[video_name] = {
        "mode": "manual_fixed_polygon_mask",
        "preview_file": selected,
        "video_file": video_name,
        "mask_file": str(mask_path.relative_to(ROOT)),
        "overlay_file": str(overlay_path.relative_to(ROOT)),
        "points": [[float(x), float(y)] for x, y in pts],
        "image_width": int(ww),
        "image_height": int(hh),
    }

    with open(JSON_PATH, "w") as f:
        json.dump(masks_db, f, indent=2)

    st.success(f"Saved mask for {video_name}")
    st.image(blended, caption="Saved overlay", use_container_width=True)

st.subheader("Missing masks")
expected = [p.name.replace("_middle.png", ".mp4") for p in images]
missing = [v for v in expected if v not in masks_db]
st.write(f"Missing: {len(missing)}")
st.code("\n".join(missing[:50]) if missing else "All masks saved.")
