"""Streamlit app: pick an object in a video, track it with SAM2, get an overlay video + logs.

Run from the repo root:  streamlit run app.py
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from src import sam2_tracker as trk

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs" / "streamlit"
DISPLAY_WIDTH = 960

st.set_page_config(page_title="SAM2 video tracker", layout="wide")
st.title("SAM2 video tracker")
st.caption("Upload a video, draw a rectangle on a frame, then track that object with SAM2.")


@st.cache_data(show_spinner=False, max_entries=32)
def get_frame(path: str, idx: int, width: int) -> np.ndarray:
    return trk.read_frame(path, idx, width)


def save_upload(uploaded) -> Path:
    """cv2 needs a real file path, so keep the upload in a temp dir (once per file)."""
    key = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("upload_key") != key:
        path = Path(tempfile.mkdtemp(prefix="sam2_app_")) / Path(uploaded.name).name
        path.write_bytes(uploaded.getbuffer())
        st.session_state.update(upload_key=key, upload_path=str(path))
    return Path(st.session_state["upload_path"])


# --- sidebar ------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    sam_model = st.text_input(
        "SAM2 weights (name or path)", "sam2.1_b.pt",
        help="A name such as sam2.1_t.pt is downloaded on first use. sam2.1_t.pt is the fastest.",
    )  # fmt: skip
    imgsz_sam = st.select_slider("SAM2 image size", [512, 768, 1024], value=1024)
    process_width = st.select_slider("Max frame width (px)", [640, 960, 1280, 1920], value=1280)
    frame_stride = st.number_input("Process every Nth frame", 1, 30, 2)
    max_frames = st.number_input("Max frames to track (0 = to the end)", 0, 1_000_000, 120)
    with st.expander("Re-seed when the object is lost"):
        lost_area_ratio = st.number_input("Lost if mask area ratio below", 0.0, 1.0, 0.002, format="%.4f")
        lost_streak = st.number_input("Lost frames before re-seed", 1, 50, 2)
        redetect_every = st.number_input("Retry re-seed every N frames while lost", 1, 200, 8)
        template_thresh = st.slider("Template match threshold", 0.0, 1.0, 0.35)
    st.caption(f"Device: {trk.pick_device()}")

# --- 1. video -----------------------------------------------------------------
st.header("1. Video")
source = st.radio("Source", ["Upload", "Path on this machine"], horizontal=True)
video_path: Path | None = None
if source == "Upload":
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv", "webm"])
    if uploaded is not None:
        video_path = save_upload(uploaded)
else:
    typed = st.text_input("Video path", placeholder="download/19855719-demo_960x5s.mp4")
    if typed.strip():
        candidate = Path(typed.strip()).expanduser()
        candidate = candidate if candidate.is_absolute() else ROOT / candidate
        if candidate.is_file():
            video_path = candidate
        else:
            st.error(f"File not found: {candidate}")
if video_path is None:
    st.info("Add a video to start.")
    st.stop()

try:
    info = trk.video_info(video_path)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
n_frames = max(info["n_frames"], 1)
st.caption(
    f"{video_path.name} · {info['width']}x{info['height']} · {info['fps']:.2f} fps · "
    f"{n_frames} frames · {n_frames / info['fps']:.1f} s"
)
with st.expander("Play the video", expanded=True):
    st.video(str(video_path))

# --- 2. select ----------------------------------------------------------------
st.header("2. Select the object")
frame_idx = st.slider("Frame to select on (tracking starts here)", 0, n_frames - 1, 0)
st.caption(f"Time: {frame_idx / info['fps']:.2f} s")

frame = get_frame(str(video_path), frame_idx, int(process_width))  # BGR
disp_w = min(DISPLAY_WIDTH, frame.shape[1])
st.write("**Drag with the left mouse button on the frame** to draw a rectangle around the object.")
event = streamlit_image_coordinates(
    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    width=disp_w,
    click_and_drag=True,
    cursor="crosshair",
    image_format="JPEG",
    jpeg_quality=90,
    key=f"select_{abs(hash((str(video_path), frame_idx, process_width)))}",
)

box = None
if event and "x1" in event:  # the component reports the rectangle when the mouse is released
    sx, sy = frame.shape[1] / event["width"], frame.shape[0] / event["height"]
    box = trk.clip_box([event["x1"] * sx, event["y1"] * sy, event["x2"] * sx, event["y2"] * sy], frame.shape)
    if box is None:
        st.warning("That rectangle is too small. Hold the mouse button and drag over the object.")
if box is not None:
    left, right = st.columns([3, 1])
    left.image(cv2.cvtColor(trk.draw_box(frame, box, thickness=3), cv2.COLOR_BGR2RGB),
               caption=f"Selected box {box} on frame {frame_idx}")  # fmt: skip
    crop = frame[box[1] : box[3], box[0] : box[2]]
    right.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption=f"Crop {crop.shape[1]}x{crop.shape[0]}")

# --- 3. track -----------------------------------------------------------------
st.header("3. Track with SAM2")
run = st.button("Run SAM2 tracking", type="primary", disabled=box is None)
if box is None:
    st.caption("Draw a rectangle on the frame first.")

if run:
    cfg = trk.TrackConfig(
        sam_model=sam_model.strip(),
        imgsz_sam=int(imgsz_sam),
        process_width=int(process_width),
        frame_stride=int(frame_stride),
        max_frames=int(max_frames),
        lost_area_ratio=float(lost_area_ratio),
        lost_streak=int(lost_streak),
        redetect_every=int(redetect_every),
        template_match_thresh=float(template_thresh),
    )
    out_dir = RUNS_DIR / f"{video_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    bar = st.progress(0.0, text="Loading SAM2 (the first run may download weights)...")
    live = st.empty()
    events_box = st.empty()
    events: list[str] = []

    def on_progress(done: int, total: int, rec: dict, shown: np.ndarray) -> None:
        bar.progress(
            min(done / total, 1.0) if total else 0.0,
            text=f"Frame {rec['frame_idx']} · {done}/{total or '?'} · {rec['status']} · {rec['infer_ms']:.0f} ms",
        )
        live.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), output_format="JPEG", caption="Latest tracked frame")
        if rec["status"] != "track":
            score = f" (match {rec['match_score']})" if rec["match_score"] is not None else ""
            events.append(f"frame {rec['frame_idx']}: {rec['status']}{score}")
            events_box.code("\n".join(events[-15:]), language=None)

    try:
        result = trk.track_video(video_path, frame_idx, box, cfg, out_dir, progress=on_progress)
    except Exception as exc:  # show model/video errors in the page instead of a bare traceback
        bar.empty()
        st.exception(exc)
        st.stop()
    bar.progress(1.0, text="Done")
    st.session_state["result"] = {**result, "video_name": video_path.name}

# --- results ------------------------------------------------------------------
result = st.session_state.get("result")
if result:
    st.header("Result")
    st.caption(f"Video: {result['video_name']} · saved in {result['video_path'].parent}")
    m = result["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames tracked", m["processed_frames"])
    c2.metric("Mask found", f"{m['track_continuity']:.0%}", help="Share of frames with a usable SAM2 mask")
    c3.metric("Mean step time", f"{m['mean_infer_ms']:.0f} ms", help=f"{m['mean_infer_fps']:.2f} FPS on {m['device']}")
    c4.metric("Re-seeds ok", f"{m['reseed_successes']}/{m['reseed_attempts']}")

    if result["browser_playable"]:
        st.video(str(result["video_path"]))
    else:
        st.warning("ffmpeg is not available, so the output video may not play in the browser. Download it instead.")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download video", result["video_path"].read_bytes(), "tracked.mp4", "video/mp4")
    d2.download_button("Download log (CSV)", result["csv_path"].read_bytes(), "detections.csv", "text/csv")
    d3.download_button("Download log (JSON)", result["json_path"].read_bytes(), "detections.json", "application/json")

    df = pd.DataFrame(result["records"])
    tab_all, tab_events, tab_area = st.tabs(["Detection log", "Events (seed / lost / re-seed)", "Mask area"])
    tab_all.dataframe(df, use_container_width=True)
    tab_events.dataframe(df[df["status"] != "track"], use_container_width=True)
    tab_area.line_chart(df.set_index("frame_idx")["mask_area_ratio"])
