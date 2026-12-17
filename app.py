"""Streamlit app: pick an object in a video, track it with SAM2, get an overlay video + logs.

Run from the repo root:  streamlit run app.py
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from src import hardware, motion
from src import sam2_tracker as trk

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs" / "streamlit"
DISPLAY_WIDTH = 960

st.set_page_config(page_title="SAM2 video tracker", layout="wide")
st.title("SAM2 video tracker")
st.caption("Upload a video, draw a rectangle on a frame, then track that object with SAM2.")

# --- hardware check: which SAM2 model fits this machine -------------------------
hw = hardware.detect()
device_options = [hw.device] + (["cpu"] if hw.device != "cpu" else [])
device = st.sidebar.radio(
    "Run SAM2 on", device_options, format_func=str.upper,
    help="The tracker really runs on this device. The default is the GPU when one is usable.",
)  # fmt: skip
rows = hardware.assess(hw, device)
recommended = hardware.recommend(rows)
mem = f"{hw.vram_free_gb:.1f} GB free VRAM" if device == "cuda" else f"{hw.ram_free_gb:.1f} GB free RAM"
if recommended:
    color, headline = "#1b8a3a", f"SAM2 works on {device.upper()}: use {recommended}"
    sub = f"Largest model that fits · {mem}"
else:
    color, headline = "#e65100", f"{device.upper()} memory is tight for SAM2"
    sub = (
        f"Only {mem}. The smallest model (sam2.1_t.pt) may still run at image size 512, "
        "or switch to CPU in the sidebar. Test it in notebooks/04_cpu_gpu_test.ipynb."
    )
st.markdown(
    f"<div style='background:{color};color:white;padding:28px 32px;border-radius:16px;'>"
    f"<div style='font-size:3rem;font-weight:800;line-height:1.1'>{headline}</div>"
    f"<div style='font-size:1.5rem;margin-top:8px'>{sub}</div></div>",
    unsafe_allow_html=True,
)
if hw.cuda_issue:
    st.warning(
        f"**Running on CPU, the GPU is not used.** {hw.cuda_issue}\n\n"
        "Fix: update the NVIDIA driver on Windows, or install a torch build that matches "
        "your driver, e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` "
        "(then restart the app)."
    )
g1, g2, g3 = st.columns(3)
g1.metric("SAM2 runs on", device.upper(), hw.gpu_name if device != "cpu" and hw.gpu_name else hw.cpu_name, delta_color="off")
g2.metric("Free RAM", f"{hw.ram_free_gb:.1f} GB", f"of {hw.ram_total_gb:.1f} GB total", delta_color="off")
if hw.device == "cuda":
    g3.metric("Free VRAM", f"{hw.vram_free_gb:.1f} GB", f"of {hw.vram_total_gb:.1f} GB · {hw.gpu_name}", delta_color="off")
else:
    g3.metric("CPU cores", hw.cpu_cores, hw.cpu_name, delta_color="off")
st.dataframe(
    pd.DataFrame(rows).drop(columns="works"),
    use_container_width=True,
    hide_index=True,
)
st.caption("Fit is a rule of thumb from model size, not a benchmark. Real speed shows after a tracking run.")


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
        "SAM2 weights (name or path)", recommended or "sam2.1_t.pt",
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
    meters_per_px = st.number_input(
        "Meters per pixel (0 = unknown)", 0.0, 100.0, 0.0, step=0.01, format="%.4f",
        help="Needed for real speed in m/s and km/h. Without it, speed is in pixels per second.",
    )  # fmt: skip
    st.caption(f"Device: {device}")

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
select_key = f"select_{abs(hash((str(video_path), frame_idx, process_width)))}"
box = st.session_state.get(f"{select_key}_box")  # last rectangle drawn on this frame
# The component cannot draw while you drag; it reports the rectangle on mouse release.
# So we keep the box and redraw this same image with the box on it.
shown_frame = trk.draw_box(frame, box, thickness=3) if box is not None else frame
event = streamlit_image_coordinates(
    cv2.cvtColor(shown_frame, cv2.COLOR_BGR2RGB),
    width=disp_w,
    click_and_drag=True,
    cursor="crosshair",
    image_format="JPEG",
    jpeg_quality=90,
    key=select_key,
)

if event and "x1" in event and event["unix_time"] != st.session_state.get(f"{select_key}_ts"):
    sx, sy = frame.shape[1] / event["width"], frame.shape[0] / event["height"]
    new_box = trk.clip_box([event["x1"] * sx, event["y1"] * sy, event["x2"] * sx, event["y2"] * sy], frame.shape)
    st.session_state[f"{select_key}_ts"] = event["unix_time"]
    st.session_state[f"{select_key}_box"] = new_box
    if new_box is not None:
        st.rerun()  # redraw the image above with the new box
    st.warning("That rectangle is too small. Hold the mouse button and drag over the object.")
if box is not None:
    st.caption(f"Selected box {box} on frame {frame_idx}. Drag again to change it.")
    crop = frame[box[1] : box[3], box[0] : box[2]]
    st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption=f"Crop {crop.shape[1]}x{crop.shape[0]}", width=min(crop.shape[1], 300))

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
        meters_per_pixel=float(meters_per_px),
    )
    out_dir = RUNS_DIR / f"{video_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    bar = st.progress(0.0, text="Loading SAM2 (the first run may download weights)...")
    live = st.empty()
    events_box = st.empty()
    events: list[str] = []
    motion_live = st.empty()

    def on_progress(done: int, total: int, rec: dict, shown: np.ndarray) -> None:
        bar.progress(
            min(done / total, 1.0) if total else 0.0,
            text=f"Frame {rec['frame_idx']} · {done}/{total or '?'} · {rec['status']} · {rec['infer_ms']:.0f} ms",
        )
        # `shown` already has the mask, the direction arrow, "Moving <direction> <speed>" and the
        # camera-compensated frame-diff inset drawn on it by the tracker.
        live.image(
            cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), output_format="JPEG",
            caption="Latest tracked frame · red arrow = object's own motion (camera removed) · inset = frame difference",
        )  # fmt: skip
        if rec["speed_px_s"] is not None:
            cam = "" if rec["cam_ok"] else " (camera estimate failed, last one reused)"
            motion_live.markdown(
                f"**Moving {rec['direction']}** · {motion.speed_text(rec['speed_px_s'], meters_per_px)}{cam}"
            )
        if rec["status"] != "track":
            score = f" (match {rec['match_score']})" if rec["match_score"] is not None else ""
            events.append(f"frame {rec['frame_idx']}: {rec['status']}{score}")
            events_box.code("\n".join(events[-15:]), language=None)

    try:
        result = trk.track_video(video_path, frame_idx, box, cfg, out_dir, progress=on_progress, device=device)
    except Exception as exc:  # show model/video errors in the page instead of a bare traceback
        bar.empty()
        st.exception(exc)
        st.stop()
    bar.progress(1.0, text="Done")
    st.session_state["result"] = {
        **result, "video_name": video_path.name, "video_w": info["width"], "video_h": info["height"],
    }  # fmt: skip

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

    vid_w, vid_h = result.get("video_w", info["width"]), result.get("video_h", info["height"])
    has_motion = "ref_x" in result["records"][0]  # results from an older version lack the camera-compensated fields
    df = motion.motion_table(result["records"], meters_per_px) if has_motion else pd.DataFrame(result["records"])
    summary = motion.summarize(df, vid_w, meters_per_px) if has_motion else None

    st.subheader("Motion")
    if not has_motion:
        st.info("This result is from an older run. Run the tracking again to get direction and speed.")
    elif summary is None:
        st.info("Not enough frames with a mask to estimate motion.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Overall direction", summary["net_direction"].upper(),
                  f"{summary['net_displacement_px']:.0f} px from first to last", delta_color="off")  # fmt: skip
        k2.metric("Mean speed", f"{summary['mean_speed_px_s']:.0f} px/s")
        k3.metric("Max speed", f"{summary['max_speed_px_s']:.0f} px/s")
        if meters_per_px > 0:
            k4.metric("Mean / max speed", f"{summary['mean_speed_kmh']:.1f} / {summary['max_speed_kmh']:.1f} km/h")
        else:
            k4.metric("Real speed", "unknown", "set meters per pixel in the sidebar", delta_color="off")
        cam_share = m.get("camera_motion_ok", 0.0)
        st.caption(
            "Camera motion is removed: background points are tracked between consecutive frames and the camera "
            "motion is fitted with RANSAC, so only the object's own motion is left. "
            f"Camera motion was estimated on {cam_share:.0%} of the frame pairs"
            + (" (low: few background features, treat direction and speed as unreliable). " if cam_share < 0.7 else ". ")
            + "Real speed also needs the scale (meters per pixel) at the object's distance."
        )
        ok = df.dropna(subset=["cx", "cy"])
        fig, (ax_raw, ax_ref) = plt.subplots(1, 2, figsize=(12, 4))
        for ax, x, y, title in (
            (ax_raw, ok["cx"], ok["cy"], "Raw position in the image (camera motion included)"),
            (ax_ref, ok["ref_x"], ok["ref_y"], "Stabilized position (camera removed)"),
        ):
            ax.plot(x, y, color="gray", lw=0.6)
            sc = ax.scatter(x, y, c=ok["time_s"], cmap="viridis", s=16)
            ax.invert_yaxis()  # image coordinates: y grows downward
            ax.set_aspect("equal")
            ax.set_title(title, fontsize=10)
        fig.colorbar(sc, ax=[ax_raw, ax_ref], label="time (s)")
        st.pyplot(fig)
        plt.close(fig)

    motion_cols = ["frame_idx", "time_s", "status", "direction", "speed_px_s", "ref_x", "ref_y", "cam_ok"]
    motion_cols = [c for c in motion_cols + ["direction_deg", "speed_m_s", "speed_kmh"] if c in df.columns]
    tab_motion, tab_all, tab_events, tab_area, tab_speed = st.tabs(
        ["Motion log", "Detection log", "Events (seed / lost / re-seed)", "Mask area", "Speed"]
    )
    tab_motion.dataframe(df[motion_cols] if has_motion else df, use_container_width=True)
    tab_motion.download_button("Download motion log (CSV)", df.to_csv(index=False), "motion.csv", "text/csv")
    tab_all.dataframe(df, use_container_width=True)
    tab_events.dataframe(df[df["status"] != "track"], use_container_width=True)
    tab_area.line_chart(df.set_index("frame_idx")["mask_area_ratio"])
    if has_motion:
        tab_speed.line_chart(df.set_index("time_s")["speed_px_s"])
    else:
        tab_speed.info("Run the tracking again to get speed.")
