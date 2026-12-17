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
from PIL import Image
from streamlit_cropper import st_cropper

from src import hardware, motion
from src import sam2_tracker as trk

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs" / "streamlit"

st.set_page_config(page_title="SAM2 video tracker", layout="wide")
st.title("SAM2 video tracker")
st.caption(
    "Upload a video, place a movable box on a frame, then track with SAM2. "
    "Detection runs on a low-res copy for speed; the export video can stay at input quality."
)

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


def itinerary_figure(path: pd.DataFrame, *, title: str = "Object itinerary — camera motion removed (color = speed)"):
    """Scatter path in camera-removed coords; point color = speed (px/s)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(path["ref_x"], path["ref_y"], color="#90a4ae", lw=1.0, alpha=0.55, zorder=1)
    sc = ax.scatter(
        path["ref_x"],
        path["ref_y"],
        c=path["speed_px_s"],
        cmap="inferno",
        s=28,
        zorder=2,
        edgecolors="none",
    )
    ax.scatter(
        [path["ref_x"].iloc[0]], [path["ref_y"].iloc[0]],
        c="#43a047", s=90, marker="o", zorder=3, label="start",
    )  # fmt: skip
    ax.scatter(
        [path["ref_x"].iloc[-1]], [path["ref_y"].iloc[-1]],
        c="#e53935", s=90, marker="X", zorder=3, label="end",
    )  # fmt: skip
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (px, camera removed)")
    ax.set_ylabel("y (px, camera removed)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("speed (px/s)")
    fig.tight_layout()
    return fig


# --- sidebar ------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    sam_model = st.text_input(
        "SAM2 weights (name or path)", recommended or "sam2.1_t.pt",
        help="A name such as sam2.1_t.pt is downloaded on first use. sam2.1_t.pt is the fastest.",
    )  # fmt: skip
    imgsz_sam = st.select_slider(
        "SAM2 image size (model input)", [512, 768, 1024], value=512,
        help="Smaller is faster. Used only for detection.",
    )
    process_width = st.select_slider(
        "Detect frame width (low quality)", [320, 480, 640, 960, 1280], value=640,
        help="SAM2 tracks on this downscaled width for speed. The export video stays at the input resolution.",
    )
    output_full_res = st.checkbox(
        "Export video at input quality",
        value=True,
        help="Upscale boxes/masks onto original-resolution frames for tracked.mp4. Live preview stays low-res.",
    )
    use_motion_reseed = st.checkbox(
        "Keep box on moving area (frame-diff)",
        value=True,
        help="If SAM2 drifts onto background, re-seed on the bright blob in the camera-removed frame diff.",
    )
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
st.write(
    "**Move and resize the red box** on the frame (drag inside to move, drag the corners/edges to resize). "
    "Same idea as the interactive rectangle in `notebooks/03_test_draw_crop.ipynb`."
)
select_key = f"select_{abs(hash((str(video_path), frame_idx, process_width)))}"
pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
# st_cropper returns coords in original image space (it scales the display box back).
rect = st_cropper(
    pil_frame,
    realtime_update=True,
    box_color="#FF0000",
    aspect_ratio=None,
    return_type="box",
    key=select_key,
    should_resize_image=True,
    stroke_width=3,
)
box = None
if isinstance(rect, dict) and {"left", "top", "width", "height"} <= rect.keys():
    x1, y1 = float(rect["left"]), float(rect["top"])
    x2, y2 = x1 + float(rect["width"]), y1 + float(rect["height"])
    box = trk.clip_box([x1, y1, x2, y2], frame.shape)
    st.session_state[f"{select_key}_box"] = box
else:
    box = st.session_state.get(f"{select_key}_box")

if box is None:
    st.warning("Box is too small — enlarge it over the object.")
else:
    st.caption(f"Selected box {box} on frame {frame_idx}. Drag to move or resize.")
    crop = frame[box[1] : box[3], box[0] : box[2]]
    if crop.size:
        st.image(
            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            caption=f"Crop {crop.shape[1]}x{crop.shape[0]}",
            width=min(crop.shape[1], 300),
        )

# --- 3. track -----------------------------------------------------------------
st.header("3. Track with SAM2")
run = st.button("Run SAM2 tracking", type="primary", disabled=box is None)
if box is None:
    st.caption("Place the box over the object first.")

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
        output_full_res=bool(output_full_res),
        use_motion_reseed=bool(use_motion_reseed),
    )
    out_dir = RUNS_DIR / f"{video_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    bar = st.progress(0.0, text="Loading SAM2 (the first run may download weights)...")
    col_track, col_diff = st.columns(2, gap="small")
    live_track = col_track.empty()
    live_diff = col_diff.empty()
    events_box = st.empty()
    events: list[str] = []
    motion_live = st.empty()
    live_cols = st.columns(2, gap="medium")
    with live_cols[0]:
        st.subheader("Object speed (live)")
        live_speed = st.empty()
    with live_cols[1]:
        st.subheader("Itinerary (live)")
        live_path = st.empty()
    speed_rows: list[dict] = []
    path_rows: list[dict] = []

    def on_progress(done: int, total: int, rec: dict, shown: np.ndarray, diff_panel: np.ndarray | None) -> None:
        bar.progress(
            min(done / total, 1.0) if total else 0.0,
            text=f"Frame {rec['frame_idx']} · {done}/{total or '?'} · {rec['status']} · {rec['infer_ms']:.0f} ms",
        )
        live_track.image(
            cv2.cvtColor(shown, cv2.COLOR_BGR2RGB),
            output_format="JPEG",
            caption="Tracked frame · red arrow = object's own motion (camera removed)",
            use_container_width=True,
        )
        panel = diff_panel if diff_panel is not None else np.zeros_like(shown)
        live_diff.image(
            cv2.cvtColor(panel, cv2.COLOR_BGR2RGB),
            output_format="JPEG",
            caption="Frame diff (camera removed) · same size",
            use_container_width=True,
        )
        speed = rec.get("speed_px_s")
        ref_x, ref_y = rec.get("ref_x"), rec.get("ref_y")
        if speed is not None:
            cam = "" if rec["cam_ok"] else " (camera estimate failed, last one reused)"
            motion_live.markdown(
                f"**Moving {rec['direction']}** · {motion.speed_text(speed, meters_per_px)}{cam}"
            )
            row = {"time_s": rec["time_s"], "speed_px_s": float(speed)}
            if meters_per_px > 0:
                row["speed_kmh"] = float(speed) * float(meters_per_px) * 3.6
            speed_rows.append(row)
            live_speed.line_chart(pd.DataFrame(speed_rows).set_index("time_s"), use_container_width=True)
        if (
            speed is not None
            and ref_x is not None
            and ref_y is not None
            and np.isfinite(float(ref_x))
            and np.isfinite(float(ref_y))
        ):
            path_rows.append(
                {
                    "ref_x": float(ref_x),
                    "ref_y": float(ref_y),
                    "speed_px_s": float(speed),
                    "time_s": float(rec["time_s"]),
                }
            )
            # redraw every few points so UI stays responsive
            if len(path_rows) == 1 or len(path_rows) % 2 == 0 or done >= (total or done):
                path_df = pd.DataFrame(path_rows)
                fig = itinerary_figure(
                    path_df,
                    title=f"Live itinerary ({len(path_rows)} pts) — camera removed",
                )
                live_path.pyplot(fig, clear_figure=True)
                plt.close(fig)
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
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Frames tracked", m["processed_frames"])
    c2.metric("Mask found", f"{m['track_continuity']:.0%}", help="Share of frames with a usable SAM2 mask")
    c3.metric("Mean step time", f"{m['mean_infer_ms']:.0f} ms", help=f"{m['mean_infer_fps']:.2f} FPS on {m['device']}")
    c4.metric("Re-seeds ok", f"{m['reseed_successes']}/{m['reseed_attempts']}")
    c5.metric(
        "Output",
        m.get("output_size", "?"),
        f"detect @{m.get('detect_width', process_width)}px",
        delta_color="off",
    )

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

        st.subheader("Itinerary (object motion only · speed heatmap)")
        path = df.dropna(subset=["ref_x", "ref_y", "speed_px_s", "time_s"]).copy()
        if path.empty:
            st.info("Not enough stabilized points for an itinerary.")
        else:
            fig_p = itinerary_figure(path)
            st.pyplot(fig_p)
            plt.close(fig_p)
            st.caption(
                f"Full duration {path['time_s'].iloc[0]:.2f}s → {path['time_s'].iloc[-1]:.2f}s · "
                f"{len(path)} points · object motion only (drone/camera pan removed)"
            )

        st.subheader("Object speed over time")
        speed_plot = df.dropna(subset=["speed_px_s"]).set_index("time_s")
        if speed_plot.empty:
            st.info("No speed samples yet.")
        else:
            cols = ["speed_px_s"] + (["speed_kmh"] if meters_per_px > 0 and "speed_kmh" in speed_plot.columns else [])
            st.line_chart(speed_plot[cols], use_container_width=True)
            st.caption(
                "Speed (px/s)"
                + (" and km/h" if "speed_kmh" in cols else " — set meters per pixel in the sidebar for km/h")
            )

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
        tab_speed.line_chart(df.dropna(subset=["speed_px_s"]).set_index("time_s")["speed_px_s"])
    else:
        tab_speed.info("Run the tracking again to get speed.")
