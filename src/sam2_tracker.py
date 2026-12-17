"""SAM2 video tracking helpers (logic from notebooks/02_sam2_track.ipynb).

Seed SAM2 with a box on one frame, track forward, re-seed by template matching
the seed crop when the mask is lost, and write an overlay video + detection logs.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .motion import MotionEstimator, annotate

OBJ_ID = 0
MIN_TEMPLATE_PX = 8


@dataclass
class TrackConfig:
    sam_model: str = "sam2.1_b.pt"  # name (auto-download) or path; lighter: sam2.1_t.pt
    imgsz_sam: int = 1024
    process_width: int = 1280  # frames wider than this are downscaled (never upscaled)
    frame_stride: int = 2  # process every Nth frame
    max_frames: int = 120  # 0 = until the end of the video
    lost_area_ratio: float = 0.002  # mask area / frame area below this => lost
    lost_streak: int = 2  # consecutive lost frames before re-seeding
    redetect_every: int = 8  # also try re-seeding periodically while lost
    template_match_thresh: float = 0.35
    motion_smooth: int = 5  # direction/speed over the last N tracked frames (camera motion removed)
    show_diff: bool = True  # inset with the camera-compensated difference of two consecutive frames
    meters_per_pixel: float = 0.0  # 0 = unknown: speed in px/s only; set it to also show km/h


# --- video / image helpers -------------------------------------------------


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resize_keep_aspect(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if width <= 0 or w <= width:
        return frame
    return cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {path}")
        return {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0,
            "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        }
    finally:
        cap.release()


def read_frame(path: str | Path, idx: int, width: int) -> np.ndarray:
    """BGR frame `idx`, downscaled to at most `width` px wide."""
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"Could not read frame {idx} from {path}")
    return resize_keep_aspect(frame, width)


def draw_box(img: np.ndarray, box, color=(0, 0, 255), thickness: int = 2) -> np.ndarray:
    out = img.copy()
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    return out


def clip_box(box, shape) -> list[int] | None:
    """Clip an xyxy box to the image; None if it is too small to use."""
    h, w = shape[:2]
    x1, x2 = sorted((box[0], box[2]))
    y1, y2 = sorted((box[1], box[3]))
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < MIN_TEMPLATE_PX or y2 - y1 < MIN_TEMPLATE_PX:
        return None
    return [x1, y1, x2, y2]


# --- template match (re-seed) ----------------------------------------------


def template_match_box(
    frame: np.ndarray, template: np.ndarray, *, thresh: float
) -> tuple[list[float] | None, float]:
    """Multi-scale OpenCV match of the seed crop -> box for SAM2."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tmpl0 = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    th0, tw0 = tmpl0.shape[:2]
    best_val, best_box = -1.0, None
    for scale in (0.35, 0.5, 0.7, 1.0, 1.3, 1.6):
        tw, th = max(MIN_TEMPLATE_PX, int(tw0 * scale)), max(MIN_TEMPLATE_PX, int(th0 * scale))
        if th >= gray.shape[0] or tw >= gray.shape[1]:
            continue
        tmpl = cv2.resize(tmpl0, (tw, th), interpolation=cv2.INTER_AREA)
        score = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(score)
        if float(max_val) > best_val:
            best_val = float(max_val)
            x1, y1 = max_loc
            best_box = [float(x1), float(y1), float(x1 + tw), float(y1 + th)]
    if best_box is None or best_val < thresh:
        return None, best_val
    return best_box, best_val


# --- SAM2 -------------------------------------------------------------------


def load_sam(cfg: TrackConfig, device: str):
    """New predictor per run, so memory from a previous video never leaks in."""
    from ultralytics.models.sam import SAM2DynamicInteractivePredictor

    overrides = {
        "conf": 0.01,
        "task": "segment",
        "mode": "predict",
        "imgsz": cfg.imgsz_sam,
        "model": cfg.sam_model,
        "device": device,
        "save": False,
        "verbose": False,
    }
    return SAM2DynamicInteractivePredictor(overrides=overrides, max_obj_num=1)


def extract_mask(results, shape) -> np.ndarray | None:
    result = results[0] if isinstance(results, (list, tuple)) else results
    if result is None or result.masks is None or len(result.masks) == 0:
        return None
    mask = result.masks.data[0].cpu().numpy() > 0.5
    h, w = shape[:2]
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask


def mask_stats(mask: np.ndarray | None) -> dict | None:
    if mask is None:
        return None
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return {
        "box": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
        "centroid": [float(xs.mean()), float(ys.mean())],
    }


def overlay_mask(frame: np.ndarray, mask: np.ndarray, color=(0, 255, 255), alpha=0.45) -> np.ndarray:
    out = frame.copy()
    color_img = np.zeros_like(out)
    color_img[mask] = color
    out[mask] = cv2.addWeighted(out, 1 - alpha, color_img, alpha, 0)[mask]
    stats = mask_stats(mask)
    if stats is not None:
        out = draw_box(out, stats["box"], color=color)
    return out


# --- output video -----------------------------------------------------------


def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def transcode_h264(src: Path, dst: Path) -> bool:
    """Re-encode to H.264 so browsers can play it. False if ffmpeg is unavailable/fails."""
    exe = _ffmpeg_exe()
    if exe is None:
        return False
    cmd = [
        exe, "-y", "-loglevel", "error", "-i", str(src),
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
        "-movflags", "+faststart", str(dst),
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 0


# --- main entry point -------------------------------------------------------

ProgressFn = Callable[[int, int, dict, np.ndarray], None]


def _num(v: float, scale: float = 1.0, nd: int = 1) -> float | None:
    """Rounded value for the logs; None (empty / null) instead of NaN."""
    return round(v * scale, nd) if math.isfinite(v) else None


def track_video(
    video_path: str | Path,
    seed_frame: int,
    seed_box: list[float],
    cfg: TrackConfig,
    out_dir: str | Path,
    progress: ProgressFn | None = None,
    device: str | None = None,
) -> dict:
    """Track the object in `seed_box` (xyxy, on frame `seed_frame` resized to cfg.process_width).

    Tracks forward from `seed_frame`. Writes tracked.mp4, detections.csv and detections.json
    to `out_dir` and returns {"records", "metrics", "video_path", "csv_path", "json_path",
    "browser_playable"}. Box/centroid columns in the logs are in original-video pixels.
    """
    video_path, out_dir = Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or pick_device()
    stride = max(1, int(cfg.frame_stride))

    info = video_info(video_path)
    cap = cv2.VideoCapture(str(video_path))
    writer = None
    raw_path = out_dir / "tracked_raw.mp4"
    out_path = out_dir / "tracked.mp4"
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(seed_frame))
        ok, raw = cap.read()
        if not ok:
            raise ValueError(f"Could not read seed frame {seed_frame}")
        frame = resize_keep_aspect(raw, cfg.process_width)
        to_orig = info["width"] / frame.shape[1]  # processed px -> original-video px

        box = clip_box(seed_box, frame.shape)
        if box is None:
            raise ValueError(f"Seed box is too small (< {MIN_TEMPLATE_PX}px) or outside the frame")
        template = frame[box[1] : box[3], box[0] : box[2]].copy()
        seed_box = [float(v) for v in box]

        sam = load_sam(cfg, device)
        est = MotionEstimator(frame.shape[1], smooth=cfg.motion_smooth, show_diff=cfg.show_diff)

        available = max(1, math.ceil((info["n_frames"] - seed_frame) / stride)) if info["n_frames"] else 0
        total = min(available, cfg.max_frames) if (cfg.max_frames and available) else (cfg.max_frames or available)

        records: list[dict] = []
        lost_streak = n_reseed = n_reseed_ok = 0
        raw_idx, processed = int(seed_frame), 0
        t_start = time.perf_counter()

        while True:
            t0 = time.perf_counter()
            status, score = "track", None
            if processed == 0:
                mask = extract_mask(
                    sam(source=frame, bboxes=[seed_box], obj_ids=[OBJ_ID], update_memory=True), frame.shape
                )
                status = "seed"
            else:
                mask = extract_mask(sam(source=frame), frame.shape)

            ok_mask = mask is not None and float(mask.mean()) >= cfg.lost_area_ratio
            if ok_mask:
                lost_streak = 0
            else:
                lost_streak += 1
                status = "lost"
                if lost_streak >= cfg.lost_streak or (lost_streak > 0 and processed % cfg.redetect_every == 0):
                    n_reseed += 1
                    rb, score = template_match_box(frame, template, thresh=cfg.template_match_thresh)
                    if rb is None:
                        status = "reseed_miss"
                    else:
                        new_mask = extract_mask(
                            sam(source=frame, bboxes=[rb], obj_ids=[OBJ_ID], update_memory=True), frame.shape
                        )
                        if new_mask is not None and float(new_mask.mean()) >= cfg.lost_area_ratio:
                            mask, ok_mask, lost_streak = new_mask, True, 0
                            n_reseed_ok += 1
                            status = "reseed_ok"
                        else:
                            status = "reseed_weak"

            stats = mask_stats(mask) if ok_mask else None
            dt = time.perf_counter() - t0
            # direction + speed with the camera motion removed (needs the previous processed frame)
            mo = est.update(frame, mask if ok_mask else None, raw_idx / info["fps"])
            rec = {
                "frame_idx": raw_idx,
                "time_s": round(raw_idx / info["fps"], 3),
                "status": status,
                "mask_ok": bool(ok_mask),
                "mask_area_ratio": round(float(mask.mean()), 6) if mask is not None else 0.0,
                "box_x1": round(stats["box"][0] * to_orig, 1) if stats else None,
                "box_y1": round(stats["box"][1] * to_orig, 1) if stats else None,
                "box_x2": round(stats["box"][2] * to_orig, 1) if stats else None,
                "box_y2": round(stats["box"][3] * to_orig, 1) if stats else None,
                "cx": round(stats["centroid"][0] * to_orig, 1) if stats else None,
                "cy": round(stats["centroid"][1] * to_orig, 1) if stats else None,
                "match_score": round(score, 3) if score is not None else None,
                "infer_ms": round(dt * 1000, 1),
                # object position in first-frame coordinates (camera removed), original-video px
                "ref_x": _num(mo["ref_x"], to_orig),
                "ref_y": _num(mo["ref_y"], to_orig),
                "vx_px_s": _num(mo["vx"], to_orig),
                "vy_px_s": _num(mo["vy"], to_orig),
                "speed_px_s": _num(mo["speed"], to_orig),
                "direction": mo["direction"],
                "cam_ok": bool(mo["cam_ok"]),
                "cam_inlier_ratio": round(mo["cam_ratio"], 3),
            }
            records.append(rec)

            shown = overlay_mask(frame, mask) if ok_mask else frame.copy()
            cv2.putText(
                shown, f"SAM2  frame {raw_idx}  {1.0 / max(dt, 1e-6):.1f} FPS  {status}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )  # fmt: skip
            annotate(shown, mo, to_orig, cfg.meters_per_pixel)  # arrow, direction + speed, frame-diff inset
            if writer is None:
                writer = cv2.VideoWriter(
                    str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    max(1.0, info["fps"] / stride), (shown.shape[1], shown.shape[0]),
                )  # fmt: skip
            writer.write(shown)
            processed += 1
            if progress is not None:
                progress(processed, total, rec, shown)

            if cfg.max_frames and processed >= cfg.max_frames:
                break
            if not all(cap.grab() for _ in range(stride - 1)):
                break
            ok, nxt = cap.read()
            if not ok:
                break
            raw_idx += stride
            frame = resize_keep_aspect(nxt, cfg.process_width)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    playable = transcode_h264(raw_path, out_path)
    if playable:
        raw_path.unlink(missing_ok=True)
    else:  # no ffmpeg: keep the mp4v file (downloadable, may not play in the browser)
        raw_path.replace(out_path)

    elapsed = time.perf_counter() - t_start
    mean_dt = float(np.mean([r["infer_ms"] for r in records])) / 1000.0
    n_ok = sum(r["mask_ok"] for r in records)
    metrics = {
        "device": device,
        "sam_model": cfg.sam_model,
        "seed_frame": int(seed_frame),
        "processed_frames": processed,
        "frames_with_mask": n_ok,
        "track_continuity": n_ok / processed,
        "mean_infer_ms": mean_dt * 1000,
        "mean_infer_fps": 1.0 / mean_dt if mean_dt > 0 else 0.0,
        "wall_seconds": elapsed,
        "reseed_attempts": n_reseed,
        "reseed_successes": n_reseed_ok,
        "camera_motion_ok": sum(r["cam_ok"] for r in records[1:]) / max(len(records) - 1, 1),
    }

    csv_path, json_path = out_dir / "detections.csv", out_dir / "detections.json"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    json_path.write_text(
        json.dumps(
            {
                "video": str(video_path),
                "seed": {"frame_idx": int(seed_frame), "box_processed_px": seed_box},
                "config": asdict(cfg),
                "metrics": metrics,
                "records": records,
            },
            indent=1,
        )
    )
    return {
        "records": records,
        "metrics": metrics,
        "video_path": out_path,
        "csv_path": csv_path,
        "json_path": json_path,
        "browser_playable": playable,
    }
