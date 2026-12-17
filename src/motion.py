"""Direction and speed of a tracked object with the camera motion removed.

The camera moves, so the object's motion in the image is camera motion + its own motion.
For every pair of consecutive processed frames we:
1. track background corners (not on the object) with Lucas-Kanade optical flow,
2. fit the camera motion (shift + rotation + zoom) with RANSAC, which ignores points that
   move on their own (the object, parallax),
3. chain these into `A`, a map from the current frame to the first frame's coordinates.
   The object's centroid mapped through `A` only moves when the object itself moves.
4. velocity = displacement of that stabilized position over the last few tracked frames / time.

Same method as notebooks/02_sam2_track.ipynb. Positions and speeds from `MotionEstimator`
are in pixels of the frame it was given; `annotate` can scale the speed text to original pixels.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd

DIRECTIONS = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]


def direction_label(vx: float, vy: float, min_speed: float = 0.0) -> str:
    """8-way label as seen on screen (image y points down, so vy < 0 means 'up')."""
    if math.hypot(vx, vy) <= min_speed:
        return "stationary"
    angle = math.degrees(math.atan2(-vy, vx)) % 360
    return DIRECTIONS[int(round(angle / 45)) % 8]


def speed_text(speed_px_s: float, meters_per_pixel: float = 0.0) -> str:
    txt = f"{speed_px_s:.0f} px/s"
    if meters_per_pixel > 0:
        txt += f" = {speed_px_s * meters_per_pixel * 3.6:.1f} km/h"
    return txt


# --- camera motion ----------------------------------------------------------


def estimate_camera_motion(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    prev_mask: np.ndarray | None = None,
    *,
    max_corners: int = 400,
    min_inliers: int = 10,
    min_inlier_ratio: float = 0.3,
) -> tuple[np.ndarray | None, float]:
    """Camera motion between two consecutive frames.

    Returns (M, inlier_ratio). M is a 2x3 matrix mapping prev-frame points to current-frame
    points, or None when there are too few reliable background points.
    """
    h, w = gray.shape
    allowed = np.full((h, w), 255, np.uint8)
    if prev_mask is not None:  # keep corners off the object
        m = prev_mask.astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        allowed[cv2.dilate(m, np.ones((21, 21), np.uint8)) > 0] = 0
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=max_corners, qualityLevel=0.01, minDistance=10, mask=allowed)
    if pts is None or len(pts) < min_inliers:
        return None, 0.0
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
    good = status.ravel() == 1
    if good.sum() < min_inliers:
        return None, 0.0
    M, inliers = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None, 0.0
    inliers = inliers.ravel().astype(bool)
    ratio = float(inliers.sum()) / int(good.sum())
    if inliers.sum() < min_inliers or ratio < min_inlier_ratio:
        return None, ratio
    return M, ratio


def motion_diff_image(prev_gray: np.ndarray, gray: np.ndarray, M: np.ndarray) -> np.ndarray:
    """|current - previous warped by the camera motion|: the background cancels, movers stay."""
    h, w = gray.shape
    warped = cv2.warpAffine(prev_gray, M, (w, h))
    valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (w, h)) > 250  # skip the empty border
    diff = cv2.absdiff(cv2.GaussianBlur(warped, (5, 5), 0), cv2.GaussianBlur(gray, (5, 5), 0))
    diff[~valid] = 0
    return diff


# --- drawing ----------------------------------------------------------------


def draw_direction(img: np.ndarray, cx: float, cy: float, vx: float, vy: float, text: str) -> None:
    """Red arrow from the object centroid along its velocity, plus a text line (in place)."""
    n = math.hypot(vx, vy)
    if n > 0:
        end = (int(cx + vx / n * 70), int(cy + vy / n * 70))
        cv2.arrowedLine(img, (int(cx), int(cy)), end, (0, 0, 255), 4, tipLength=0.3)
    cv2.putText(img, text, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


def paste_diff(img: np.ndarray, diff: np.ndarray, width: int = 320) -> None:
    """Small inset of the compensated frame difference in the top-right corner (in place)."""
    small = cv2.resize(diff, (width, int(diff.shape[0] * width / diff.shape[1])))
    vis = cv2.applyColorMap(np.clip(small.astype(np.int32) * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    h, w = vis.shape[:2]
    x0, y0 = img.shape[1] - w - 8, 8
    img[y0 : y0 + h, x0 : x0 + w] = vis
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (255, 255, 255), 1)
    cv2.putText(img, "frame diff (camera removed)", (x0 + 4, y0 + h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def annotate(img: np.ndarray, info: dict, scale: float = 1.0, meters_per_pixel: float = 0.0) -> None:
    """Draw arrow, 'Moving <direction> <speed>' and the diff inset from a `MotionEstimator.update` result.

    `scale` converts the speed shown to original-video pixels (processed px -> original px).
    """
    speed = info["speed"]
    if math.isfinite(speed):
        txt = speed_text(speed * scale, meters_per_pixel)
        if info["direction"].startswith("stationary"):
            draw_direction(img, info["cx"], info["cy"], 0.0, 0.0, f"{info['direction']}  {txt}")
        else:
            draw_direction(img, info["cx"], info["cy"], info["vcx"], info["vcy"], f"Moving {info['direction']}  {txt}")
    elif info["direction"] == "lost":
        cv2.putText(img, "direction: lost", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if info["diff"] is not None:
        paste_diff(img, info["diff"])


# --- estimator --------------------------------------------------------------


class MotionEstimator:
    """Feed it every processed frame in order; it returns direction and speed with the camera removed."""

    def __init__(
        self,
        frame_width: int,
        smooth: int = 5,
        show_diff: bool = True,
        max_corners: int = 400,
        min_inliers: int = 10,
        min_inlier_ratio: float = 0.3,
    ):
        self.min_speed = 0.005 * frame_width  # below 0.5% of the frame width per second = stationary
        self.smooth = max(2, int(smooth))
        self.show_diff = show_diff
        self.cam_kw = dict(max_corners=max_corners, min_inliers=min_inliers, min_inlier_ratio=min_inlier_ratio)
        self.recent: list[tuple[float, float, float]] = []  # (time_s, ref_x, ref_y)
        self.prev_gray: np.ndarray | None = None
        self.prev_mask: np.ndarray | None = None
        self.A = np.eye(3)  # current frame -> first-frame coordinates
        self.last_M: np.ndarray | None = None

    def update(self, frame: np.ndarray, mask: np.ndarray | None, time_s: float) -> dict:
        """`mask` is the object's bool mask, or None when the object is lost on this frame."""
        nan = float("nan")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cam_ok, cam_ratio, diff = False, 0.0, None
        had_prev = self.prev_gray is not None
        if had_prev:
            M, cam_ratio = estimate_camera_motion(self.prev_gray, gray, self.prev_mask, **self.cam_kw)
            cam_ok = M is not None
            if cam_ok:
                self.last_M = M
            if self.last_M is not None:  # if this pair failed, reuse the last good camera motion
                self.A = self.A @ np.linalg.inv(np.vstack([self.last_M, [0.0, 0.0, 1.0]]))
                if self.show_diff:
                    diff = motion_diff_image(self.prev_gray, gray, self.last_M)

        out = dict(cx=nan, cy=nan, ref_x=nan, ref_y=nan, vx=nan, vy=nan, vcx=nan, vcy=nan, speed=nan)
        out.update(direction="lost", cam_ok=cam_ok, cam_ratio=cam_ratio, diff=diff)
        if mask is not None:
            m = mask
            if m.shape[:2] != frame.shape[:2]:
                m = cv2.resize(m.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.nonzero(m)
            out["cx"], out["cy"] = float(xs.mean()), float(ys.mean())
            rx, ry = (self.A @ np.array([out["cx"], out["cy"], 1.0]))[:2]  # same ground point = same ref position
            out["ref_x"], out["ref_y"] = float(rx), float(ry)
            self.recent.append((time_s, float(rx), float(ry)))
            del self.recent[: -self.smooth]
            if len(self.recent) >= 2 and self.recent[-1][0] > self.recent[0][0]:
                (ta, xa, ya), (tb, xb, yb) = self.recent[0], self.recent[-1]
                vx, vy = (xb - xa) / (tb - ta), (yb - ya) / (tb - ta)  # first-frame orientation
                vcx, vcy = np.linalg.inv(self.A[:2, :2]) @ np.array([vx, vy])  # same velocity on the current screen
                out.update(vx=vx, vy=vy, vcx=float(vcx), vcy=float(vcy), speed=math.hypot(vx, vy))
                out["direction"] = direction_label(vx, vy, self.min_speed) + ("" if cam_ok or not had_prev else "?")
            else:
                out["direction"] = "starting"
        self.prev_gray, self.prev_mask = gray, mask
        return out


# --- results table ----------------------------------------------------------


def motion_table(records: list[dict], meters_per_pixel: float = 0.0) -> pd.DataFrame:
    """Tracker records as a DataFrame, plus direction angle and real-world speed columns."""
    df = pd.DataFrame(records)
    angle = np.degrees(np.arctan2(-df["vy_px_s"].astype(float), df["vx_px_s"].astype(float))) % 360
    df["direction_deg"] = angle.round(0)
    if meters_per_pixel > 0:
        df["speed_m_s"] = (df["speed_px_s"] * meters_per_pixel).round(2)
        df["speed_kmh"] = (df["speed_m_s"] * 3.6).round(1)
    return df


def summarize(df: pd.DataFrame, frame_width: int, meters_per_pixel: float = 0.0) -> dict | None:
    """Overall motion in first-frame coordinates (camera removed): net direction, speeds, path length."""
    ok = df.dropna(subset=["ref_x", "ref_y", "speed_px_s"])
    if len(ok) < 2:
        return None
    first, last = ok.iloc[0], ok.iloc[-1]
    dx, dy = float(last["ref_x"] - first["ref_x"]), float(last["ref_y"] - first["ref_y"])
    out = {
        "net_direction": direction_label(dx, dy, 0.01 * frame_width),
        "net_displacement_px": math.hypot(dx, dy),
        "path_length_px": float(np.hypot(np.diff(ok["ref_x"]), np.diff(ok["ref_y"])).sum()),
        "duration_s": float(last["time_s"] - first["time_s"]),
        "mean_speed_px_s": float(ok["speed_px_s"].mean()),
        "max_speed_px_s": float(ok["speed_px_s"].max()),
    }
    if meters_per_pixel > 0:
        out["mean_speed_kmh"] = out["mean_speed_px_s"] * meters_per_pixel * 3.6
        out["max_speed_kmh"] = out["max_speed_px_s"] * meters_per_pixel * 3.6
    return out
