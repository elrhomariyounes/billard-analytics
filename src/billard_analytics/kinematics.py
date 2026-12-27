"""Signal-first pool table kinematics, broadcast gating, and SNR-gated audio snapping.

Implements Section 5 of ``docs/DIRECTION.md`` using deterministic, CPU-friendly
OpenCV / NumPy / SciPy / Pandas primitives with zero paid AI API dependencies:

1. Canonical 4-corner perspective homography (``640x320`` top-down) and
   single-frame per-match cloth HSV auto-calibration.
2. ``MainCamGate`` state machine separating ``MAIN_CAM_CLEAR``, ``NON_MAIN_CAM``
   (cuts, replays, close-ups, stinger wipes), and ``OCCLUDED`` (referee or
   player obstructing a static camera) via cloth-hue coverage, Gaussian-windowed
   rail-border SSIM, whole-frame cut delta, and hysteresis/dwell smoothing.
3. Eroded interior ball-motion filter that discards border-connected blobs
   (leaning players, arms, cue practice strokes) and retains compact interior
   ball-sized motion components.
4. Visual-first, SNR-gated 2-8 kHz impulsive power spectral flux audio snapping
   calibrated against a rolling ambient noise floor estimated strictly from
   visually still ``MAIN_CAM_CLEAR`` intervals.
5. Shot event extraction with pre-shot censoring flags, idempotent 10-minute
   chunk checkpointing for Google Colab / Drive resume, and diagnostic overlays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter
from scipy.signal import stft

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows non-CV audio/state tests without cv2
    cv2 = None  # type: ignore[assignment]


CANONICAL_WIDTH: int = 640
CANONICAL_HEIGHT: int = 320
CANONICAL_SIZE: tuple[int, int] = (CANONICAL_WIDTH, CANONICAL_HEIGHT)

SHOT_COLUMNS: tuple[str, ...] = (
    "shot_id",
    "match_id",
    "chunk_id",
    "t_rest",
    "t_visual_onset",
    "t_strike",
    "t_settle",
    "shot_pace_sec",
    "timing_source",
    "audio_snr_db",
    "timing_censored",
    "camera_state_at_strike",
    "peak_motion_energy",
    "active_blob_count",
    "youtube_t_sec",
    "youtube_url",
    "non_cloth_area_rest",
    "non_cloth_area_settle",
    "ball_area_delta",
    "estimated_balls_potted",
    "static_ball_disp_px",
)

FRAME_TRACE_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "t_sec",
    "camera_state",
    "is_main_cam",
    "cloth_ratio",
    "rail_ssim",
    "outer_anchor_ssim",
    "frame_cut_delta",
    "occluded_frac",
    "motion_energy",
    "active_blob_count",
    "ball_pixel_count",
    "border_rejected_area_frac",
    "interior_non_cloth_px",
)

__all__ = [
    "CANONICAL_WIDTH",
    "CANONICAL_HEIGHT",
    "CANONICAL_SIZE",
    "SHOT_COLUMNS",
    "FRAME_TRACE_COLUMNS",
    "CameraState",
    "MainCamGateConfig",
    "MainCamGate",
    "ShotDetectorConfig",
    "compute_table_homography",
    "warp_table_frame",
    "calibrate_cloth_hsv",
    "compute_cloth_mask",
    "compute_masked_ssim",
    "build_interior_mask",
    "extract_interior_ball_motion",
    "load_mono_wav",
    "compute_impulsive_spectral_flux",
    "estimate_rolling_ambient_noise_floor",
    "snap_strike_to_audio",
    "extract_still_intervals",
    "detect_shots_from_motion_trace",
    "merge_chunk_shot_tables",
    "load_chunk_manifest",
    "process_video_chunk",
    "run_match_kinematics_chunked",
    "render_diagnostic_overlay",
]


def _require_cv2() -> Any:
    if cv2 is None:
        raise ImportError(
            "opencv-python-headless (cv2) is required for video/image kinematics."
        )
    return cv2


def _build_youtube_url(youtube_id: str, youtube_t_sec: float) -> str:
    yt_id = str(youtube_id or "").strip()
    if not yt_id or not np.isfinite(youtube_t_sec):
        return ""
    t_int = int(round(max(0.0, float(youtube_t_sec))))
    return f"https://www.youtube.com/watch?v={yt_id}&t={t_int}s"


def _get_git_commit_sha(repo_dir: str | Path | None = None) -> str:
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        sha = proc.stdout.strip()
        if proc.returncode == 0 and sha:
            return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _validate_canonical_size(canonical_size: tuple[int, int]) -> tuple[int, int]:
    if len(canonical_size) != 2:
        raise ValueError(f"canonical_size must be a (width, height) pair, got {canonical_size!r}")
    w, h = int(canonical_size[0]), int(canonical_size[1])
    if w < 32 or h < 32:
        raise ValueError(f"canonical_size dimensions must be >= 32, got {(w, h)}")
    return w, h


# ---------------------------------------------------------------------------
# 1. Canonical 4-Corner Perspective Homography & Cloth HSV Auto-Calibration
# ---------------------------------------------------------------------------


def compute_table_homography(
    corners_px: Sequence[Sequence[float]] | np.ndarray,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
) -> np.ndarray:
    """Compute a 3x3 float64 homography mapping inner cushion corners to top-down view.

    Parameters
    ----------
    corners_px:
        4 inner cushion corners ordered ``[TL, TR, BR, BL]`` in source image pixels.
    canonical_size:
        Output ``(width, height)`` in pixels. Defaults to ``(640, 320)``.

    Returns
    -------
    np.ndarray
        ``(3, 3)`` ``float64`` perspective transform matrix ``H``.
    """
    cv = _require_cv2()
    w, h = _validate_canonical_size(canonical_size)

    pts = np.asarray(corners_px, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(
            f"corners_px must have shape (4, 2) ordered [TL, TR, BR, BL], got {pts.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError("corners_px must contain only finite numeric coordinates.")

    # Verify pairwise distinct vertices.
    for i in range(4):
        for j in range(i + 1, 4):
            if np.linalg.norm(pts[i] - pts[j]) < 1.0:
                raise ValueError(
                    f"corners_px contains duplicate or near-coincident points at indices {i} and {j}."
                )

    # Verify non-degenerate polygon area via shoelace formula.
    x = pts[:, 0]
    y = pts[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if abs(signed_area) < 100.0:
        raise ValueError(
            f"corners_px polygon area is too small/degenerate ({abs(signed_area):.2f} px^2)."
        )

    # Verify strict convexity (no bowtie/self-intersecting ordering).
    cross_signs: list[float] = []
    for i in range(4):
        e1 = pts[(i + 1) % 4] - pts[i]
        e2 = pts[(i + 2) % 4] - pts[(i + 1) % 4]
        cross = float(e1[0] * e2[1] - e1[1] * e2[0])
        cross_signs.append(cross)
    if not (all(c > 0.0 for c in cross_signs) or all(c < 0.0 for c in cross_signs)):
        raise ValueError(
            "corners_px must form a convex quadrilateral ordered [TL, TR, BR, BL]."
        )

    dst = np.array(
        [
            [0.0, 0.0],
            [float(w - 1), 0.0],
            [float(w - 1), float(h - 1)],
            [0.0, float(h - 1)],
        ],
        dtype=np.float32,
    )
    H = cv.getPerspectiveTransform(pts.astype(np.float32), dst).astype(np.float64)
    if not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-12:
        raise ValueError("Computed homography matrix is singular or non-finite.")
    return H


def warp_table_frame(
    frame_bgr: np.ndarray,
    homography: np.ndarray,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
) -> np.ndarray:
    """Warp a raw video frame into the canonical top-down ``640x320`` table view."""
    cv = _require_cv2()
    w, h = _validate_canonical_size(canonical_size)
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim not in (2, 3):
        raise ValueError("frame_bgr must be a non-empty 2D or 3D image array.")
    H = np.asarray(homography, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        raise ValueError(f"homography must be a finite (3, 3) matrix, got shape {H.shape}.")
    return cv.warpPerspective(
        frame_bgr,
        H,
        (w, h),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def compute_cloth_mask(
    warped_bgr: np.ndarray,
    cloth_hsv_range: dict[str, Any],
) -> np.ndarray:
    """Return a binary ``uint8`` mask (``0`` or ``255``) of table-cloth pixels."""
    cv = _require_cv2()
    if warped_bgr.ndim != 3 or warped_bgr.shape[2] != 3:
        raise ValueError("warped_bgr must be a 3-channel BGR image.")

    if "h_low" in cloth_hsv_range and "h_high" in cloth_hsv_range:
        h_low = int(cloth_hsv_range["h_low"]) % 180
        h_high = int(cloth_hsv_range["h_high"]) % 180
        s_low = int(cloth_hsv_range["s_low"])
        s_high = int(cloth_hsv_range["s_high"])
        v_low = int(cloth_hsv_range["v_low"])
        v_high = int(cloth_hsv_range["v_high"])
        wraps_hue = bool(cloth_hsv_range.get("wraps_hue", h_low > h_high))
    elif "lower" in cloth_hsv_range and "upper" in cloth_hsv_range:
        lo = cloth_hsv_range["lower"]
        hi = cloth_hsv_range["upper"]
        h_low, s_low, v_low = int(lo[0]) % 180, int(lo[1]), int(lo[2])
        h_high, s_high, v_high = int(hi[0]) % 180, int(hi[1]), int(hi[2])
        wraps_hue = h_low > h_high
    else:
        raise ValueError(
            "cloth_hsv_range must define ('h_low', 'h_high', 's_low', 's_high', 'v_low', 'v_high') "
            "or ('lower', 'upper')."
        )

    hsv = cv.cvtColor(warped_bgr, cv.COLOR_BGR2HSV)
    if not wraps_hue:
        lower = np.array([h_low, s_low, v_low], dtype=np.uint8)
        upper = np.array([h_high, s_high, v_high], dtype=np.uint8)
        return cv.inRange(hsv, lower, upper)

    # Wrap-around hue range (e.g., red/burgundy cloth straddling 0/179 in OpenCV HSV).
    m1 = cv.inRange(
        hsv,
        np.array([h_low, s_low, v_low], dtype=np.uint8),
        np.array([179, s_high, v_high], dtype=np.uint8),
    )
    m2 = cv.inRange(
        hsv,
        np.array([0, s_low, v_low], dtype=np.uint8),
        np.array([h_high, s_high, v_high], dtype=np.uint8),
    )
    return cv.bitwise_or(m1, m2)


def calibrate_cloth_hsv(
    warped_ref_bgr: np.ndarray,
    margin_frac: float = 0.12,
) -> dict[str, Any]:
    """Auto-calibrate per-match cloth HSV bounds from one clean warped reference frame.

    Uses a smoothed circular hue histogram over the interior playing surface so
    colored balls, glare, and pocket shadows do not bias cloth detection on
    either blue or green tournament tables.
    """
    cv = _require_cv2()
    if warped_ref_bgr is None or warped_ref_bgr.ndim != 3 or warped_ref_bgr.shape[2] != 3:
        raise ValueError("warped_ref_bgr must be a non-empty (H, W, 3) BGR image.")
    if not (0.0 <= margin_frac < 0.45):
        raise ValueError(f"margin_frac must be in [0.0, 0.45), got {margin_frac}")

    h, w = warped_ref_bgr.shape[:2]
    my = int(round(h * margin_frac))
    mx = int(round(w * margin_frac))
    crop = warped_ref_bgr[my : max(my + 1, h - my), mx : max(mx + 1, w - mx)]
    hsv = cv.cvtColor(crop, cv.COLOR_BGR2HSV)

    h_chan = hsv[:, :, 0].reshape(-1).astype(np.int32)
    s_chan = hsv[:, :, 1].reshape(-1).astype(np.int32)
    v_chan = hsv[:, :, 2].reshape(-1).astype(np.int32)

    # Exclude near-achromatic pixels (cue ball, chalk glare, black pocket shadows).
    chroma_mask = (s_chan >= 35) & (v_chan >= 30)
    if int(np.sum(chroma_mask)) < max(50, int(0.05 * h_chan.size)):
        chroma_mask = np.ones_like(h_chan, dtype=bool)

    h_cand = h_chan[chroma_mask]
    s_cand = s_chan[chroma_mask]
    v_cand = v_chan[chroma_mask]

    # Circular 180-bin hue histogram with wrap-around 5-bin smoothing.
    hist = np.bincount(h_cand, minlength=180).astype(np.float64)
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    kernel /= kernel.sum()
    padded = np.concatenate([hist[-2:], hist, hist[:2]])
    smooth_hist = np.convolve(padded, kernel, mode="valid")
    h_mode = int(np.argmax(smooth_hist))

    # Signed circular angular distance from dominant cloth hue in [-90, 89].
    dh = ((h_cand - h_mode + 90) % 180) - 90
    inliers = np.abs(dh) <= 18
    if int(np.sum(inliers)) < 25:
        inliers = np.ones_like(dh, dtype=bool)

    dh_in = dh[inliers]
    s_in = s_cand[inliers]
    v_in = v_cand[inliers]

    dh_p5, dh_p95 = np.percentile(dh_in, [5.0, 95.0])
    s_p5, s_p95 = np.percentile(s_in, [5.0, 95.0])
    v_p5, v_p95 = np.percentile(v_in, [5.0, 95.0])

    h_half_span = int(np.clip(np.ceil(max(abs(dh_p5), abs(dh_p95)) + 6.0), 10, 26))
    h_low = int((h_mode - h_half_span) % 180)
    h_high = int((h_mode + h_half_span) % 180)
    s_low = int(np.clip(np.floor(s_p5 - 25.0), 20, 220))
    s_high = int(np.clip(np.ceil(s_p95 + 35.0), min(255, s_low + 20), 255))
    v_low = int(np.clip(np.floor(v_p5 - 35.0), 20, 220))
    v_high = int(np.clip(np.ceil(v_p95 + 40.0), min(255, v_low + 20), 255))

    result: dict[str, Any] = {
        "h_low": h_low,
        "h_high": h_high,
        "s_low": s_low,
        "s_high": s_high,
        "v_low": v_low,
        "v_high": v_high,
        "h_mode": h_mode,
        "wraps_hue": bool(h_low > h_high),
        "lower": [h_low, s_low, v_low],
        "upper": [h_high, s_high, v_high],
    }
    ref_mask = compute_cloth_mask(warped_ref_bgr, result)
    result["ref_cloth_ratio"] = float(np.mean(ref_mask > 0))
    return result


# ---------------------------------------------------------------------------
# 2. Fast Gaussian-Windowed SSIM & Main-Cam / Occlusion State Machine
# ---------------------------------------------------------------------------


def compute_masked_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask: np.ndarray | None = None,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 255.0,
) -> float:
    """Compute Gaussian-windowed SSIM using OpenCV/SciPy (no scikit-image required).

    When ``mask`` is provided, averages the local SSIM map strictly over pixels
    where ``mask > 0`` (e.g., the outer cushion/rail ring).
    """
    if img_a.shape[:2] != img_b.shape[:2]:
        raise ValueError(f"Image shape mismatch: {img_a.shape} vs {img_b.shape}")

    def _to_gray_f32(img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            if cv2 is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # BGR luminance weights fallback.
            return (
                0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
            ).astype(np.float32)
        return img.astype(np.float32)

    a = _to_gray_f32(img_a)
    b = _to_gray_f32(img_b)
    h, w = a.shape
    k = int(min(window_size, h, w))
    if k % 2 == 0:
        k = max(3, k - 1)
    k = max(3, k)

    def _blur(arr: np.ndarray) -> np.ndarray:
        if cv2 is not None:
            return cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma)
        truncate = max(1.0, (k - 1) / (2.0 * max(sigma, 1e-6)))
        return gaussian_filter(arr, sigma=sigma, truncate=truncate)

    c1 = float((0.01 * data_range) ** 2)
    c2 = float((0.03 * data_range) ** 2)

    mu_a = _blur(a)
    mu_b = _blur(b)
    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = np.maximum(0.0, _blur(a * a) - mu_a_sq)
    sigma_b_sq = np.maximum(0.0, _blur(b * b) - mu_b_sq)
    sigma_ab = _blur(a * b) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)

    if mask is not None:
        m = mask > 0
        if not np.any(m):
            return 0.0
        val = float(np.mean(ssim_map[m]))
    else:
        val = float(np.mean(ssim_map))
    return float(np.clip(val, -1.0, 1.0))


class CameraState(str, Enum):
    """Per-frame camera visibility state for the ``is_main_cam`` gate."""

    MAIN_CAM_CLEAR = "MAIN_CAM_CLEAR"
    NON_MAIN_CAM = "NON_MAIN_CAM"
    OCCLUDED = "OCCLUDED"


@dataclass
class MainCamGateConfig:
    """Thresholds and dwell smoothing parameters for :class:`MainCamGate`."""

    canonical_size: tuple[int, int] = CANONICAL_SIZE
    rail_ring_frac: float = 0.08
    cloth_ratio_clear_min: float = 0.50
    cloth_ratio_rel_min: float = 0.65
    cloth_ratio_non_main_max: float = 0.30
    rail_ssim_clear_min: float = 0.55
    rail_ssim_non_main_max: float = 0.42
    rail_ssim_occluded_min: float = 0.38
    cut_delta_thresh: float = 0.22
    occluded_component_min_frac: float = 0.035
    occluded_enter_frac: float = 0.08
    occluded_clear_frac: float = 0.05
    dwell_to_non_main: int = 2
    dwell_to_occluded: int = 3
    dwell_to_clear: int = 4
    thumb_size: tuple[int, int] = (160, 90)
    outer_anchor_ssim_clear_min: float = 0.50
    outer_anchor_ssim_non_main_max: float = 0.42
    outer_anchor_ssim_instant_cut_max: float = 0.35
    outer_anchor_hud_exclude_bottom_frac: float = 0.17


class MainCamGate:
    """Single-reference-frame broadcast camera-cut and occlusion state machine.

    Initialized from one clean wide reference frame and 4 inner cushion corners,
    this gate separates ``MAIN_CAM_CLEAR``, ``NON_MAIN_CAM`` (replays, close-ups,
    stinger wipes), and ``OCCLUDED`` (referee or player blocking the static table
    view) with hysteresis and dwell smoothing to prevent 1-frame flicker.
    """

    def __init__(
        self,
        ref_frame_bgr: np.ndarray,
        corners_px: Sequence[Sequence[float]] | np.ndarray,
        cloth_hsv_range: dict[str, Any] | None = None,
        config: MainCamGateConfig | None = None,
    ) -> None:
        cv = _require_cv2()
        self.config = config or MainCamGateConfig()
        self.canonical_size = _validate_canonical_size(self.config.canonical_size)
        self.corners_px = np.asarray(corners_px, dtype=np.float64)
        self.homography = compute_table_homography(self.corners_px, self.canonical_size)

        self.ref_warped_bgr = warp_table_frame(ref_frame_bgr, self.homography, self.canonical_size)
        self.ref_warped_gray = cv.cvtColor(self.ref_warped_bgr, cv.COLOR_BGR2GRAY)

        if cloth_hsv_range is None:
            self.cloth_hsv_range = calibrate_cloth_hsv(self.ref_warped_bgr)
        else:
            self.cloth_hsv_range = dict(cloth_hsv_range)

        ref_cloth_mask = compute_cloth_mask(self.ref_warped_bgr, self.cloth_hsv_range)
        self.ref_cloth_ratio = float(np.mean(ref_cloth_mask > 0))
        self.cloth_hsv_range.setdefault("ref_cloth_ratio", self.ref_cloth_ratio)

        _, self.rail_ring_mask = build_interior_mask(
            self.canonical_size, erode_frac=self.config.rail_ring_frac
        )

        # Build static outer-table anchor mask in thumbnail space (rails, pockets,
        # and immediate surround outside inner cushion polygon, excluding bottom HUD).
        tw, th = self.config.thumb_size
        ref_h, ref_w = ref_frame_bgr.shape[:2]
        ref_thumb = cv.resize(ref_frame_bgr, (tw, th), interpolation=cv.INTER_AREA)
        self.ref_thumb_gray = cv.cvtColor(ref_thumb, cv.COLOR_BGR2GRAY).astype(np.float32)

        sx = float(tw) / float(max(1, ref_w))
        sy = float(th) / float(max(1, ref_h))
        thumb_corners = np.round(
            np.column_stack([self.corners_px[:, 0] * sx, self.corners_px[:, 1] * sy])
        ).astype(np.int32)
        inner_poly = np.zeros((th, tw), dtype=np.uint8)
        cv.fillConvexPoly(inner_poly, thumb_corners.reshape(-1, 1, 2), 255)

        ring_r = max(3, int(round(0.16 * float(min(tw, th)))))
        k_size = 2 * ring_r + 1
        anchor_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_size, k_size))
        dilated_poly = cv.dilate(inner_poly, anchor_kernel)
        outer_mask = cv.bitwise_and(dilated_poly, cv.bitwise_not(inner_poly))

        hud_frac = float(np.clip(self.config.outer_anchor_hud_exclude_bottom_frac, 0.0, 0.5))
        hud_rows = int(round(th * hud_frac))
        if hud_rows > 0:
            outer_mask[th - hud_rows :, :] = 0

        if int(np.count_nonzero(outer_mask)) < 50:
            outer_mask = cv.bitwise_not(inner_poly)
            if hud_rows > 0:
                outer_mask[th - hud_rows :, :] = 0
        self.outer_anchor_mask = outer_mask

        self.state: CameraState = CameraState.MAIN_CAM_CLEAR
        self._initialized: bool = False
        self._pending_state: CameraState | None = None
        self._pending_count: int = 0
        self._prev_thumb_gray: np.ndarray | None = None
        self._prev_thumb_hist: np.ndarray | None = None
        self.last_cloth_mask: np.ndarray | None = None

    def reset(self, initial_state: CameraState = CameraState.MAIN_CAM_CLEAR) -> None:
        """Reset temporal hysteresis and previous-frame cut-delta buffers."""
        self.state = initial_state
        self._initialized = False
        self._pending_state = None
        self._pending_count = 0
        self._prev_thumb_gray = None
        self._prev_thumb_hist = None
        self.last_cloth_mask = None

    def _compute_frame_cut_delta(self, frame_bgr: np.ndarray) -> float:
        cv = _require_cv2()
        tw, th = self.config.thumb_size
        thumb = cv.resize(frame_bgr, (tw, th), interpolation=cv.INTER_AREA)
        thumb_gray = cv.cvtColor(thumb, cv.COLOR_BGR2GRAY).astype(np.float32)
        thumb_hsv = cv.cvtColor(thumb, cv.COLOR_BGR2HSV)
        hist = cv.calcHist([thumb_hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).reshape(-1)
        hist_sum = float(np.sum(hist))
        if hist_sum > 0.0:
            hist = hist / hist_sum

        if self._prev_thumb_gray is None or self._prev_thumb_hist is None:
            self._prev_thumb_gray = thumb_gray
            self._prev_thumb_hist = hist
            return 0.0

        pixel_mad = float(np.mean(np.abs(thumb_gray - self._prev_thumb_gray)) / 255.0)
        hist_l1 = 0.5 * float(np.sum(np.abs(hist - self._prev_thumb_hist)))
        cut_delta = float(np.clip(0.55 * pixel_mad + 0.45 * hist_l1, 0.0, 1.0))

        self._prev_thumb_gray = thumb_gray
        self._prev_thumb_hist = hist
        return cut_delta

    def _compute_occluded_frac(self, cloth_mask: np.ndarray) -> float:
        cv = _require_cv2()
        h, w = cloth_mask.shape[:2]
        # Downsample 2x for fast connected-component foreground occlusion check.
        small = cv.resize(cloth_mask, (max(16, w // 2), max(16, h // 2)), interpolation=cv.INTER_NEAREST)
        non_cloth = (small == 0).astype(np.uint8)
        total_px = float(non_cloth.size)
        min_comp_px = max(4.0, self.config.occluded_component_min_frac * total_px)

        n_labels, _, stats, _ = cv.connectedComponentsWithStats(non_cloth, connectivity=8)
        if n_labels <= 1:
            return 0.0
        areas = stats[1:, cv.CC_STAT_AREA]
        large_px = float(np.sum(areas[areas >= min_comp_px]))
        return float(np.clip(large_px / total_px, 0.0, 1.0))

    def _classify_raw(
        self,
        cloth_ratio: float,
        rail_ssim: float,
        outer_anchor_ssim: float,
        frame_cut_delta: float,
        occluded_frac: float,
    ) -> CameraState:
        cfg = self.config
        eff_cloth_clear = max(
            0.25,
            min(cfg.cloth_ratio_clear_min, cfg.cloth_ratio_rel_min * self.ref_cloth_ratio),
        )

        # 0. Hard outer-table static anchor gate: catches overhead/close-up cameras
        #    that share table cloth color but lack the main-angle rails & surround.
        if outer_anchor_ssim < cfg.outer_anchor_ssim_non_main_max:
            return CameraState.NON_MAIN_CAM

        # 1. Broadcast cut, replay stinger, or alternate-angle / close-up shot.
        sharp_cut_non_main = (
            frame_cut_delta >= cfg.cut_delta_thresh
            and (rail_ssim < cfg.rail_ssim_clear_min or cloth_ratio < eff_cloth_clear)
        )
        # Close-up zoomed onto cloth (high cloth_ratio, low rail_ssim, low occlusion)
        # or cutaway where rail geometry is completely lost.
        lost_rail_geometry = (
            rail_ssim < cfg.rail_ssim_non_main_max
            and occluded_frac < cfg.occluded_enter_frac
        )
        total_loss = (
            rail_ssim < cfg.rail_ssim_occluded_min
            and (
                cloth_ratio < cfg.cloth_ratio_non_main_max
                or frame_cut_delta >= (0.5 * cfg.cut_delta_thresh)
            )
        )
        if sharp_cut_non_main or lost_rail_geometry or total_loss:
            return CameraState.NON_MAIN_CAM

        # 2. Static main camera partially blocked by referee/player foreground blob.
        if occluded_frac >= cfg.occluded_enter_frac or (
            cloth_ratio < eff_cloth_clear and rail_ssim >= cfg.rail_ssim_occluded_min
        ):
            return CameraState.OCCLUDED

        # 3. Clean unobstructed main camera.
        if (
            outer_anchor_ssim >= cfg.outer_anchor_ssim_clear_min
            and rail_ssim >= cfg.rail_ssim_clear_min
            and cloth_ratio >= eff_cloth_clear
            and occluded_frac <= cfg.occluded_clear_frac
            and frame_cut_delta < cfg.cut_delta_thresh
        ):
            return CameraState.MAIN_CAM_CLEAR

        # Hysteresis dead-band: keep current state to avoid boundary flicker.
        return self.state if self._initialized else CameraState.OCCLUDED

    def _apply_dwell(
        self,
        raw_state: CameraState,
        frame_cut_delta: float,
        outer_anchor_ssim: float,
    ) -> CameraState:
        if not self._initialized:
            self.state = raw_state
            self._initialized = True
            self._pending_state = None
            self._pending_count = 0
            return self.state

        if raw_state == self.state:
            self._pending_state = None
            self._pending_count = 0
            return self.state

        if self._pending_state == raw_state:
            self._pending_count += 1
        else:
            self._pending_state = raw_state
            self._pending_count = 1

        cfg = self.config
        if raw_state == CameraState.NON_MAIN_CAM:
            instant_cut = (
                frame_cut_delta >= cfg.cut_delta_thresh
                or outer_anchor_ssim < cfg.outer_anchor_ssim_instant_cut_max
            )
            req = 1 if instant_cut else max(1, cfg.dwell_to_non_main)
        elif raw_state == CameraState.OCCLUDED:
            req = max(1, cfg.dwell_to_occluded)
        else:
            req = max(1, cfg.dwell_to_clear)

        if self._pending_count >= req:
            self.state = raw_state
            self._pending_state = None
            self._pending_count = 0
        return self.state

    def update(
        self,
        frame_bgr: np.ndarray,
        warped_bgr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Classify a frame and return per-frame state and diagnostic metrics."""
        cv = _require_cv2()
        warped = (
            warped_bgr
            if warped_bgr is not None
            else warp_table_frame(frame_bgr, self.homography, self.canonical_size)
        )
        warped_gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
        cloth_mask = compute_cloth_mask(warped, self.cloth_hsv_range)
        self.last_cloth_mask = cloth_mask

        cloth_ratio = float(np.mean(cloth_mask > 0))
        rail_ssim = compute_masked_ssim(
            self.ref_warped_gray,
            warped_gray,
            mask=self.rail_ring_mask,
        )
        frame_cut_delta = self._compute_frame_cut_delta(frame_bgr)
        curr_thumb_gray = self._prev_thumb_gray
        if curr_thumb_gray is None:
            outer_anchor_ssim = 0.0
        elif not np.any(self.outer_anchor_mask > 0):
            outer_anchor_ssim = 1.0
        else:
            outer_anchor_ssim = compute_masked_ssim(
                self.ref_thumb_gray,
                curr_thumb_gray,
                mask=self.outer_anchor_mask,
                window_size=7,
            )
        occluded_frac = self._compute_occluded_frac(cloth_mask)

        raw_state = self._classify_raw(
            cloth_ratio,
            rail_ssim,
            outer_anchor_ssim,
            frame_cut_delta,
            occluded_frac,
        )
        smoothed_state = self._apply_dwell(raw_state, frame_cut_delta, outer_anchor_ssim)

        return {
            "state": smoothed_state,
            "raw_state": raw_state,
            "is_main_cam": bool(smoothed_state == CameraState.MAIN_CAM_CLEAR),
            "cloth_ratio": cloth_ratio,
            "rail_ssim": rail_ssim,
            "outer_anchor_ssim": outer_anchor_ssim,
            "frame_cut_delta": frame_cut_delta,
            "occluded_frac": occluded_frac,
        }


# ---------------------------------------------------------------------------
# 3. Eroded Interior Ball-Motion Filter (Discards Leaning Players / Cues)
# ---------------------------------------------------------------------------


def build_interior_mask(
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
    erode_frac: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Build disjoint ``(interior_mask, border_ring_mask)`` uint8 masks (0/255).

    Erodes the canonical playing surface inward uniformly by
    ``round(min(width, height) * erode_frac)`` pixels (~5% of table width) so
    that rail-crossing body parts and cue practice strokes touch
    ``border_ring_mask`` and can be rejected cleanly.
    """
    w, h = _validate_canonical_size(canonical_size)
    if not (0.0 < erode_frac < 0.45):
        raise ValueError(f"erode_frac must be in (0.0, 0.45), got {erode_frac}")

    margin = max(2, int(round(min(w, h) * erode_frac)))
    interior_mask = np.zeros((h, w), dtype=np.uint8)
    interior_mask[margin : h - margin, margin : w - margin] = 255
    border_ring_mask = (255 - interior_mask).astype(np.uint8)
    return interior_mask, border_ring_mask


def extract_interior_ball_motion(
    prev_warped_bgr: np.ndarray,
    curr_warped_bgr: np.ndarray,
    interior_mask: np.ndarray,
    border_ring_mask: np.ndarray,
    min_area_frac: float = 0.0004,
    max_area_frac: float = 0.010,
    diff_thresh: int = 18,
    max_aspect_ratio: float = 3.5,
) -> dict[str, Any]:
    """Extract compact interior ball-sized motion while discarding border-touching blobs.

    Connected components are evaluated on the *full* warped table before
    discarding any component that overlaps ``border_ring_mask``. This prevents
    a leaning player's arm, torso, or cue practice stroke from being severed at
    the erosion boundary into a false interior trigger.
    """
    cv = _require_cv2()
    if prev_warped_bgr.shape != curr_warped_bgr.shape:
        raise ValueError(
            f"Frame shape mismatch: {prev_warped_bgr.shape} vs {curr_warped_bgr.shape}"
        )
    h, w = prev_warped_bgr.shape[:2]
    if interior_mask.shape[:2] != (h, w) or border_ring_mask.shape[:2] != (h, w):
        raise ValueError("interior_mask and border_ring_mask must match warped frame dimensions.")

    prev_blur = cv.GaussianBlur(prev_warped_bgr, (3, 3), 0)
    curr_blur = cv.GaussianBlur(curr_warped_bgr, (3, 3), 0)

    prev_gray = cv.cvtColor(prev_blur, cv.COLOR_BGR2GRAY)
    curr_gray = cv.cvtColor(curr_blur, cv.COLOR_BGR2GRAY)
    gray_diff = cv.absdiff(prev_gray, curr_gray)

    # Max per-channel BGR absdiff captures isoluminant chroma changes (e.g. red ball on green cloth).
    chroma_diff = np.max(cv.absdiff(prev_blur, curr_blur), axis=2)
    combined_diff = np.maximum(gray_diff, chroma_diff)

    raw_motion = (combined_diff >= int(diff_thresh)).astype(np.uint8) * 255
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    raw_motion = cv.morphologyEx(raw_motion, cv.MORPH_OPEN, kernel)
    raw_motion = cv.morphologyEx(raw_motion, cv.MORPH_CLOSE, kernel)

    total_area = float(h * w)
    border_bool = border_ring_mask > 0
    interior_bool = interior_mask > 0

    n_labels, labels, stats, _ = cv.connectedComponentsWithStats(raw_motion, connectivity=8)

    ball_motion_mask = np.zeros((h, w), dtype=np.uint8)
    active_blob_count = 0
    ball_pixel_count = 0
    border_rejected_pixels = 0

    for comp_id in range(1, n_labels):
        area = int(stats[comp_id, cv.CC_STAT_AREA])
        if area <= 0:
            continue
        x = int(stats[comp_id, cv.CC_STAT_LEFT])
        y = int(stats[comp_id, cv.CC_STAT_TOP])
        bw = int(stats[comp_id, cv.CC_STAT_WIDTH])
        bh = int(stats[comp_id, cv.CC_STAT_HEIGHT])

        comp_roi = labels[y : y + bh, x : x + bw] == comp_id

        # Explicitly discard any component touching the eroded rail/border ring.
        if bool(np.any(border_bool[y : y + bh, x : x + bw] & comp_roi)):
            border_rejected_pixels += area
            continue

        # Must lie in the interior playing surface.
        if not bool(np.any(interior_bool[y : y + bh, x : x + bw] & comp_roi)):
            continue

        area_frac = area / total_area
        if area_frac < min_area_frac or area_frac > max_area_frac:
            continue

        aspect_ratio = float(max(bw, bh)) / float(max(1, min(bw, bh)))
        if aspect_ratio > max_aspect_ratio:
            continue

        fill_ratio = float(area) / float(max(1, bw * bh))
        if fill_ratio < 0.20:
            continue

        ball_motion_mask[y : y + bh, x : x + bw][comp_roi] = 255
        active_blob_count += 1
        ball_pixel_count += area

    if ball_pixel_count > 0:
        motion_energy = float(
            np.sum(combined_diff[ball_motion_mask > 0], dtype=np.float64)
            / (255.0 * total_area)
        )
    else:
        motion_energy = 0.0

    return {
        "motion_energy": motion_energy,
        "active_blob_count": int(active_blob_count),
        "ball_pixel_count": int(ball_pixel_count),
        "border_rejected_area_frac": float(border_rejected_pixels / total_area),
        "ball_motion_mask": ball_motion_mask,
    }


def _extract_interior_ball_non_cloth_mask(
    cloth_mask: np.ndarray,
    interior_mask: np.ndarray,
    border_ring_mask: np.ndarray,
    min_blob_px: int = 40,
) -> tuple[np.ndarray, int]:
    """Return ``(interior_ball_mask_u8, pixel_count)`` of border-disconnected interior blobs.

    Runs ``cv2.connectedComponentsWithStats`` on ``~cloth_mask`` across the full
    canonical table, discards any component touching ``border_ring_mask``
    (eliminating leaning player torso/arm/cue/bridge occlusions) and tiny
    speckle below ``min_blob_px``, and returns the binary ``0/255`` mask and
    total pixel area of the remaining interior ball/cluster blobs.
    """
    cv = _require_cv2()
    h, w = cloth_mask.shape[:2]
    non_cloth = (cloth_mask == 0).astype(np.uint8)
    n_labels, labels, stats, _ = cv.connectedComponentsWithStats(non_cloth, connectivity=8)
    if n_labels <= 1:
        return np.zeros((h, w), dtype=np.uint8), 0

    keep = np.ones(n_labels, dtype=bool)
    keep[0] = False  # Background (cloth).

    border_labels = np.unique(labels[border_ring_mask > 0])
    keep[border_labels] = False

    areas = stats[:, cv.CC_STAT_AREA]
    keep &= areas >= int(min_blob_px)
    if not np.any(keep):
        return np.zeros((h, w), dtype=np.uint8), 0

    interior_labels = np.unique(labels[interior_mask > 0])
    in_interior = np.zeros(n_labels, dtype=bool)
    in_interior[interior_labels] = True
    keep &= in_interior

    if not np.any(keep):
        return np.zeros((h, w), dtype=np.uint8), 0

    mask_u8 = (keep[labels]).astype(np.uint8) * 255
    return mask_u8, int(np.sum(areas[keep], dtype=np.int64))


def _count_interior_ball_non_cloth_px(
    cloth_mask: np.ndarray,
    interior_mask: np.ndarray,
    border_ring_mask: np.ndarray,
    min_blob_px: int = 40,
) -> int:
    """Count non-cloth pixels belonging only to border-disconnected interior blobs."""
    _, pixel_count = _extract_interior_ball_non_cloth_mask(
        cloth_mask,
        interior_mask,
        border_ring_mask,
        min_blob_px=min_blob_px,
    )
    return pixel_count


# ---------------------------------------------------------------------------
# 4. Visual-First, SNR-Gated 2-8 kHz Impulsive Spectral Flux Audio Snapping
# ---------------------------------------------------------------------------


def load_mono_wav(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file as mono ``float32`` normalized to ``[-1.0, 1.0]``."""
    sr, data = wavfile.read(str(wav_path))
    arr = np.asarray(data)

    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.uint8:
            samples = (arr.astype(np.float32) - 128.0) / 128.0
        else:
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), info.max))
            samples = arr.astype(np.float32) / scale
    else:
        samples = arr.astype(np.float32)

    if samples.ndim > 1:
        samples = np.mean(samples, axis=1, dtype=np.float32)

    samples = np.clip(samples, -1.0, 1.0).astype(np.float32, copy=False)
    return samples, int(sr)


def compute_impulsive_spectral_flux(
    samples: np.ndarray,
    sr: int = 16000,
    fmin_hz: float = 2000.0,
    fmax_hz: float = 8000.0,
    n_fft: int = 512,
    hop_length: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute positive half-wave-rectified 2-8 kHz power spectral flux.

    Returns ``(flux, times_sec)`` where ``flux`` is the mean positive frame-to-frame
    STFT power increase (``|Z|^2``) inside ``[fmin_hz, min(fmax_hz, sr/2)]``.
    Because ``flux`` is in power units, SNR in dB is ``10 * log10(flux / floor)``.
    """
    sig = np.asarray(samples, dtype=np.float32)
    if sig.ndim > 1:
        sig = np.mean(sig, axis=1, dtype=np.float32)
    sig = sig.reshape(-1)
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    if n_fft < 16 or hop_length <= 0 or hop_length > n_fft:
        raise ValueError(f"Invalid STFT parameters: n_fft={n_fft}, hop_length={hop_length}")
    if sig.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    eff_nperseg = min(int(n_fft), int(sig.size))
    eff_hop = min(int(hop_length), eff_nperseg)
    noverlap = eff_nperseg - eff_hop

    freqs, times, zxx = stft(
        sig,
        fs=float(sr),
        window="hann",
        nperseg=eff_nperseg,
        noverlap=noverlap,
        nfft=int(n_fft),
        boundary="zeros",
        padded=True,
    )

    nyquist = 0.5 * float(sr)
    lo_hz = max(0.0, float(fmin_hz))
    hi_hz = min(nyquist, float(fmax_hz))
    band_mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not np.any(band_mask):
        band_mask = freqs >= 0.5 * nyquist

    band_power = (np.abs(zxx[band_mask, :]) ** 2).astype(np.float64)
    if band_power.shape[1] == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    diff = np.diff(band_power, axis=1, prepend=band_power[:, :1])
    flux = np.mean(np.maximum(diff, 0.0), axis=0).astype(np.float64)
    return flux, times.astype(np.float64)


def estimate_rolling_ambient_noise_floor(
    flux: np.ndarray,
    flux_times: np.ndarray,
    still_intervals_sec: Sequence[tuple[float, float]],
    window_sec: float = 30.0,
    percentile: float = 50.0,
    floor_eps: float = 1e-12,
) -> np.ndarray:
    """Estimate a rolling high-frequency ambient noise floor strictly from still frames.

    Parameters
    ----------
    flux, flux_times:
        Power spectral flux array and corresponding timestamps in seconds.
    still_intervals_sec:
        Sequence of ``(start_sec, end_sec)`` intervals known to be visually
        still and ``MAIN_CAM_CLEAR``.
    window_sec:
        Centered rolling window width in seconds (default 30s).
    percentile:
        Percentile of still-frame flux used as the ambient floor (default 50.0).
    floor_eps:
        Positive lower clamp to prevent zero-division in digital silence.
    """
    flux_arr = np.asarray(flux, dtype=np.float64).reshape(-1)
    times_arr = np.asarray(flux_times, dtype=np.float64).reshape(-1)
    if flux_arr.shape != times_arr.shape:
        raise ValueError(f"flux and flux_times shape mismatch: {flux_arr.shape} vs {times_arr.shape}")
    if flux_arr.size == 0:
        return np.array([], dtype=np.float64)

    # Mark flux frames that fall inside visually still intervals.
    is_still = np.zeros(times_arr.size, dtype=bool)
    for start_s, end_s in still_intervals_sec:
        if end_s < start_s:
            continue
        i0 = int(np.searchsorted(times_arr, float(start_s), side="left"))
        i1 = int(np.searchsorted(times_arr, float(end_s), side="right"))
        if i1 > i0:
            is_still[i0:i1] = True

    still_times = times_arr[is_still]
    still_flux = flux_arr[is_still]

    if still_flux.size > 0:
        global_floor = max(float(np.percentile(still_flux, percentile)), floor_eps)
    else:
        global_floor = max(float(np.percentile(flux_arr, percentile)), floor_eps)

    if still_flux.size < 5 or window_sec <= 0.0:
        return np.full(flux_arr.shape, global_floor, dtype=np.float64)

    half_w = 0.5 * float(window_sec)

    # Exact evaluation on small arrays; 0.5s grid + linear interpolation on long tracks.
    if times_arr.size <= 600:
        eval_times = times_arr
    else:
        step = min(0.5, max(0.1, float(window_sec) / 20.0))
        eval_times = np.arange(times_arr[0], times_arr[-1] + step, step, dtype=np.float64)
        if eval_times[-1] < times_arr[-1]:
            eval_times = np.append(eval_times, times_arr[-1])

    eval_floor = np.empty(eval_times.size, dtype=np.float64)
    left_idx = np.searchsorted(still_times, eval_times - half_w, side="left")
    right_idx = np.searchsorted(still_times, eval_times + half_w, side="right")

    for k in range(eval_times.size):
        lo = int(left_idx[k])
        hi = int(right_idx[k])
        if hi - lo >= 5:
            eval_floor[k] = max(float(np.percentile(still_flux[lo:hi], percentile)), floor_eps)
        else:
            eval_floor[k] = global_floor

    if eval_times is times_arr:
        return eval_floor
    return np.interp(times_arr, eval_times, eval_floor).astype(np.float64)


def snap_strike_to_audio(
    t_visual_onset: float,
    flux: np.ndarray | None,
    flux_times: np.ndarray | None,
    ambient_floor: np.ndarray | None,
    window_sec: tuple[float, float] = (-0.35, 0.15),
    snr_threshold_db: float = 6.0,
    floor_eps: float = 1e-12,
) -> dict[str, Any]:
    """Refine a visually detected shot onset with an SNR-gated audio transient.

    Visual onset is always primary. Searches strictly within
    ``[t_visual_onset + window_sec[0], t_visual_onset + window_sec[1]]``
    (default ``[-0.35s, +0.15s]``) and computes power SNR in dB via
    ``10 * log10(peak_power_flux / ambient_power_floor)``. Snaps ``t_strike``
    only when ``audio_snr_db > snr_threshold_db`` (default ``6.0 dB``).
    """
    t_vis = float(t_visual_onset)
    if flux is None or flux_times is None:
        return {
            "t_strike": t_vis,
            "timing_source": "visual_only",
            "audio_snr_db": float("nan"),
            "audio_peak_time": float("nan"),
            "audio_offset_sec": 0.0,
            "snapped": False,
        }

    flux_arr = np.asarray(flux, dtype=np.float64).reshape(-1)
    times_arr = np.asarray(flux_times, dtype=np.float64).reshape(-1)
    if flux_arr.size == 0 or times_arr.size == 0 or flux_arr.shape != times_arr.shape:
        return {
            "t_strike": t_vis,
            "timing_source": "visual_only",
            "audio_snr_db": float("nan"),
            "audio_peak_time": float("nan"),
            "audio_offset_sec": 0.0,
            "snapped": False,
        }

    t_lo = t_vis + float(window_sec[0])
    t_hi = t_vis + float(window_sec[1])
    i0 = int(np.searchsorted(times_arr, t_lo, side="left"))
    i1 = int(np.searchsorted(times_arr, t_hi, side="right"))

    if i1 <= i0:
        return {
            "t_strike": t_vis,
            "timing_source": "visual_only",
            "audio_snr_db": float("nan"),
            "audio_peak_time": float("nan"),
            "audio_offset_sec": 0.0,
            "snapped": False,
        }

    local_flux = flux_arr[i0:i1]
    if ambient_floor is not None:
        floor_arr = np.asarray(ambient_floor, dtype=np.float64).reshape(-1)
        if floor_arr.shape != flux_arr.shape:
            raise ValueError(
                f"ambient_floor shape {floor_arr.shape} must match flux shape {flux_arr.shape}"
            )
        local_floor = np.maximum(floor_arr[i0:i1], floor_eps)
    else:
        fallback = max(float(np.median(flux_arr)), floor_eps)
        local_floor = np.full(local_flux.shape, fallback, dtype=np.float64)

    snr_db = 10.0 * np.log10(np.maximum(local_flux, floor_eps) / local_floor)
    best_rel = int(np.argmax(snr_db))
    peak_snr_db = float(snr_db[best_rel])
    peak_time = float(times_arr[i0 + best_rel])

    if np.isfinite(peak_snr_db) and peak_snr_db > float(snr_threshold_db):
        return {
            "t_strike": peak_time,
            "timing_source": "visual_audio_snap",
            "audio_snr_db": peak_snr_db,
            "audio_peak_time": peak_time,
            "audio_offset_sec": float(peak_time - t_vis),
            "snapped": True,
        }

    return {
        "t_strike": t_vis,
        "timing_source": "visual_only",
        "audio_snr_db": peak_snr_db,
        "audio_peak_time": peak_time,
        "audio_offset_sec": 0.0,
        "snapped": False,
    }


# ---------------------------------------------------------------------------
# 5. Shot Event Extraction, Censoring Flags & Idempotent Chunk Checkpointing
# ---------------------------------------------------------------------------


@dataclass
class ShotDetectorConfig:
    """State-machine parameters for converting a frame motion trace into shots."""

    motion_onset_thresh: float = 0.00035
    motion_still_thresh: float = 0.00012
    min_onset_frames: int = 2
    min_onset_blobs: int = 1
    min_still_sec: float = 0.60
    min_shot_duration_sec: float = 0.12
    min_shot_gap_sec: float = 1.0
    audio_window_sec: tuple[float, float] = (-0.35, 0.15)
    audio_snr_threshold_db: float = 6.0
    rolling_floor_window_sec: float = 30.0
    rolling_floor_percentile: float = 50.0
    typical_ball_area_px: float = 900.0
    ball_area_window_sec: float = 0.60
    ball_pot_drop_frac: float = 0.55
    max_plausible_delta_px: float = 4000.0
    post_transition_cooldown_sec: float = 0.60
    min_static_ball_disp_px: float = 350.0
    min_static_ball_disp_hard_px: float = 180.0
    post_cut_return_max_sec: float = 12.0


def extract_still_intervals(
    frame_df: pd.DataFrame,
    motion_still_thresh: float = 0.00012,
    min_still_sec: float = 0.50,
) -> list[tuple[float, float]]:
    """Return contiguous ``(start_sec, end_sec)`` intervals of clear, still table frames."""
    if frame_df.empty:
        return []

    df = frame_df.sort_values("t_sec", kind="mergesort")
    t_arr = df["t_sec"].to_numpy(dtype=np.float64)
    states = df["camera_state"].astype(str).to_numpy()
    is_main = df["is_main_cam"].to_numpy(dtype=bool) & (states == CameraState.MAIN_CAM_CLEAR.value)
    energy = df["motion_energy"].to_numpy(dtype=np.float64)

    still_mask = is_main & np.isfinite(energy) & (energy <= float(motion_still_thresh))
    intervals: list[tuple[float, float]] = []
    start_idx: int | None = None

    for i, flag in enumerate(still_mask):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            t0 = float(t_arr[start_idx])
            t1 = float(t_arr[i - 1])
            if (t1 - t0) >= float(min_still_sec):
                intervals.append((t0, t1))
            start_idx = None

    if start_idx is not None:
        t0 = float(t_arr[start_idx])
        t1 = float(t_arr[-1])
        if (t1 - t0) >= float(min_still_sec):
            intervals.append((t0, t1))

    return intervals


def _empty_shots_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(SHOT_COLUMNS))


def _empty_frames_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(FRAME_TRACE_COLUMNS))


def detect_shots_from_motion_trace(
    frame_df: pd.DataFrame,
    flux: np.ndarray | None = None,
    flux_times: np.ndarray | None = None,
    ambient_floor: np.ndarray | None = None,
    match_id: str = "",
    chunk_id: int = 0,
    source_offset_sec: float = 0.0,
    youtube_id: str = "",
    config: ShotDetectorConfig | None = None,
) -> pd.DataFrame:
    """Extract shot timing events and censoring flags from a per-frame motion trace.

    Censoring invariant:
        Sets ``timing_censored = True`` and ``shot_pace_sec = np.nan`` whenever
        any ``NON_MAIN_CAM`` or ``OCCLUDED`` frame occurs during the pre-shot
        rest window ``[t_rest, t_strike]`` or at strike, or when no clean
        ``t_rest`` could be established before the shot.
    """
    cfg = config or ShotDetectorConfig()
    if frame_df.empty:
        return _empty_shots_df()

    df = frame_df.sort_values("t_sec", kind="mergesort").reset_index(drop=True)
    t_arr = df["t_sec"].to_numpy(dtype=np.float64)
    states = df["camera_state"].astype(str).to_numpy()
    is_main = df["is_main_cam"].to_numpy(dtype=bool) & (states == CameraState.MAIN_CAM_CLEAR.value)
    energy_arr = df["motion_energy"].to_numpy(dtype=np.float64)
    blobs_arr = df["active_blob_count"].to_numpy(dtype=np.int64)
    has_non_cloth = "interior_non_cloth_px" in df.columns
    non_cloth_arr = (
        pd.to_numeric(df["interior_non_cloth_px"], errors="coerce").to_numpy(dtype=np.float64)
        if has_non_cloth
        else None
    )

    eff_floor = ambient_floor
    if flux is not None and flux_times is not None and eff_floor is None:
        still_intervals = extract_still_intervals(
            df,
            motion_still_thresh=cfg.motion_still_thresh,
            min_still_sec=cfg.min_still_sec,
        )
        eff_floor = estimate_rolling_ambient_noise_floor(
            flux,
            flux_times,
            still_intervals,
            window_sec=cfg.rolling_floor_window_sec,
            percentile=cfg.rolling_floor_percentile,
        )

    shots: list[dict[str, Any]] = []

    in_motion = False
    t_rest: float | None = None
    rest_had_disruption = False
    last_non_clear_t: float | None = None
    onset_run = 0
    onset_start_t: float | None = None
    onset_start_state: str = CameraState.MAIN_CAM_CLEAR.value
    onset_peak_energy: float = 0.0
    onset_peak_blobs: int = 0

    # Active shot accumulators.
    cur_t_rest: float | None = None
    cur_t_vis: float = 0.0
    cur_strike_state: str = CameraState.MAIN_CAM_CLEAR.value
    cur_pre_censored: bool = False
    cur_peak_energy: float = 0.0
    cur_peak_blobs: int = 0
    cur_still_start_t: float | None = None
    cur_settle_uncertain: bool = False

    def _window_has_non_clear(t0: float, t1: float) -> bool:
        lo = int(np.searchsorted(t_arr, min(t0, t1), side="left"))
        hi = int(np.searchsorted(t_arr, max(t0, t1), side="right"))
        if hi <= lo:
            return False
        return bool(np.any(~is_main[lo:hi]))

    def _compute_pot_area_diagnostics(
        t_rest_val: float | None,
        t_vis: float,
        t_settle_val: float,
        settle_uncertain: bool,
        strike_state: str,
    ) -> tuple[float, float, float, float]:
        """Compute rest/settle interior non-cloth pixel medians and conservative pot estimate."""
        if not has_non_cloth or non_cloth_arr is None:
            return float("nan"), float("nan"), float("nan"), float("nan")

        win = max(0.05, float(cfg.ball_area_window_sec))

        # Primary rest window: [max(t_rest, t_visual_onset - 2.5), t_visual_onset - 0.35],
        # avoiding late cue/bridge lean-in right before strike; fallback to [t_vis - 0.6, t_vis).
        rest_start = t_vis - 2.5
        if t_rest_val is not None and np.isfinite(t_rest_val):
            rest_start = max(float(t_rest_val), rest_start)
        rest_end = t_vis - 0.35

        r_vals = np.array([], dtype=np.float64)
        if rest_end > rest_start:
            r_lo = int(np.searchsorted(t_arr, rest_start, side="left"))
            r_hi = int(np.searchsorted(t_arr, rest_end, side="right"))
            if r_hi > r_lo:
                r_clear = is_main[r_lo:r_hi]
                r_vals = non_cloth_arr[r_lo:r_hi][r_clear]
                r_vals = r_vals[np.isfinite(r_vals)]

        if r_vals.size == 0:
            fb_lo = int(np.searchsorted(t_arr, t_vis - win, side="left"))
            fb_hi = int(np.searchsorted(t_arr, t_vis, side="left"))
            if fb_hi > fb_lo:
                fb_clear = is_main[fb_lo:fb_hi]
                r_vals = non_cloth_arr[fb_lo:fb_hi][fb_clear]
                r_vals = r_vals[np.isfinite(r_vals)]

        rest_clear_ok = r_vals.size > 0
        area_rest = float(np.median(r_vals)) if rest_clear_ok else float("nan")

        # Settle window: first ~0.6s of clear frames starting at t_settle.
        s_lo = int(np.searchsorted(t_arr, t_settle_val, side="left"))
        s_hi = int(np.searchsorted(t_arr, t_settle_val + win, side="right"))
        if s_hi > s_lo:
            s_clear = is_main[s_lo:s_hi]
            s_vals = non_cloth_arr[s_lo:s_hi][s_clear]
            s_vals = s_vals[np.isfinite(s_vals)]
            settle_clear_ok = bool(np.all(s_clear)) and s_vals.size > 0
            area_settle = float(np.median(s_vals)) if s_vals.size > 0 else float("nan")
        else:
            settle_clear_ok = False
            area_settle = float("nan")

        if np.isfinite(area_rest) and np.isfinite(area_settle):
            delta = float(area_settle - area_rest)
        else:
            delta = float("nan")

        both_clear = (
            rest_clear_ok
            and settle_clear_ok
            and (not settle_uncertain)
            and (strike_state == CameraState.MAIN_CAM_CLEAR.value)
            and np.isfinite(delta)
            and cfg.typical_ball_area_px > 0.0
        )
        if not both_clear:
            est_potted = float("nan")
        elif abs(delta) > float(cfg.max_plausible_delta_px):
            # Implausibly large jump indicates occlusion or lighting shift, not real pots.
            est_potted = float("nan")
        elif delta <= -(float(cfg.typical_ball_area_px) * float(cfg.ball_pot_drop_frac)):
            raw_est = int(round(-delta / float(cfg.typical_ball_area_px)))
            est_potted = float(min(6, max(0, raw_est)))
        else:
            est_potted = 0.0

        return area_rest, area_settle, delta, est_potted

    def _emit_or_merge_shot(t_settle: float) -> None:
        nonlocal shots
        duration = t_settle - cur_t_vis
        if duration < cfg.min_shot_duration_sec and cur_peak_energy < (1.5 * cfg.motion_onset_thresh):
            return

        snap = snap_strike_to_audio(
            t_visual_onset=cur_t_vis,
            flux=flux,
            flux_times=flux_times,
            ambient_floor=eff_floor,
            window_sec=cfg.audio_window_sec,
            snr_threshold_db=cfg.audio_snr_threshold_db,
        )
        t_strike = float(snap["t_strike"])
        t_settle = max(float(t_settle), float(t_strike))

        # Enforce censoring if any NON_MAIN_CAM / OCCLUDED frame occurred in [t_rest, t_strike]
        # or if t_rest was never observed cleanly before strike.
        censored = bool(
            cur_pre_censored
            or cur_t_rest is None
            or cur_strike_state != CameraState.MAIN_CAM_CLEAR.value
        )
        if not censored and cur_t_rest is not None:
            if _window_has_non_clear(cur_t_rest, max(t_strike, cur_t_vis)):
                censored = True

        if censored or cur_t_rest is None:
            shot_pace_sec = float("nan")
            censored = True
        else:
            pace = float(t_strike - cur_t_rest)
            if pace < 0.0:
                shot_pace_sec = float("nan")
                censored = True
            else:
                shot_pace_sec = pace

        # Merge closely spaced double-triggers within min_shot_gap_sec.
        if shots and (t_strike - float(shots[-1]["t_strike"])) < cfg.min_shot_gap_sec:
            prev = shots[-1]
            new_settle = max(float(prev["t_settle"]), float(t_settle))
            prev["t_settle"] = new_settle
            prev["peak_motion_energy"] = max(float(prev["peak_motion_energy"]), float(cur_peak_energy))
            prev["active_blob_count"] = max(int(prev["active_blob_count"]), int(cur_peak_blobs))
            a_rest, a_settle, b_delta, est_pot = _compute_pot_area_diagnostics(
                prev.get("t_rest"),
                float(prev["t_visual_onset"]),
                new_settle,
                cur_settle_uncertain,
                str(prev["camera_state_at_strike"]),
            )
            prev["non_cloth_area_rest"] = a_rest
            prev["non_cloth_area_settle"] = a_settle
            prev["ball_area_delta"] = b_delta
            prev["estimated_balls_potted"] = est_pot
            return

        area_rest, area_settle, ball_delta, est_potted = _compute_pot_area_diagnostics(
            cur_t_rest,
            cur_t_vis,
            t_settle,
            cur_settle_uncertain,
            cur_strike_state,
        )

        yt_t = float(source_offset_sec) + t_strike
        shots.append(
            {
                "shot_id": "",
                "match_id": str(match_id),
                "chunk_id": int(chunk_id),
                "t_rest": float(cur_t_rest) if cur_t_rest is not None else float("nan"),
                "t_visual_onset": float(cur_t_vis),
                "t_strike": t_strike,
                "t_settle": float(t_settle),
                "shot_pace_sec": shot_pace_sec,
                "timing_source": str(snap["timing_source"]),
                "audio_snr_db": float(snap["audio_snr_db"]),
                "timing_censored": bool(censored),
                "camera_state_at_strike": str(cur_strike_state),
                "peak_motion_energy": float(cur_peak_energy),
                "active_blob_count": int(cur_peak_blobs),
                "youtube_t_sec": yt_t,
                "youtube_url": _build_youtube_url(youtube_id, yt_t),
                "non_cloth_area_rest": area_rest,
                "non_cloth_area_settle": area_settle,
                "ball_area_delta": ball_delta,
                "estimated_balls_potted": est_potted,
                "static_ball_disp_px": float("nan"),
            }
        )

    for i in range(len(df)):
        t_cur = float(t_arr[i])
        clear = bool(is_main[i])
        energy = float(energy_arr[i])
        blobs = int(blobs_arr[i])
        cam_state = str(states[i])

        if not in_motion:
            if not clear:
                rest_had_disruption = True
                last_non_clear_t = t_cur
                onset_run = 0
                onset_start_t = None
                onset_peak_energy = 0.0
                onset_peak_blobs = 0
                continue

            # Establish initial clean rest timestamp when still on main cam.
            if t_rest is None and energy <= cfg.motion_still_thresh:
                t_rest = t_cur

            # Suppress residual motion triggers immediately after a camera cut or occlusion.
            in_cooldown = (
                last_non_clear_t is not None
                and (t_cur - last_non_clear_t) < float(cfg.post_transition_cooldown_sec)
            )
            if in_cooldown:
                onset_run = 0
                onset_start_t = None
                onset_peak_energy = 0.0
                onset_peak_blobs = 0
                continue

            if energy >= cfg.motion_onset_thresh and blobs >= cfg.min_onset_blobs:
                if onset_run == 0:
                    onset_start_t = t_cur
                    onset_start_state = cam_state
                    onset_peak_energy = energy
                    onset_peak_blobs = blobs
                else:
                    onset_peak_energy = max(onset_peak_energy, energy)
                    onset_peak_blobs = max(onset_peak_blobs, blobs)
                onset_run += 1
                if onset_run >= max(1, cfg.min_onset_frames):
                    in_motion = True
                    cur_t_rest = t_rest
                    cur_t_vis = float(onset_start_t if onset_start_t is not None else t_cur)
                    cur_strike_state = onset_start_state
                    cur_pre_censored = bool(rest_had_disruption or t_rest is None)
                    cur_peak_energy = onset_peak_energy
                    cur_peak_blobs = onset_peak_blobs
                    cur_still_start_t = None
                    cur_settle_uncertain = False
                    onset_run = 0
                    onset_start_t = None
                    onset_peak_energy = 0.0
                    onset_peak_blobs = 0
            else:
                onset_run = 0
                onset_start_t = None
                onset_peak_energy = 0.0
                onset_peak_blobs = 0
        else:
            if not clear:
                # Pause settling during cut/occlusion; if balls already stopped during the
                # outage, the next shot's t_rest is left-censored and flagged accordingly.
                last_non_clear_t = t_cur
                cur_still_start_t = None
                cur_settle_uncertain = True
                continue

            cur_peak_energy = max(cur_peak_energy, energy)
            cur_peak_blobs = max(cur_peak_blobs, blobs)

            if energy <= cfg.motion_still_thresh:
                if cur_still_start_t is None:
                    cur_still_start_t = t_cur
                if (t_cur - cur_still_start_t) >= cfg.min_still_sec:
                    t_settle = float(cur_still_start_t)
                    _emit_or_merge_shot(t_settle)
                    in_motion = False
                    t_rest = t_settle
                    rest_had_disruption = cur_settle_uncertain
                    cur_still_start_t = None
                    cur_settle_uncertain = False
            else:
                cur_still_start_t = None
                cur_settle_uncertain = False

    # Finalize any shot still settling at the end of the trace.
    if in_motion:
        t_settle = float(cur_still_start_t if cur_still_start_t is not None else t_arr[-1])
        _emit_or_merge_shot(t_settle)

    if not shots:
        return _empty_shots_df()

    prefix = f"{match_id}_c{int(chunk_id):04d}_s" if match_id else f"c{int(chunk_id):04d}_s"
    for idx, row in enumerate(shots, start=1):
        row["shot_id"] = f"{prefix}{idx:04d}"

    return pd.DataFrame(shots, columns=list(SHOT_COLUMNS))


def merge_chunk_shot_tables(
    chunk_dfs: Sequence[pd.DataFrame],
    match_id: str = "",
    dedup_tol_sec: float = 1.0,
) -> pd.DataFrame:
    """Merge per-chunk shot tables, deduplicating boundary-overlap triggers."""
    non_empty = [df for df in chunk_dfs if df is not None and not df.empty]
    if not non_empty:
        return _empty_shots_df()

    combined = pd.concat(non_empty, ignore_index=True)
    combined = combined.sort_values(["t_strike", "chunk_id"], kind="mergesort").reset_index(drop=True)

    kept_rows: list[dict[str, Any]] = []
    for row in combined.to_dict(orient="records"):
        if kept_rows and abs(float(row["t_strike"]) - float(kept_rows[-1]["t_strike"])) <= dedup_tol_sec:
            prev = kept_rows[-1]
            # Prefer uncensored shot, then audio-snapped / higher SNR, then earlier chunk.
            prev_score = (
                0 if bool(prev["timing_censored"]) else 1,
                1 if str(prev["timing_source"]) == "visual_audio_snap" else 0,
                float(prev["audio_snr_db"]) if np.isfinite(prev["audio_snr_db"]) else -1e9,
            )
            cur_score = (
                0 if bool(row["timing_censored"]) else 1,
                1 if str(row["timing_source"]) == "visual_audio_snap" else 0,
                float(row["audio_snr_db"]) if np.isfinite(row["audio_snr_db"]) else -1e9,
            )
            def _is_finite_num(val: Any) -> bool:
                try:
                    return bool(val is not None and np.isfinite(float(val)))
                except (TypeError, ValueError):
                    return False

            if cur_score > prev_score:
                winner, loser = row, prev
            else:
                winner, loser = prev, row

            winner["t_settle"] = max(float(winner["t_settle"]), float(loser["t_settle"]))
            winner["peak_motion_energy"] = max(
                float(winner["peak_motion_energy"]), float(loser["peak_motion_energy"])
            )
            winner["active_blob_count"] = max(
                int(winner["active_blob_count"]), int(loser["active_blob_count"])
            )
            # If the winning chunk lacked pot-area or static-displacement diagnostics
            # (e.g., cut off before settle), adopt the overlapping chunk's valid values.
            if not _is_finite_num(winner.get("estimated_balls_potted")) and _is_finite_num(
                loser.get("estimated_balls_potted")
            ):
                for col in (
                    "non_cloth_area_rest",
                    "non_cloth_area_settle",
                    "ball_area_delta",
                    "estimated_balls_potted",
                ):
                    if col in loser:
                        winner[col] = loser[col]
            if not _is_finite_num(winner.get("static_ball_disp_px")) and _is_finite_num(
                loser.get("static_ball_disp_px")
            ):
                winner["static_ball_disp_px"] = loser["static_ball_disp_px"]
            kept_rows[-1] = winner
        else:
            kept_rows.append(row)

    prefix = f"{match_id}_s" if match_id else "s"
    for idx, row in enumerate(kept_rows, start=1):
        row["shot_id"] = f"{prefix}{idx:04d}"

    return pd.DataFrame(kept_rows, columns=list(SHOT_COLUMNS))


def _write_table_atomic(df: pd.DataFrame, path: Path, fmt: str) -> Path:
    tmp_path = path.with_name(f".{path.name}.tmp")
    if fmt == "parquet":
        df.to_parquet(tmp_path, index=False)
    elif fmt == "csv":
        df.to_csv(tmp_path, index=False)
    else:
        raise ValueError(f"Unsupported checkpoint format: {fmt!r}")
    os.replace(tmp_path, path)
    return path


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _resolve_checkpoint_format(requested: str) -> str:
    fmt = requested.lower().strip()
    if fmt not in ("parquet", "csv"):
        raise ValueError(f"checkpoint_format must be 'parquet' or 'csv', got {requested!r}")
    if fmt == "parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            try:
                import fastparquet  # noqa: F401
            except ImportError:
                warnings.warn(
                    "Neither pyarrow nor fastparquet is installed; falling back to CSV checkpoints.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return "csv"
    return fmt


def _apply_static_ball_displacement_gate(
    shots_df: pd.DataFrame,
    clear_mask_times: Sequence[float],
    clear_packed_masks: Sequence[np.ndarray],
    config: ShotDetectorConfig | None = None,
    scale_px: float = 16.0,
    match_id: str = "",
    chunk_id: int = 0,
) -> pd.DataFrame:
    """Annotate ``static_ball_disp_px`` and drop no-ball-moved false triggers.

    Compares the majority pre-shot interior ball bitmask against the majority
    post-settle bitmask. Never drops candidates when either clear window lacks
    a mask (e.g., camera cut or occlusion), leaving ``static_ball_disp_px = NaN``.
    """
    if shots_df.empty:
        return _empty_shots_df()

    cfg = config or ShotDetectorConfig()
    if not clear_mask_times or not clear_packed_masks:
        out = shots_df.copy()
        if "static_ball_disp_px" not in out.columns:
            out["static_ball_disp_px"] = float("nan")
        return out.reindex(columns=list(SHOT_COLUMNS))

    mask_times = np.asarray(clear_mask_times, dtype=np.float64)
    win = max(0.05, float(cfg.ball_area_window_sec))

    def _majority_mask(t0: float, t1: float, inclusive_right: bool = True) -> np.ndarray | None:
        i0 = int(np.searchsorted(mask_times, t0, side="left"))
        i1 = int(np.searchsorted(mask_times, t1, side="right" if inclusive_right else "left"))
        if i1 <= i0:
            return None
        packed_slice = np.stack(clear_packed_masks[i0:i1], axis=0)
        unpacked = np.unpackbits(packed_slice, axis=1)
        return (np.sum(unpacked, axis=0) * 2) >= unpacked.shape[0]

    rows = shots_df.to_dict(orient="records")
    kept_rows: list[dict[str, Any]] = []
    carried_t_rest: Any = None
    carried_censored: bool = False
    for idx, row in enumerate(rows):
        t_vis = float(row["t_visual_onset"])
        t_settle = float(row["t_settle"])
        t_rest = row.get("t_rest")

        rest_start = t_vis - 2.5
        if t_rest is not None:
            try:
                t_rest_f = float(t_rest)
                if np.isfinite(t_rest_f):
                    rest_start = max(t_rest_f, rest_start)
            except (TypeError, ValueError):
                pass
        rest_end = t_vis - 0.35

        pre_mask = (
            _majority_mask(rest_start, rest_end, inclusive_right=True)
            if rest_end > rest_start
            else None
        )
        if pre_mask is None:
            pre_mask = _majority_mask(t_vis - win, t_vis, inclusive_right=False)

        post_mask = _majority_mask(t_settle, t_settle + win, inclusive_right=True)
        if post_mask is None and float(cfg.post_cut_return_max_sec) > 0.0:
            upper_bound = t_settle + float(cfg.post_cut_return_max_sec)
            if idx + 1 < len(rows):
                next_t_vis = float(rows[idx + 1]["t_visual_onset"])
                upper_bound = min(upper_bound, next_t_vis - 0.35)
            if upper_bound > t_settle:
                i_ret = int(np.searchsorted(mask_times, t_settle, side="right"))
                if i_ret < mask_times.size and float(mask_times[i_ret]) <= upper_bound:
                    t_ret = float(mask_times[i_ret])
                    ret_end = min(t_ret + 0.60, upper_bound)
                    post_mask = _majority_mask(t_ret, ret_end, inclusive_right=True)

        if pre_mask is not None and post_mask is not None:
            disp_px = float(np.count_nonzero(pre_mask ^ post_mask) * float(scale_px))
            row["static_ball_disp_px"] = disp_px
            timing_src = str(row.get("timing_source", "visual_only"))
            drop_shot = (disp_px < float(cfg.min_static_ball_disp_hard_px)) or (
                disp_px < float(cfg.min_static_ball_disp_px) and timing_src == "visual_only"
            )
            if drop_shot:
                if carried_t_rest is None:
                    carried_t_rest = row.get("t_rest", float("nan"))
                carried_censored = carried_censored or bool(row.get("timing_censored", False))
                continue
        else:
            row["static_ball_disp_px"] = float("nan")

        # If an immediately preceding false trigger was dropped, restore the earlier
        # true t_rest onto this real shot so shot_pace_sec is not truncated.
        if carried_t_rest is not None:
            row["t_rest"] = carried_t_rest
            merged_censored = bool(carried_censored or row.get("timing_censored", False))
            try:
                c_rest_f = float(carried_t_rest)
                rest_finite = bool(np.isfinite(c_rest_f))
            except (TypeError, ValueError):
                c_rest_f = float("nan")
                rest_finite = False
            if merged_censored or not rest_finite:
                row["timing_censored"] = True
                row["shot_pace_sec"] = float("nan")
            else:
                pace = float(row["t_strike"]) - c_rest_f
                if pace < 0.0:
                    row["timing_censored"] = True
                    row["shot_pace_sec"] = float("nan")
                else:
                    row["timing_censored"] = False
                    row["shot_pace_sec"] = pace
            carried_t_rest = None
            carried_censored = False

        kept_rows.append(row)

    if not kept_rows:
        return _empty_shots_df()

    prefix = f"{match_id}_c{int(chunk_id):04d}_s" if match_id else f"c{int(chunk_id):04d}_s"
    for idx, row in enumerate(kept_rows, start=1):
        row["shot_id"] = f"{prefix}{idx:04d}"

    return pd.DataFrame(kept_rows, columns=list(SHOT_COLUMNS))


def process_video_chunk(
    video_path: str | Path,
    corners_px: Sequence[Sequence[float]] | np.ndarray,
    ref_frame_bgr: np.ndarray,
    chunk_id: int,
    start_sec: float,
    end_sec: float,
    match_id: str = "",
    wav_path: str | Path | None = None,
    audio_samples: np.ndarray | None = None,
    audio_sr: int | None = None,
    cloth_hsv_range: dict[str, Any] | None = None,
    source_offset_sec: float = 0.0,
    youtube_id: str = "",
    sample_fps: float | None = None,
    gate_config: MainCamGateConfig | None = None,
    shot_config: ShotDetectorConfig | None = None,
    erode_frac: float = 0.05,
    motion_kwargs: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process a single bounded time chunk of a CFR match video into shots and frames.

    Returns ``(shots_df, frame_df)``.
    """
    cv = _require_cv2()
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    try:
        fps = float(cap.get(cv.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 25.0
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

        start_frame = max(0, int(round(max(0.0, float(start_sec)) * fps)))
        end_frame = int(round(max(float(start_sec), float(end_sec)) * fps))
        if total_frames > 0:
            end_frame = min(total_frames, end_frame)

        step = 1
        if sample_fps is not None and sample_fps > 0.0 and sample_fps < fps:
            step = max(1, int(round(fps / float(sample_fps))))

        gate = MainCamGate(
            ref_frame_bgr=ref_frame_bgr,
            corners_px=corners_px,
            cloth_hsv_range=cloth_hsv_range,
            config=gate_config,
        )
        interior_mask, border_ring_mask = build_interior_mask(
            gate.canonical_size, erode_frac=erode_frac
        )
        m_kwargs = dict(motion_kwargs or {})

        cap.set(cv.CAP_PROP_POS_FRAMES, start_frame)
        frame_rows: list[dict[str, Any]] = []
        clear_mask_times: list[float] = []
        clear_packed_masks: list[np.ndarray] = []
        prev_clear_warped: np.ndarray | None = None

        frame_idx = start_frame
        while frame_idx < end_frame:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if (frame_idx - start_frame) % step == 0:
                t_sec = float(frame_idx) / fps
                warped = warp_table_frame(frame_bgr, gate.homography, gate.canonical_size)
                gate_diag = gate.update(frame_bgr, warped_bgr=warped)

                if gate_diag["is_main_cam"]:
                    if gate.last_cloth_mask is not None:
                        ball_mask_u8, interior_non_cloth_px = _extract_interior_ball_non_cloth_mask(
                            gate.last_cloth_mask,
                            interior_mask,
                            border_ring_mask,
                        )
                        small_mask = cv.resize(
                            ball_mask_u8, (160, 80), interpolation=cv.INTER_NEAREST
                        )
                        clear_mask_times.append(t_sec)
                        clear_packed_masks.append(np.packbits((small_mask > 0).reshape(-1)))
                    else:
                        interior_non_cloth_px = 0

                    if prev_clear_warped is not None:
                        motion_diag = extract_interior_ball_motion(
                            prev_clear_warped,
                            warped,
                            interior_mask,
                            border_ring_mask,
                            **m_kwargs,
                        )
                    else:
                        motion_diag = {
                            "motion_energy": 0.0,
                            "active_blob_count": 0,
                            "ball_pixel_count": 0,
                            "border_rejected_area_frac": 0.0,
                        }
                    prev_clear_warped = warped
                else:
                    # Reset previous clear frame across cuts/occlusions to avoid false spikes on return.
                    prev_clear_warped = None
                    interior_non_cloth_px = 0
                    motion_diag = {
                        "motion_energy": 0.0,
                        "active_blob_count": 0,
                        "ball_pixel_count": 0,
                        "border_rejected_area_frac": 0.0,
                    }

                frame_rows.append(
                    {
                        "frame_idx": int(frame_idx),
                        "t_sec": t_sec,
                        "camera_state": gate_diag["state"].value,
                        "is_main_cam": bool(gate_diag["is_main_cam"]),
                        "cloth_ratio": float(gate_diag["cloth_ratio"]),
                        "rail_ssim": float(gate_diag["rail_ssim"]),
                        "outer_anchor_ssim": float(gate_diag["outer_anchor_ssim"]),
                        "frame_cut_delta": float(gate_diag["frame_cut_delta"]),
                        "occluded_frac": float(gate_diag["occluded_frac"]),
                        "motion_energy": float(motion_diag["motion_energy"]),
                        "active_blob_count": int(motion_diag["active_blob_count"]),
                        "ball_pixel_count": int(motion_diag["ball_pixel_count"]),
                        "border_rejected_area_frac": float(
                            motion_diag["border_rejected_area_frac"]
                        ),
                        "interior_non_cloth_px": interior_non_cloth_px,
                    }
                )
            frame_idx += 1
    finally:
        cap.release()

    frame_df = (
        pd.DataFrame(frame_rows, columns=list(FRAME_TRACE_COLUMNS))
        if frame_rows
        else _empty_frames_df()
    )

    # Slice audio strictly to this chunk (+1s padding) for CPU/RAM efficiency.
    flux: np.ndarray | None = None
    flux_times: np.ndarray | None = None
    if audio_samples is None and wav_path is not None and Path(wav_path).exists():
        audio_samples, audio_sr = load_mono_wav(wav_path)

    if audio_samples is not None and audio_sr is not None and audio_sr > 0 and audio_samples.size > 0:
        pad_start = max(0.0, float(start_sec) - 1.0)
        pad_end = float(end_sec) + 1.0
        s0 = max(0, int(round(pad_start * audio_sr)))
        s1 = min(int(audio_samples.size), int(round(pad_end * audio_sr)))
        if s1 > s0:
            chunk_audio = audio_samples[s0:s1]
            flux, rel_times = compute_impulsive_spectral_flux(chunk_audio, sr=int(audio_sr))
            flux_times = rel_times + (float(s0) / float(audio_sr))

    shots_df = detect_shots_from_motion_trace(
        frame_df=frame_df,
        flux=flux,
        flux_times=flux_times,
        ambient_floor=None,
        match_id=match_id,
        chunk_id=chunk_id,
        source_offset_sec=source_offset_sec,
        youtube_id=youtube_id,
        config=shot_config,
    )
    mask_scale_px = float(gate.canonical_size[0] * gate.canonical_size[1]) / float(160 * 80)
    shots_df = _apply_static_ball_displacement_gate(
        shots_df=shots_df,
        clear_mask_times=clear_mask_times,
        clear_packed_masks=clear_packed_masks,
        config=shot_config,
        scale_px=mask_scale_px,
        match_id=match_id,
        chunk_id=chunk_id,
    )
    return shots_df, frame_df


def load_chunk_manifest(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Load ``manifest.json`` from a match kinematics checkpoint directory."""
    manifest_path = Path(checkpoint_dir) / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def run_match_kinematics_chunked(
    video_path: str | Path,
    wav_path: str | Path | None,
    corners_px: Sequence[Sequence[float]] | np.ndarray,
    ref_frame_bgr: np.ndarray,
    checkpoint_dir: str | Path,
    match_id: str,
    source_offset_sec: float = 0.0,
    youtube_id: str = "",
    chunk_duration_sec: float = 600.0,
    chunk_overlap_sec: float = 5.0,
    cloth_hsv_range: dict[str, Any] | None = None,
    sample_fps: float | None = None,
    gate_config: MainCamGateConfig | None = None,
    shot_config: ShotDetectorConfig | None = None,
    erode_frac: float = 0.05,
    motion_kwargs: dict[str, Any] | None = None,
    checkpoint_format: str = "parquet",
    overwrite: bool = False,
    repo_dir: str | Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run idempotent 10-minute chunked kinematics with Colab-resume checkpointing.

    Each chunk saves ``chunk_XXXX_shots.{parquet|csv}`` and
    ``chunk_XXXX_frames.{parquet|csv}`` atomically. Existing completed chunks
    are skipped on resume unless ``overwrite=True``. Writes ``manifest.json``
    (including ``git_commit_sha``) and ``{match_id}_shots.csv`` into
    ``checkpoint_dir``, and returns the merged, deduplicated per-shot DataFrame.
    """
    cv = _require_cv2()
    if chunk_duration_sec <= 0.0:
        raise ValueError(f"chunk_duration_sec must be positive, got {chunk_duration_sec}")
    if chunk_overlap_sec < 0.0 or chunk_overlap_sec >= chunk_duration_sec:
        raise ValueError(
            f"chunk_overlap_sec must be in [0, chunk_duration_sec), got {chunk_overlap_sec}"
        )

    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = _resolve_checkpoint_format(checkpoint_format)
    ext = "parquet" if fmt == "parquet" else "csv"

    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")
    try:
        fps = float(cap.get(cv.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 25.0
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        duration_sec = float(total_frames) / fps if total_frames > 0 else 0.0
    finally:
        cap.release()

    if duration_sec <= 0.0:
        raise ValueError(f"Video appears to have zero duration: {video_path}")

    # Calibrate cloth HSV once for consistent per-chunk behavior.
    g_cfg = gate_config or MainCamGateConfig()
    if cloth_hsv_range is None:
        H = compute_table_homography(corners_px, g_cfg.canonical_size)
        ref_warped = warp_table_frame(ref_frame_bgr, H, g_cfg.canonical_size)
        resolved_hsv = calibrate_cloth_hsv(ref_warped)
    else:
        resolved_hsv = dict(cloth_hsv_range)

    # Plan chunk boundaries covering [0, duration_sec].
    chunk_specs: list[tuple[int, float, float]] = []
    cid = 0
    cursor = 0.0
    while cursor < duration_sec - 1e-6:
        c_start = max(0.0, cursor - (chunk_overlap_sec if cid > 0 else 0.0))
        c_end = min(duration_sec, cursor + float(chunk_duration_sec))
        chunk_specs.append((cid, c_start, c_end))
        cursor += float(chunk_duration_sec)
        cid += 1

    audio_samples: np.ndarray | None = None
    audio_sr: int | None = None
    chunk_shot_dfs: list[pd.DataFrame] = []
    chunk_records: list[dict[str, Any]] = []
    chunks_computed = 0
    chunks_skipped = 0

    n_chunks = len(chunk_specs)
    log_label = str(match_id or Path(video_path).stem)
    t_match_start = time.monotonic()

    for cid, c_start, c_end in chunk_specs:
        shots_path = out_dir / f"chunk_{cid:04d}_shots.{ext}"
        frames_path = out_dir / f"chunk_{cid:04d}_frames.{ext}"

        if not overwrite and shots_path.exists() and frames_path.exists():
            c_shots = _read_table(shots_path)
            status = "skipped_cached"
            chunks_skipped += 1
            if verbose:
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
                print(
                    f"[{ts}Z] [kinematics] {log_label} chunk {cid + 1}/{n_chunks} "
                    f"({c_start:.0f}-{c_end:.0f}s): skipped (cached, {len(c_shots)} shots)",
                    flush=True,
                )
        else:
            t_chunk_start = time.monotonic()
            if verbose:
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
                print(
                    f"[{ts}Z] [kinematics] {log_label} chunk {cid + 1}/{n_chunks} "
                    f"({c_start:.0f}-{c_end:.0f}s): processing...",
                    flush=True,
                )
            if audio_samples is None and wav_path is not None and Path(wav_path).exists():
                audio_samples, audio_sr = load_mono_wav(wav_path)

            c_shots, c_frames = process_video_chunk(
                video_path=video_path,
                corners_px=corners_px,
                ref_frame_bgr=ref_frame_bgr,
                chunk_id=cid,
                start_sec=c_start,
                end_sec=c_end,
                match_id=match_id,
                wav_path=None,
                audio_samples=audio_samples,
                audio_sr=audio_sr,
                cloth_hsv_range=resolved_hsv,
                source_offset_sec=source_offset_sec,
                youtube_id=youtube_id,
                sample_fps=sample_fps,
                gate_config=g_cfg,
                shot_config=shot_config,
                erode_frac=erode_frac,
                motion_kwargs=motion_kwargs,
            )
            _write_table_atomic(c_shots, shots_path, fmt)
            _write_table_atomic(c_frames, frames_path, fmt)
            status = "computed"
            chunks_computed += 1
            if verbose:
                elapsed = time.monotonic() - t_chunk_start
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
                print(
                    f"[{ts}Z] [kinematics] {log_label} chunk {cid + 1}/{n_chunks} "
                    f"({c_start:.0f}-{c_end:.0f}s): done in {elapsed:.1f}s ({len(c_shots)} shots)",
                    flush=True,
                )

        chunk_shot_dfs.append(c_shots)
        chunk_records.append(
            {
                "chunk_id": cid,
                "start_sec": float(c_start),
                "end_sec": float(c_end),
                "status": status,
                "n_shots": int(len(c_shots)),
                "shots_file": shots_path.name,
                "frames_file": frames_path.name,
            }
        )

    dedup_tol = (shot_config.min_shot_gap_sec if shot_config is not None else 1.0)
    merged_shots_df = merge_chunk_shot_tables(
        chunk_shot_dfs,
        match_id=match_id,
        dedup_tol_sec=dedup_tol,
    )
    if verbose:
        total_elapsed = time.monotonic() - t_match_start
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        print(
            f"[{ts}Z] [kinematics] {log_label} complete in {total_elapsed:.1f}s: "
            f"{len(merged_shots_df)} merged shots "
            f"({chunks_computed} computed, {chunks_skipped} cached)",
            flush=True,
        )

    merged_stem = f"{match_id}_shots" if match_id else "merged_shots"
    merged_csv_path = out_dir / f"{merged_stem}.csv"
    _write_table_atomic(merged_shots_df, merged_csv_path, "csv")
    if fmt == "parquet":
        _write_table_atomic(merged_shots_df, out_dir / f"{merged_stem}.parquet", "parquet")

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "match_id": str(match_id),
        "youtube_id": str(youtube_id),
        "source_offset_sec": float(source_offset_sec),
        "video_path": str(video_path),
        "wav_path": str(wav_path) if wav_path is not None else None,
        "video_fps": float(fps),
        "video_duration_sec": float(duration_sec),
        "chunk_duration_sec": float(chunk_duration_sec),
        "chunk_overlap_sec": float(chunk_overlap_sec),
        "sample_fps": float(sample_fps) if sample_fps is not None else float(fps),
        "checkpoint_format": fmt,
        "git_commit_sha": _get_git_commit_sha(repo_dir),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "corners_px": np.asarray(corners_px, dtype=np.float64).tolist(),
        "cloth_hsv_range": resolved_hsv,
        "gate_config": asdict(g_cfg),
        "shot_config": asdict(shot_config or ShotDetectorConfig()),
        "n_chunks": len(chunk_records),
        "chunks_computed": chunks_computed,
        "chunks_skipped": chunks_skipped,
        "total_shots": int(len(merged_shots_df)),
        "merged_shots_csv": merged_csv_path.name,
        "chunks": chunk_records,
    }
    manifest_path = out_dir / "manifest.json"
    tmp_manifest = out_dir / ".manifest.json.tmp"
    with tmp_manifest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    os.replace(tmp_manifest, manifest_path)

    return merged_shots_df


# ---------------------------------------------------------------------------
# 6. Diagnostic Overlay Renderer (Milestone 1 Inspection)
# ---------------------------------------------------------------------------


def render_diagnostic_overlay(
    frame_bgr: np.ndarray,
    warped_bgr: np.ndarray,
    gate_diag: dict[str, Any],
    motion_diag: dict[str, Any],
    hud_masks_px: Sequence[dict[str, Any] | Sequence[int]] | None = None,
    erode_frac: float = 0.05,
) -> np.ndarray:
    """Render a side-by-side diagnostic inspection frame (raw + warped + telemetry).

    Draws optional HUD blinding boxes on the left panel, highlights accepted
    interior ball-motion blobs and the eroded rail boundary on the right panel,
    and attaches a color-coded status header showing camera state and signal metrics.
    """
    cv = _require_cv2()
    if frame_bgr is None or warped_bgr is None:
        raise ValueError("frame_bgr and warped_bgr must be non-empty images.")

    wh, ww = warped_bgr.shape[:2]
    fh, fw = frame_bgr.shape[:2]

    # Left panel: raw frame scaled to match warped height.
    scale = float(wh) / float(max(1, fh))
    left_w = max(1, int(round(fw * scale)))
    left_panel = cv.resize(frame_bgr, (left_w, wh), interpolation=cv.INTER_AREA)

    if hud_masks_px:
        for idx, box in enumerate(hud_masks_px):
            if isinstance(box, dict):
                bx, by = int(box.get("x", 0)), int(box.get("y", 0))
                bw, bh = int(box.get("w", 0)), int(box.get("h", 0))
                label = str(box.get("name", f"HUD_{idx + 1}"))
            else:
                bx, by, bw, bh = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                label = f"HUD_{idx + 1}"
            x0 = int(round(bx * scale))
            y0 = int(round(by * scale))
            x1 = int(round((bx + bw) * scale))
            y1 = int(round((by + bh) * scale))
            cv.rectangle(left_panel, (x0, y0), (x1, y1), (0, 215, 255), 2)
            cv.putText(
                left_panel,
                label,
                (x0 + 4, max(14, y0 + 14)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 215, 255),
                1,
                cv.LINE_AA,
            )

    # Right panel: warped canonical table + eroded interior guard + accepted ball motion.
    right_panel = warped_bgr.copy()
    margin = max(2, int(round(min(ww, wh) * erode_frac)))
    cv.rectangle(
        right_panel,
        (margin, margin),
        (ww - margin - 1, wh - margin - 1),
        (255, 255, 0),
        1,
    )

    ball_mask = motion_diag.get("ball_motion_mask")
    if isinstance(ball_mask, np.ndarray) and ball_mask.shape[:2] == (wh, ww):
        active = ball_mask > 0
        if np.any(active):
            tint = right_panel.copy()
            tint[active] = (40, 255, 60)
            right_panel = cv.addWeighted(right_panel, 0.55, tint, 0.45, 0.0)
            contours, _ = cv.findContours(
                (active.astype(np.uint8) * 255), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )
            cv.drawContours(right_panel, contours, -1, (0, 255, 0), 1)

    body = np.hstack([left_panel, right_panel])
    total_w = body.shape[1]

    # Color-coded header banner.
    raw_state = gate_diag.get("state", CameraState.NON_MAIN_CAM)
    state_str = raw_state.value if isinstance(raw_state, CameraState) else str(raw_state)
    if state_str == CameraState.MAIN_CAM_CLEAR.value:
        banner_bgr = (32, 130, 42)
    elif state_str == CameraState.OCCLUDED.value:
        banner_bgr = (20, 135, 210)
    else:
        banner_bgr = (35, 35, 185)

    header_h = 54
    header = np.full((header_h, total_w, 3), banner_bgr, dtype=np.uint8)

    anchor_val = gate_diag.get("outer_anchor_ssim")
    anchor_part = (
        f" | anchor={float(anchor_val):.2f}"
        if anchor_val is not None and np.isfinite(float(anchor_val))
        else ""
    )
    line1 = (
        f"STATE: {state_str} | is_main_cam={bool(gate_diag.get('is_main_cam', False))} | "
        f"cloth={float(gate_diag.get('cloth_ratio', 0.0)):.2f} | "
        f"rail_ssim={float(gate_diag.get('rail_ssim', 0.0)):.2f}"
        f"{anchor_part} | "
        f"cut={float(gate_diag.get('frame_cut_delta', 0.0)):.2f} | "
        f"occ={float(gate_diag.get('occluded_frac', 0.0)):.2f}"
    )
    line2 = (
        f"BALL MOTION: energy={float(motion_diag.get('motion_energy', 0.0)):.5f} | "
        f"blobs={int(motion_diag.get('active_blob_count', 0))} | "
        f"ball_px={int(motion_diag.get('ball_pixel_count', 0))} | "
        f"border_rej={float(motion_diag.get('border_rejected_area_frac', 0.0)):.3f}"
    )

    cv.putText(
        header, line1, (10, 21), cv.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv.LINE_AA
    )
    cv.putText(
        header, line2, (10, 44), cv.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv.LINE_AA
    )

    return np.vstack([header, body])
