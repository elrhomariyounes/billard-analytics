"""Rack/visit segmentation proposals and Match Skeleton verification helpers.

This module implements deterministic, zero-paid-API helpers aligned with
``docs/DIRECTION.md``:
- Break-burst proposals from kinematic shot tables (re-rack stillness + energy).
- Optional fixed-ROI HUD transition proposals (gracefully empty without HUD).
- Standardized Rack & Visit Match Skeleton CSV schemas, templates, IO, and
  International 8-Ball Rules validators.
- Joining verified turn-ending non-pot visits back to shot telemetry to build
  the blinded clip export candidate table.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VALID_BREAK_OUTCOMES: tuple[str, ...] = (
    "wet_legal",
    "dry_legal",
    "scratch_or_foul",
    "illegal_3pt_rerack",
)

RACK_SKELETON_COLUMNS: list[str] = [
    "match_id",
    "cohort",
    "rack_number",
    "breaker",
    "winner",
    "break_shot_id",
    "break_t_sec",
    "break_outcome",
    "is_legal_break",
    "is_completed_frame",
    "eight_ball_on_break_respotted",
    "rack_and_dish",
    "reverse_dish",
    "reverse_dish_player",
    "balls_remaining_at_visit_start",
    "had_ball_in_hand",
    "shot_clock_regime",
    "youtube_t_sec",
    "youtube_url",
    "verified",
    "notes",
]

VISIT_SKELETON_COLUMNS: list[str] = [
    "match_id",
    "cohort",
    "rack_number",
    "visit_number",
    "player",
    "shot_clock_regime",
    "start_shot_id",
    "end_shot_id",
    "start_t_sec",
    "end_t_sec",
    "shot_count",
    "balls_remaining_at_visit_start",
    "had_ball_in_hand",
    "is_break_visit",
    "is_open_table_clearance",
    "ended_with_pot",
    "ended_with_foul",
    "ended_with_non_pot_turn_end",
    "turn_end_shot_id",
    "turn_end_t_strike",
    "turn_end_t_settle",
    "youtube_t_sec",
    "youtube_url",
    "verified",
    "notes",
]

BREAK_PROPOSAL_COLUMNS: list[str] = [
    "proposal_id",
    "match_id",
    "shot_id",
    "t_rest",
    "t_strike",
    "t_settle",
    "prerack_stillness_sec",
    "peak_motion_energy",
    "active_blob_count",
    "is_first_shot",
    "break_score",
    "reason",
    "youtube_t_sec",
    "youtube_url",
]

HUD_TRANSITION_COLUMNS: list[str] = [
    "transition_id",
    "roi_name",
    "t_sec",
    "mean_abs_delta",
    "youtube_t_sec",
    "youtube_url",
]

SCOREBUG_TELEMETRY_COLUMNS: tuple[str, ...] = (
    "t_sec",
    "score_left",
    "score_right",
    "active_player_idx",
    "shot_clock_val",
    "score_changed",
    "turn_changed",
)

CANDIDATE_CLIP_COLUMNS: list[str] = [
    "source_shot_id",
    "match_id",
    "cohort",
    "player",
    "rack_number",
    "visit_number",
    "t_strike",
    "t_settle",
    "source_offset_sec",
    "youtube_id",
    "youtube_t_sec",
    "youtube_url",
]

_REQUIRED_SHOT_COLUMNS: tuple[str, ...] = (
    "shot_id",
    "match_id",
    "t_rest",
    "t_strike",
    "t_settle",
    "peak_motion_energy",
    "active_blob_count",
    "youtube_t_sec",
    "youtube_url",
)


def _format_youtube_url(youtube_id: str, youtube_t_sec: float) -> str:
    """Build a public clickable YouTube timestamp URL when ``youtube_id`` is set."""
    if not youtube_id:
        return ""
    ts = max(0, int(round(float(youtube_t_sec))))
    return f"https://www.youtube.com/watch?v={youtube_id}&t={ts}s"


def _as_bool_or_none(value: Any) -> bool | None:
    """Coerce CSV/DataFrame scalar values to ``bool`` or ``None``."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        if value in (0, 1):
            return bool(value)
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("", "none", "nan", "null", "na"):
            return None
        if normalized in ("true", "1", "yes", "y"):
            return True
        if normalized in ("false", "0", "no", "n"):
            return False
    return None


def _is_non_empty(value: Any) -> bool:
    """Return True when a cell holds a non-null, non-blank value."""
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    if pd.isna(value):
        return False
    if isinstance(value, str) and value.strip() == "":
        return False
    return True


def _require_columns(df: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def propose_break_bursts(
    shots_df: pd.DataFrame,
    min_prerack_stillness_sec: float = 15.0,
    energy_quantile: float = 0.80,
    min_active_blobs: int = 4,
    min_rack_gap_sec: float = 45.0,
) -> pd.DataFrame:
    """Propose candidate rack break shots from per-shot kinematic features.

    A shot is proposed as a break candidate when it satisfies both:
    1. Long re-rack stillness (``t_strike - prev_t_settle >= min_prerack_stillness_sec``)
       or it is the first shot in the match.
    2. Wide kinetic explosion (``peak_motion_energy`` >= match quantile threshold
       AND ``active_blob_count >= min_active_blobs``).

    Closely spaced triggers within ``min_rack_gap_sec`` are deduplicated by
    retaining the highest-scoring candidate in each cluster.
    """
    _require_columns(shots_df, _REQUIRED_SHOT_COLUMNS, "shots_df")

    if not (0.0 <= energy_quantile <= 1.0):
        raise ValueError(f"energy_quantile must be in [0.0, 1.0], got {energy_quantile}")
    if min_prerack_stillness_sec < 0:
        raise ValueError("min_prerack_stillness_sec must be >= 0")
    if min_active_blobs < 0:
        raise ValueError("min_active_blobs must be >= 0")
    if min_rack_gap_sec < 0:
        raise ValueError("min_rack_gap_sec must be >= 0")

    if shots_df.empty:
        return pd.DataFrame(columns=BREAK_PROPOSAL_COLUMNS)

    all_rows: list[dict[str, Any]] = []

    for match_id, group in shots_df.groupby("match_id", sort=False):
        ordered = group.sort_values(["t_strike", "shot_id"], kind="mergesort").reset_index(
            drop=True
        )
        prev_t_settle = ordered["t_settle"].shift(1)
        stillness = ordered["t_strike"].astype(float) - prev_t_settle.astype(float)
        is_first = prev_t_settle.isna()

        energy_series = ordered["peak_motion_energy"].astype(float)
        blobs_series = ordered["active_blob_count"].astype(float)
        energy_threshold = float(energy_series.quantile(energy_quantile))
        energy_max = float(energy_series.max()) if energy_series.max() > 0 else 1.0
        blob_max = float(blobs_series.max()) if blobs_series.max() > 0 else 1.0

        stillness_ok = is_first | (stillness >= min_prerack_stillness_sec)
        energy_ok = energy_series >= energy_threshold
        blobs_ok = blobs_series >= min_active_blobs
        high_energy_break = (
            (energy_series >= max(0.012, float(energy_series.quantile(0.90))))
            & (is_first | (stillness >= 8.0))
            & (blobs_series >= 2)
        )
        candidate_mask = (stillness_ok & energy_ok & blobs_ok) | high_energy_break

        candidates: list[dict[str, Any]] = []
        for idx in ordered.index[candidate_mask]:
            row = ordered.loc[idx]
            first_flag = bool(is_first.loc[idx])
            gap_sec = float("nan") if first_flag else float(stillness.loc[idx])
            norm_energy = float(row["peak_motion_energy"]) / energy_max
            norm_blobs = float(row["active_blob_count"]) / blob_max
            stillness_bonus = (
                1.0
                if first_flag
                else min(1.0, max(0.0, gap_sec / max(min_prerack_stillness_sec * 2.0, 1.0)))
            )
            score = round(0.45 * norm_energy + 0.35 * norm_blobs + 0.20 * stillness_bonus, 6)
            reason_parts = ["first_shot" if first_flag else f"stillness={gap_sec:.1f}s"]
            reason_parts.append(f"energy>={energy_threshold:.3f}")
            reason_parts.append(f"blobs={int(row['active_blob_count'])}")
            candidates.append(
                {
                    "match_id": match_id,
                    "shot_id": row["shot_id"],
                    "t_rest": float(row["t_rest"]),
                    "t_strike": float(row["t_strike"]),
                    "t_settle": float(row["t_settle"]),
                    "prerack_stillness_sec": gap_sec,
                    "peak_motion_energy": float(row["peak_motion_energy"]),
                    "active_blob_count": int(row["active_blob_count"]),
                    "is_first_shot": first_flag,
                    "break_score": score,
                    "reason": ";".join(reason_parts),
                    "youtube_t_sec": float(row["youtube_t_sec"]),
                    "youtube_url": str(row["youtube_url"]) if _is_non_empty(row["youtube_url"]) else "",
                }
            )

        # Greedy deduplication: keep highest-scoring candidate per min_rack_gap_sec window.
        kept: list[dict[str, Any]] = []
        for cand in sorted(candidates, key=lambda c: (-c["break_score"], c["t_strike"])):
            if all(abs(cand["t_strike"] - k["t_strike"]) >= min_rack_gap_sec for k in kept):
                kept.append(cand)

        kept.sort(key=lambda c: (c["t_strike"], str(c["shot_id"])))
        for rack_idx, cand in enumerate(kept, start=1):
            cand["proposal_id"] = f"{match_id}_brk_{rack_idx:03d}"
            all_rows.append(cand)

    if not all_rows:
        return pd.DataFrame(columns=BREAK_PROPOSAL_COLUMNS)

    return pd.DataFrame(all_rows, columns=BREAK_PROPOSAL_COLUMNS)


def propose_hud_transitions(
    video_path: str | Path,
    hud_visit_rois_px: list[dict[str, Any]],
    sample_fps: float = 2.0,
    diff_threshold: float = 12.0,
    min_gap_sec: float = 3.0,
    source_offset_sec: float = 0.0,
    youtube_id: str = "",
) -> pd.DataFrame:
    """Detect fixed-ROI HUD pixel transitions to propose visit/score switches.

    Gracefully returns an empty schema-typed DataFrame when ``hud_visit_rois_px``
    is empty (e.g., Moroccan club streams without a broadcast HUD), without
    requiring ``cv2`` to be installed.
    """
    if not hud_visit_rois_px:
        return pd.DataFrame(columns=HUD_TRANSITION_COLUMNS)

    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be > 0, got {sample_fps}")
    if diff_threshold < 0:
        raise ValueError(f"diff_threshold must be >= 0, got {diff_threshold}")
    if min_gap_sec < 0:
        raise ValueError(f"min_gap_sec must be >= 0, got {min_gap_sec}")

    normalized_rois: list[dict[str, Any]] = []
    for idx, roi in enumerate(hud_visit_rois_px):
        for key in ("x", "y", "w", "h"):
            if key not in roi:
                raise ValueError(f"HUD ROI at index {idx} is missing required key '{key}'")
        x, y, w, h = int(roi["x"]), int(roi["y"]), int(roi["w"]), int(roi["h"])
        if w <= 0 or h <= 0:
            raise ValueError(f"HUD ROI '{roi.get('name', idx)}' must have positive w and h")
        normalized_rois.append(
            {
                "name": str(roi.get("name") or f"roi_{idx}"),
                "x": x,
                "y": y,
                "w": w,
                "h": h,
            }
        )

    video_file = Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_file}")

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless (cv2) is required for propose_hud_transitions "
            "when hud_visit_rois_px is non-empty."
        ) from exc

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_file}")

    rows: list[dict[str, Any]] = []
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0:
            native_fps = float(sample_fps)
        frame_step = max(1, int(round(native_fps / float(sample_fps))))

        prev_patches: dict[str, np.ndarray] = {}
        last_trigger_t: dict[str, float] = {}
        frame_idx = 0
        transition_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_step == 0:
                t_sec = frame_idx / native_fps
                frame_h, frame_w = frame.shape[:2]

                for roi in normalized_rois:
                    x0 = max(0, min(frame_w, roi["x"]))
                    y0 = max(0, min(frame_h, roi["y"]))
                    x1 = max(x0, min(frame_w, roi["x"] + roi["w"]))
                    y1 = max(y0, min(frame_h, roi["y"] + roi["h"]))
                    if x1 <= x0 or y1 <= y0:
                        continue

                    crop = frame[y0:y1, x0:x1]
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    name = roi["name"]

                    if name in prev_patches and prev_patches[name].shape == gray.shape:
                        delta = float(np.mean(np.abs(gray - prev_patches[name])))
                        prev_t = last_trigger_t.get(name, -float("inf"))
                        if delta >= diff_threshold and (t_sec - prev_t) >= min_gap_sec:
                            transition_idx += 1
                            yt_t_sec = float(source_offset_sec) + t_sec
                            rows.append(
                                {
                                    "transition_id": f"hud_{transition_idx:04d}",
                                    "roi_name": name,
                                    "t_sec": round(t_sec, 3),
                                    "mean_abs_delta": round(delta, 3),
                                    "youtube_t_sec": round(yt_t_sec, 3),
                                    "youtube_url": _format_youtube_url(youtube_id, yt_t_sec),
                                }
                            )
                            last_trigger_t[name] = t_sec

                    prev_patches[name] = gray

            frame_idx += 1
    finally:
        cap.release()

    if not rows:
        return pd.DataFrame(columns=HUD_TRANSITION_COLUMNS)

    return pd.DataFrame(rows, columns=HUD_TRANSITION_COLUMNS)


def _crop_roi(frame: np.ndarray, roi: dict[str, Any]) -> np.ndarray | None:
    """Safely slice a pixel ROI ``{x, y, w, h}`` clamped to ``frame`` bounds."""
    frame_h, frame_w = frame.shape[:2]
    x = int(roi["x"])
    y = int(roi["y"])
    w = int(roi["w"])
    h = int(roi["h"])
    if w <= 0 or h <= 0:
        return None
    x0 = max(0, min(frame_w, x))
    y0 = max(0, min(frame_h, y))
    x1 = max(x0, min(frame_w, x + w))
    y1 = max(y0, min(frame_h, y + h))
    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1]


def _prepare_ocr_bin_with_stats(crop: np.ndarray, cv2_mod: Any) -> tuple[np.ndarray, float]:
    """Convert a small scorebug crop to a dilated, white-padded Otsu image.

    Returns ``(padded_ocr_bin, unpadded_white_frac)`` where
    ``unpadded_white_frac`` is computed BEFORE dilation and the 16 px white
    border so blank-crop filtering is not distorted by padding.
    """
    gray = cv2_mod.cvtColor(crop, cv2_mod.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    upscaled = cv2_mod.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2_mod.INTER_CUBIC)
    _, thresh = cv2_mod.threshold(upscaled, 0, 255, cv2_mod.THRESH_BINARY + cv2_mod.THRESH_OTSU)
    if float(np.mean(thresh)) < 127.0:
        thresh = 255 - thresh
    white_frac = float(np.count_nonzero(thresh)) / float(thresh.size)
    kernel = cv2_mod.getStructuringElement(cv2_mod.MORPH_ELLIPSE, (3, 3))
    thinned = cv2_mod.dilate(thresh, kernel, iterations=1)
    padded = cv2_mod.copyMakeBorder(
        thinned, 16, 16, 16, 16, cv2_mod.BORDER_CONSTANT, value=255
    )
    return padded, white_frac


def _prepare_ocr_bin(crop: np.ndarray, cv2_mod: Any) -> np.ndarray:
    """Convert a small scorebug crop to a 3x-upscaled, dilated, padded Otsu image."""
    padded, _ = _prepare_ocr_bin_with_stats(crop, cv2_mod)
    return padded


def _ocr_digit_roi(
    crop: np.ndarray,
    cv2_mod: Any,
    pytesseract_mod: Any,
    min_val: int,
    max_val: int,
    *,
    ocr_bin: np.ndarray | None = None,
    white_frac: float | None = None,
) -> int | None:
    """Run lightweight digit OCR (``--psm 7`` with ``--psm 8`` fallback)."""
    if pytesseract_mod is None or crop is None or crop.size == 0:
        return None
    if ocr_bin is None:
        thresh, computed_wf = _prepare_ocr_bin_with_stats(crop, cv2_mod)
        wf = computed_wf if white_frac is None else white_frac
    else:
        thresh = ocr_bin
        wf = (
            float(np.count_nonzero(thresh)) / float(thresh.size)
            if white_frac is None
            else white_frac
        )
    if wf < 0.01 or wf > 0.99:
        return None
    digits = ""
    for psm in (7, 8):
        try:
            raw = pytesseract_mod.image_to_string(
                thresh,
                config=f"--psm {psm} -c tessedit_char_whitelist=0123456789",
            )
        except Exception:
            continue
        digits = "".join(ch for ch in str(raw) if ch.isdigit())
        if digits:
            break
    if not digits:
        return None
    val = int(digits)
    if min_val <= val <= max_val:
        return val
    return None


def _smooth_int_series(
    values: list[int | None],
    window: int = 5,
    min_periods: int = 2,
) -> list[int | None]:
    """Apply centered rolling median smoothing over non-null integers.

    Returns ``None`` at positions where fewer than ``min_periods`` non-null
    observations exist inside the window (or where the raw sample is ``None``).
    """
    if not values:
        return []
    half = max(0, window // 2)
    smoothed: list[int | None] = []
    n = len(values)
    for i in range(n):
        if values[i] is None:
            smoothed.append(None)
            continue
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        valid = [v for v in values[lo:hi] if v is not None]
        if len(valid) >= min_periods:
            smoothed.append(int(round(float(np.median(valid)))))
        else:
            smoothed.append(None)
    return smoothed


def extract_scorebug_telemetry(
    video_path: str | Path,
    scorebug_rois_px: dict[str, dict[str, Any]] | None,
    sample_fps: float = 1.0,
    clock_ocr_interval_sec: float = 3.0,
) -> pd.DataFrame:
    """Extract low-rate score, active-player indicator, and shot-clock telemetry.

    Both ``cv2`` and optional ``pytesseract`` are lazy-imported so this module
    remains lightweight and importable without OCR dependencies. If
    ``pytesseract`` is unavailable, OCR columns are gracefully left as ``None``.

    Uses a per-ROI binarized-crop change cache (mean abs delta < 8.0) and skips
    nearly blank/solid crops (white fraction < 0.01 or > 0.99) to avoid
    redundant ``tesseract`` subprocesses. ``shot_clock`` OCR is additionally
    strided by ``clock_ocr_interval_sec``.
    """
    if not scorebug_rois_px:
        return pd.DataFrame(columns=list(SCOREBUG_TELEMETRY_COLUMNS))

    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be > 0, got {sample_fps}")
    if clock_ocr_interval_sec < 0:
        raise ValueError(f"clock_ocr_interval_sec must be >= 0, got {clock_ocr_interval_sec}")

    video_file = Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_file}")

    for roi_name, roi in scorebug_rois_px.items():
        for key in ("x", "y", "w", "h"):
            if key not in roi:
                raise ValueError(f"Scorebug ROI '{roi_name}' is missing required key '{key}'")

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless (cv2) is required for extract_scorebug_telemetry "
            "when scorebug_rois_px is non-empty."
        ) from exc

    try:
        import pytesseract
    except ImportError:
        pytesseract = None

    has_turn = "turn_left" in scorebug_rois_px and "turn_right" in scorebug_rois_px
    has_score_left = "score_left" in scorebug_rois_px
    has_score_right = "score_right" in scorebug_rois_px
    has_shot_clock = "shot_clock" in scorebug_rois_px

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_file}")

    t_secs: list[float] = []
    raw_left: list[int | None] = []
    raw_right: list[int | None] = []
    active_players: list[int | None] = []
    shot_clocks: list[int | None] = []

    last_ocr_bin: dict[str, np.ndarray] = {}
    last_ocr_val: dict[str, int | None] = {}
    last_clock_ocr_t = -float("inf")

    def _cached_ocr(roi_name: str, crop: np.ndarray, min_val: int, max_val: int) -> int | None:
        curr_bin, white_frac = _prepare_ocr_bin_with_stats(crop, cv2)
        if white_frac < 0.01 or white_frac > 0.99:
            last_ocr_bin[roi_name] = curr_bin
            last_ocr_val[roi_name] = None
            return None
        prev_bin = last_ocr_bin.get(roi_name)
        if prev_bin is not None and prev_bin.shape == curr_bin.shape:
            delta = float(np.mean(np.abs(curr_bin.astype(np.int16) - prev_bin.astype(np.int16))))
            if delta < 8.0:
                return last_ocr_val.get(roi_name)
        val = _ocr_digit_roi(
            crop, cv2, pytesseract, min_val, max_val, ocr_bin=curr_bin, white_frac=white_frac
        )
        last_ocr_bin[roi_name] = curr_bin
        last_ocr_val[roi_name] = val
        return val

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0:
            native_fps = float(sample_fps)
        frame_step = max(1, int(round(native_fps / float(sample_fps))))
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_step == 0:
                t_sec = round(frame_idx / native_fps, 3)
                t_secs.append(t_sec)

                active_idx: int | None = None
                if has_turn:
                    crop_l = _crop_roi(frame, scorebug_rois_px["turn_left"])
                    crop_r = _crop_roi(frame, scorebug_rois_px["turn_right"])
                    if crop_l is not None and crop_r is not None:
                        gray_l = cv2.cvtColor(crop_l, cv2.COLOR_BGR2GRAY)
                        gray_r = cv2.cvtColor(crop_r, cv2.COLOR_BGR2GRAY)
                        b_left = float(np.mean(gray_l))
                        b_right = float(np.mean(gray_r))
                        if (
                            abs(b_left - b_right) >= 18.0
                            and max(b_left, b_right) >= 40.0
                            and min(b_left, b_right) <= 45.0
                        ):
                            active_idx = 0 if b_left > b_right else 1
                active_players.append(active_idx)

                s_left: int | None = None
                if has_score_left and pytesseract is not None:
                    crop_sl = _crop_roi(frame, scorebug_rois_px["score_left"])
                    if crop_sl is not None:
                        s_left = _cached_ocr("score_left", crop_sl, 0, 30)
                raw_left.append(s_left)

                s_right: int | None = None
                if has_score_right and pytesseract is not None:
                    crop_sr = _crop_roi(frame, scorebug_rois_px["score_right"])
                    if crop_sr is not None:
                        s_right = _cached_ocr("score_right", crop_sr, 0, 30)
                raw_right.append(s_right)

                sc_val: int | None = None
                if has_shot_clock and pytesseract is not None:
                    if (t_sec - last_clock_ocr_t) >= clock_ocr_interval_sec:
                        crop_sc = _crop_roi(frame, scorebug_rois_px["shot_clock"])
                        if crop_sc is not None:
                            sc_val = _cached_ocr("shot_clock", crop_sc, 0, 90)
                            last_clock_ocr_t = t_sec
                shot_clocks.append(sc_val)

            frame_idx += 1
    finally:
        cap.release()

    if not t_secs:
        return pd.DataFrame(columns=list(SCOREBUG_TELEMETRY_COLUMNS))

    smooth_left = _smooth_int_series(raw_left, window=5, min_periods=2)
    smooth_right = _smooth_int_series(raw_right, window=5, min_periods=2)

    # Forward-fill monotonic scores across None camera-cut gaps, committing a
    # new score (+1 on exactly one player) only after >= 2 consecutive non-null
    # observations agree.
    n_samples = len(t_secs)
    ff_left: list[int | None] = [None] * n_samples
    ff_right: list[int | None] = [None] * n_samples
    score_changed: list[bool] = [False] * n_samples

    stable_sl: int | None = None
    stable_sr: int | None = None
    cand_pair: tuple[int, int] | None = None
    cand_count = 0
    cand_first_idx = 0

    for i, (sl, sr) in enumerate(zip(smooth_left, smooth_right)):
        if sl is not None and sr is not None:
            pair = (int(sl), int(sr))
            if pair == cand_pair:
                cand_count += 1
            else:
                cand_pair = pair
                cand_count = 1
                cand_first_idx = i

            if stable_sl is None or stable_sr is None:
                if cand_count >= 2:
                    stable_sl, stable_sr = pair
                    for j in range(cand_first_idx, i + 1):
                        ff_left[j] = stable_sl
                        ff_right[j] = stable_sr
            elif pair != (stable_sl, stable_sr) and cand_count >= 2:
                left_plus_one = (pair[0] == stable_sl + 1) and (pair[1] == stable_sr)
                right_plus_one = (pair[1] == stable_sr + 1) and (pair[0] == stable_sl)
                if left_plus_one or right_plus_one:
                    score_changed[cand_first_idx] = True
                    stable_sl, stable_sr = pair
                    for j in range(cand_first_idx, i + 1):
                        ff_left[j] = stable_sl
                        ff_right[j] = stable_sr

        ff_left[i] = stable_sl
        ff_right[i] = stable_sr

    # 3-sample temporal smoothing on active_player_idx (only flip when >=2 of 3 valid agree).
    smooth_active: list[int | None] = []
    valid_history: list[int] = []
    committed_active: int | None = None
    for ap in active_players:
        if ap is None:
            smooth_active.append(None)
            continue
        valid_history.append(int(ap))
        if len(valid_history) > 3:
            valid_history.pop(0)
        if committed_active is None:
            if valid_history.count(int(ap)) >= 2:
                committed_active = int(ap)
            smooth_active.append(committed_active)
        elif int(ap) != committed_active:
            if valid_history.count(int(ap)) >= 2:
                committed_active = int(ap)
            smooth_active.append(committed_active)
        else:
            smooth_active.append(committed_active)

    turn_changed: list[bool] = []
    prev_active: int | None = None
    prev_clock: int | None = None

    for ap, sc in zip(smooth_active, shot_clocks):
        tc_flag = False
        if ap is not None:
            if prev_active is not None and ap != prev_active:
                tc_flag = True
            prev_active = ap
        if sc is not None:
            if prev_clock is not None and (sc - prev_clock) >= 10:
                tc_flag = True
            prev_clock = sc
        turn_changed.append(tc_flag)

    return pd.DataFrame(
        {
            "t_sec": t_secs,
            "score_left": ff_left,
            "score_right": ff_right,
            "active_player_idx": smooth_active,
            "shot_clock_val": shot_clocks,
            "score_changed": score_changed,
            "turn_changed": turn_changed,
        },
        columns=list(SCOREBUG_TELEMETRY_COLUMNS),
    )


def summarize_scorebug_clock(scorebug_df: pd.DataFrame | None) -> dict[str, Any]:
    """Summarize observed shot-clock readings to help confirm clock regime.

    Returns ``n_clock_reads``, ``min_clock_sec``, ``max_clock_sec``,
    ``p95_clock_sec``, ``p99_clock_sec``, ``likely_clock_start_sec``, and
    ``clock_detected``. Uses ``p99_clock_sec`` for snapping when
    ``n_clock_reads >= 20`` to remain robust against stray OCR glitches.
    """
    empty: dict[str, Any] = {
        "n_clock_reads": 0,
        "min_clock_sec": None,
        "max_clock_sec": None,
        "p95_clock_sec": None,
        "p99_clock_sec": None,
        "likely_clock_start_sec": None,
        "clock_detected": False,
    }
    if (
        scorebug_df is None
        or scorebug_df.empty
        or "shot_clock_val" not in scorebug_df.columns
    ):
        return empty

    vals = pd.to_numeric(scorebug_df["shot_clock_val"], errors="coerce").dropna()
    vals = vals[(vals >= 0) & (vals <= 90)]
    n_reads = int(len(vals))
    if n_reads == 0:
        return empty

    arr = vals.to_numpy(dtype=float)
    min_v = float(arr.min())
    max_v = float(arr.max())
    p95_v = float(np.percentile(arr, 95))
    p99_v = float(np.percentile(arr, 99))
    standard_clocks = (15, 20, 30, 35, 40, 45, 60)

    snap_ref = p99_v if n_reads >= 20 else max_v
    likely_start: int | float = snap_ref
    if n_reads >= 5:
        nearest = min(standard_clocks, key=lambda c: abs(snap_ref - c))
        if abs(snap_ref - nearest) <= 2.0:
            likely_start = int(nearest)

    return {
        "n_clock_reads": n_reads,
        "min_clock_sec": round(min_v, 2),
        "max_clock_sec": round(max_v, 2),
        "p95_clock_sec": round(p95_v, 2),
        "p99_clock_sec": round(p99_v, 2),
        "likely_clock_start_sec": likely_start,
        "clock_detected": n_reads >= 5,
    }


def render_scorebug_crops_diagnostic(
    video_path: str | Path,
    scorebug_rois_px: dict[str, dict[str, Any]] | None,
    sample_t_sec: float = 90.0,
) -> dict[str, Any]:
    """Grab one frame and return raw + binarized OCR crops for visual QA.

    Lazy-imports ``cv2`` and optional ``pytesseract`` so this module stays
    importable in lightweight environments.
    """
    if not scorebug_rois_px:
        return {
            "video_path": str(video_path),
            "sample_t_sec": float(sample_t_sec),
            "actual_t_sec": None,
            "pytesseract_available": False,
            "crops": {},
        }

    video_file = Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_file}")

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless (cv2) is required for render_scorebug_crops_diagnostic."
        ) from exc

    try:
        import pytesseract
    except ImportError:
        pytesseract = None

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_file}")

    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(sample_t_sec) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read frame at {sample_t_sec}s from {video_file}")
        actual_t_sec = round(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0, 3)
    finally:
        cap.release()

    crops: dict[str, dict[str, Any]] = {}
    for roi_name, roi in scorebug_rois_px.items():
        for key in ("x", "y", "w", "h"):
            if key not in roi:
                raise ValueError(f"Scorebug ROI '{roi_name}' is missing required key '{key}'")
        crop_bgr = _crop_roi(frame, roi)
        if crop_bgr is None or crop_bgr.size == 0:
            crops[roi_name] = {
                "roi": dict(roi),
                "crop_bgr": None,
                "ocr_bin": None,
                "mean_brightness": None,
                "ocr_text": "",
                "parsed_val": None,
            }
            continue

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
        brightness = round(float(np.mean(gray)), 2)
        ocr_bin, white_frac = _prepare_ocr_bin_with_stats(crop_bgr, cv2)

        ocr_text = ""
        parsed_val: int | None = None
        if (
            pytesseract is not None
            and 0.01 <= white_frac <= 0.99
            and ("score" in roi_name.lower() or "clock" in roi_name.lower())
        ):
            digits = ""
            for psm in (7, 8):
                try:
                    ocr_text = str(
                        pytesseract.image_to_string(
                            ocr_bin,
                            config=f"--psm {psm} -c tessedit_char_whitelist=0123456789",
                        )
                    ).strip()
                except Exception:
                    ocr_text = ""
                    continue
                digits = "".join(ch for ch in ocr_text if ch.isdigit())
                if digits:
                    break
            if digits:
                val = int(digits)
                max_val = 90 if "clock" in roi_name.lower() else 30
                if 0 <= val <= max_val:
                    parsed_val = val

        crops[roi_name] = {
            "roi": dict(roi),
            "crop_bgr": crop_bgr,
            "ocr_bin": ocr_bin,
            "mean_brightness": brightness,
            "ocr_text": ocr_text,
            "parsed_val": parsed_val,
        }

    return {
        "video_path": str(video_file),
        "sample_t_sec": float(sample_t_sec),
        "actual_t_sec": actual_t_sec,
        "pytesseract_available": pytesseract is not None,
        "crops": crops,
    }


def _append_note(existing: Any, tag: str) -> str:
    base = str(existing).strip() if _is_non_empty(existing) else ""
    if not base:
        return tag
    parts = [p.strip() for p in base.split(";") if p.strip()]
    if tag not in parts:
        parts.append(tag)
    return "; ".join(parts)


def auto_populate_skeletons(
    shots_df: pd.DataFrame,
    racks_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    scorebug_df: pd.DataFrame | None,
    match_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Auto-populate rack and visit skeletons from scorebug telemetry.

    Keeps ``verified = False`` and writes ``"auto_scorebug_inferred"`` into
    ``notes`` so auto-inferred rows remain distinguishable from human-verified
    entries.
    """
    racks_out = (
        racks_df.copy()
        if racks_df is not None and not racks_df.empty
        else pd.DataFrame(columns=RACK_SKELETON_COLUMNS)
    )
    visits_out = (
        visits_df.copy()
        if visits_df is not None and not visits_df.empty
        else pd.DataFrame(columns=VISIT_SKELETON_COLUMNS)
    )

    for col in RACK_SKELETON_COLUMNS:
        if col not in racks_out.columns:
            racks_out[col] = None
    for col in VISIT_SKELETON_COLUMNS:
        if col not in visits_out.columns:
            visits_out[col] = None

    if racks_out.empty and visits_out.empty:
        return racks_out[RACK_SKELETON_COLUMNS], visits_out[VISIT_SKELETON_COLUMNS]

    players_cfg = match_cfg.get("players") or []
    p0 = str(players_cfg[0]) if len(players_cfg) > 0 else "player_0"
    p1 = str(players_cfg[1]) if len(players_cfg) > 1 else "player_1"
    player_names = [p0, p1]

    sb = (
        scorebug_df.sort_values("t_sec", kind="mergesort").reset_index(drop=True)
        if scorebug_df is not None and not scorebug_df.empty and "t_sec" in scorebug_df.columns
        else pd.DataFrame(columns=list(SCOREBUG_TELEMETRY_COLUMNS))
    )
    has_active_idx = (
        not sb.empty
        and "active_player_idx" in sb.columns
        and sb["active_player_idx"].dropna().shape[0] > 0
    )
    has_score_changes = (
        not sb.empty
        and "score_changed" in sb.columns
        and sb["score_changed"].map(_as_bool_or_none).eq(True).any()
    )

    shot_map: dict[str, pd.Series] = {}
    if shots_df is not None and not shots_df.empty and "shot_id" in shots_df.columns:
        shot_map = {str(r["shot_id"]).strip(): r for _, r in shots_df.iterrows()}

    # 1. Populate visits: player from active_player_idx majority, smarter merge/turn-end rules.
    has_est_potted = (
        shots_df is not None
        and not shots_df.empty
        and "estimated_balls_potted" in shots_df.columns
    )
    if not visits_out.empty:
        visits_out = visits_out.sort_values(
            ["rack_number", "visit_number"], kind="mergesort"
        ).reset_index(drop=True)

        if has_active_idx:
            for idx, vrow in visits_out.iterrows():
                t0 = float(vrow["start_t_sec"]) if _is_non_empty(vrow["start_t_sec"]) else -float("inf")
                t1 = float(vrow["end_t_sec"]) if _is_non_empty(vrow["end_t_sec"]) else float("inf")
                win = sb[(sb["t_sec"].astype(float) >= t0) & (sb["t_sec"].astype(float) <= t1)]
                valid_ap = win["active_player_idx"].dropna().astype(int)
                if not valid_ap.empty:
                    mode_idx = int(valid_ap.mode().iloc[0])
                    if mode_idx in (0, 1):
                        visits_out.at[idx, "player"] = player_names[mode_idx]
                        visits_out.at[idx, "notes"] = _append_note(
                            vrow["notes"], "auto_scorebug_inferred"
                        )
                        visits_out.at[idx, "verified"] = False

        merged_rows: list[dict[str, Any]] = []
        for rack_num, grp in visits_out.groupby("rack_number", sort=True):
            grp_rows = [
                r.to_dict()
                for _, r in grp.sort_values("visit_number", kind="mergesort").iterrows()
            ]
            if not grp_rows:
                continue

            # When active_player_idx is available, merge consecutive same-player visits in a rack
            # so only genuine player flips become turn-ending candidates.
            if has_active_idx:
                collapsed: list[dict[str, Any]] = []
                for row_dict in grp_rows:
                    if not collapsed:
                        collapsed.append(row_dict)
                        continue
                    prev = collapsed[-1]
                    prev_p = str(prev["player"]).strip() if _is_non_empty(prev["player"]) else ""
                    cur_p = str(row_dict["player"]).strip() if _is_non_empty(row_dict["player"]) else ""
                    if prev_p and cur_p and prev_p == cur_p:
                        prev["end_shot_id"] = row_dict["end_shot_id"]
                        prev["end_t_sec"] = row_dict["end_t_sec"]
                        prev_sc = int(prev["shot_count"]) if _is_non_empty(prev["shot_count"]) else 0
                        cur_sc = int(row_dict["shot_count"]) if _is_non_empty(row_dict["shot_count"]) else 0
                        prev["shot_count"] = prev_sc + cur_sc
                        prev["turn_end_shot_id"] = row_dict["turn_end_shot_id"] or row_dict["end_shot_id"]
                        prev["turn_end_t_strike"] = row_dict["turn_end_t_strike"]
                        prev["turn_end_t_settle"] = row_dict["turn_end_t_settle"]
                        prev["verified"] = False
                        prev["notes"] = _append_note(prev["notes"], "auto_scorebug_inferred")
                    else:
                        collapsed.append(row_dict)
                grp_rows = collapsed

            # When no turn arrows exist (e.g. Moroccan WEQ streams) and shots_df provides
            # estimated_balls_potted, segment each rack's shots into visits directly:
            # keep >= 1.0 potting shots merged inside the active visit, and split/end a visit
            # on any non-final shot with estimated_balls_potted == 0.0 or NaN/uncertain.
            elif has_est_potted and shots_df is not None and not shots_df.empty:
                base_row = grp_rows[0]
                rack_match_id = str(base_row.get("match_id", "")).strip()
                rack_shots_df = shots_df.copy()
                if rack_match_id and "match_id" in rack_shots_df.columns:
                    filtered_rs = rack_shots_df[
                        rack_shots_df["match_id"].astype(str).str.strip() == rack_match_id
                    ]
                    if not filtered_rs.empty:
                        rack_shots_df = filtered_rs
                rack_shots_df = rack_shots_df.sort_values(
                    ["t_strike", "shot_id"], kind="mergesort"
                ).reset_index(drop=True)

                start_times = [
                    float(r["start_t_sec"])
                    for r in grp_rows
                    if _is_non_empty(r.get("start_t_sec"))
                ]
                end_times = [
                    float(r["end_t_sec"])
                    for r in grp_rows
                    if _is_non_empty(r.get("end_t_sec"))
                ]
                if start_times and end_times:
                    r_t0 = min(start_times) - 1e-3
                    r_t1 = max(end_times) + 1e-3
                    rack_shots_df = rack_shots_df[
                        (rack_shots_df["t_strike"].astype(float) >= r_t0)
                        & (rack_shots_df["t_strike"].astype(float) <= r_t1)
                    ].reset_index(drop=True)

                if not rack_shots_df.empty:
                    segments: list[list[pd.Series]] = []
                    cur_seg: list[pd.Series] = []
                    n_rs = len(rack_shots_df)
                    for s_pos in range(n_rs):
                        srow = rack_shots_df.iloc[s_pos]
                        cur_seg.append(srow)
                        is_last_in_rack = s_pos == n_rs - 1
                        if is_last_in_rack:
                            segments.append(cur_seg)
                            cur_seg = []
                            continue

                        est_raw = srow.get("estimated_balls_potted")
                        est_num: float | None = None
                        if _is_non_empty(est_raw):
                            try:
                                est_num = float(est_raw)
                            except (TypeError, ValueError):
                                est_num = None
                        is_clear_pot = est_num is not None and est_num >= 1.0
                        if not is_clear_pot:
                            segments.append(cur_seg)
                            cur_seg = []

                    rebuilt: list[dict[str, Any]] = []
                    for seg_idx, seg_shots in enumerate(segments, start=1):
                        first_s = seg_shots[0]
                        last_s = seg_shots[-1]
                        s_strike = float(last_s["t_strike"])
                        s_settle = max(float(last_s["t_settle"]), s_strike)
                        first_yt_t = (
                            float(first_s["youtube_t_sec"])
                            if "youtube_t_sec" in first_s and _is_non_empty(first_s["youtube_t_sec"])
                            else base_row.get("youtube_t_sec")
                        )
                        first_yt_url = (
                            str(first_s["youtube_url"])
                            if "youtube_url" in first_s and _is_non_empty(first_s["youtube_url"])
                            else base_row.get("youtube_url", "")
                        )
                        new_dict = dict(base_row)
                        new_dict["visit_number"] = seg_idx
                        new_dict["start_shot_id"] = str(first_s["shot_id"]).strip()
                        new_dict["end_shot_id"] = str(last_s["shot_id"]).strip()
                        new_dict["start_t_sec"] = round(float(first_s["t_strike"]), 3)
                        new_dict["end_t_sec"] = round(s_settle, 3)
                        new_dict["shot_count"] = len(seg_shots)
                        new_dict["is_break_visit"] = seg_idx == 1
                        new_dict["ended_with_pot"] = None
                        new_dict["ended_with_non_pot_turn_end"] = None
                        new_dict["turn_end_shot_id"] = str(last_s["shot_id"]).strip()
                        new_dict["turn_end_t_strike"] = round(s_strike, 3)
                        new_dict["turn_end_t_settle"] = round(s_settle, 3)
                        new_dict["youtube_t_sec"] = (
                            round(float(first_yt_t), 3) if _is_non_empty(first_yt_t) else None
                        )
                        new_dict["youtube_url"] = first_yt_url
                        new_dict["verified"] = False
                        new_dict["notes"] = _append_note(
                            new_dict.get("notes"), "auto_scorebug_inferred"
                        )
                        rebuilt.append(new_dict)
                    grp_rows = rebuilt

            last_pos = len(grp_rows) - 1
            for new_visit_num, row_dict in enumerate(grp_rows, start=1):
                row_dict["visit_number"] = new_visit_num
                end_sid = (
                    str(row_dict["turn_end_shot_id"]).strip()
                    if _is_non_empty(row_dict["turn_end_shot_id"])
                    else (
                        str(row_dict["end_shot_id"]).strip()
                        if _is_non_empty(row_dict["end_shot_id"])
                        else ""
                    )
                )
                is_non_final = (new_visit_num - 1) < last_pos
                next_player_diff = False
                if is_non_final:
                    cur_p = str(row_dict["player"]).strip() if _is_non_empty(row_dict["player"]) else ""
                    nxt_raw = grp_rows[new_visit_num]["player"]
                    nxt_p = str(nxt_raw).strip() if _is_non_empty(nxt_raw) else ""
                    if cur_p and nxt_p and cur_p != nxt_p:
                        next_player_diff = True

                # Populate/clamp turn-end timestamps from shot_map when available.
                if end_sid:
                    row_dict["turn_end_shot_id"] = end_sid
                    if end_sid in shot_map:
                        srow = shot_map[end_sid]
                        s_strike = float(srow["t_strike"])
                        s_settle = max(float(srow["t_settle"]), s_strike)
                        if not _is_non_empty(row_dict["turn_end_t_strike"]):
                            row_dict["turn_end_t_strike"] = s_strike
                        if not _is_non_empty(row_dict["turn_end_t_settle"]):
                            row_dict["turn_end_t_settle"] = s_settle
                        else:
                            cur_strike = (
                                float(row_dict["turn_end_t_strike"])
                                if _is_non_empty(row_dict["turn_end_t_strike"])
                                else s_strike
                            )
                            if float(row_dict["turn_end_t_settle"]) < cur_strike:
                                row_dict["turn_end_t_settle"] = cur_strike

                mark_turn_end = False
                if has_active_idx:
                    # Trust actual turn-arrow flips when available.
                    if next_player_diff or (
                        is_non_final
                        and not (
                            _is_non_empty(row_dict["player"])
                            and _is_non_empty(grp_rows[new_visit_num]["player"])
                        )
                    ):
                        mark_turn_end = True
                elif has_est_potted and end_sid in shot_map:
                    est_val = shot_map[end_sid].get("estimated_balls_potted")
                    est_num = None
                    if _is_non_empty(est_val):
                        try:
                            est_num = float(est_val)
                        except (TypeError, ValueError):
                            est_num = None
                    if est_num is not None and est_num >= 1.0:
                        row_dict["ended_with_pot"] = True
                        row_dict["ended_with_non_pot_turn_end"] = False
                        row_dict["verified"] = False
                        row_dict["notes"] = _append_note(
                            row_dict["notes"], "auto_scorebug_inferred"
                        )
                    elif is_non_final:
                        # Skip single-shot dry breaks so breaks aren't sent to the tactical rubric.
                        is_single_dry_break = (
                            new_visit_num == 1
                            and int(row_dict.get("shot_count") or 0) == 1
                        )
                        if not is_single_dry_break:
                            mark_turn_end = True
                elif is_non_final or next_player_diff:
                    mark_turn_end = True

                if mark_turn_end:
                    row_dict["ended_with_non_pot_turn_end"] = True
                    row_dict["verified"] = False
                    row_dict["notes"] = _append_note(
                        row_dict["notes"], "auto_scorebug_inferred"
                    )

                merged_rows.append(row_dict)

        visits_out = pd.DataFrame(merged_rows, columns=VISIT_SKELETON_COLUMNS)

    # 2. Populate racks: breaker, winner, break_outcome, rack_and_dish, reverse_dish.
    if not racks_out.empty:
        racks_out = racks_out.sort_values(
            ["rack_number", "break_t_sec"], kind="mergesort"
        ).reset_index(drop=True)
        num_racks = len(racks_out)
        score_events: list[tuple[int, float, int]] = []
        if has_score_changes:
            sc_indices = sb.index[sb["score_changed"].map(_as_bool_or_none).eq(True)].tolist()
            for sc_idx in sc_indices:
                t_score = float(sb.at[sc_idx, "t_sec"])
                sl_cur = sb.at[sc_idx, "score_left"]
                sr_cur = sb.at[sc_idx, "score_right"]
                if pd.isna(sl_cur) or pd.isna(sr_cur):
                    continue
                prev_rows = sb.iloc[:sc_idx]
                prev_valid = prev_rows[
                    prev_rows["score_left"].notna() & prev_rows["score_right"].notna()
                ]
                if prev_valid.empty:
                    continue
                prev_last = prev_valid.iloc[-1]
                left_inc = (int(sl_cur) - int(prev_last["score_left"])) >= 1
                right_inc = (int(sr_cur) - int(prev_last["score_right"])) >= 1
                if left_inc and not right_inc:
                    score_events.append((sc_idx, t_score, 0))
                elif right_inc and not left_inc:
                    score_events.append((sc_idx, t_score, 1))

        used_sc_indices: set[int] = set()

        for r_pos in range(num_racks):
            rrow = racks_out.iloc[r_pos]
            rack_num = int(rrow["rack_number"])
            rack_start = float(rrow["break_t_sec"]) if _is_non_empty(rrow["break_t_sec"]) else 0.0
            next_rack_start = (
                float(racks_out.iloc[r_pos + 1]["break_t_sec"])
                if r_pos + 1 < num_racks and _is_non_empty(racks_out.iloc[r_pos + 1]["break_t_sec"])
                else float("inf")
            )

            rack_visits = (
                visits_out[visits_out["rack_number"] == rack_num].sort_values(
                    "visit_number", kind="mergesort"
                )
                if not visits_out.empty
                else pd.DataFrame(columns=VISIT_SKELETON_COLUMNS)
            )

            rack_end_vals = (
                pd.to_numeric(rack_visits["end_t_sec"], errors="coerce").dropna()
                if not rack_visits.empty and "end_t_sec" in rack_visits.columns
                else pd.Series(dtype=float)
            )
            rack_end = (
                float(rack_end_vals.max())
                if not rack_end_vals.empty
                else (next_rack_start if np.isfinite(next_rack_start) else rack_start)
            )

            breaker = ""
            if not rack_visits.empty and _is_non_empty(rack_visits.iloc[0]["player"]):
                breaker = str(rack_visits.iloc[0]["player"]).strip()
            elif has_active_idx:
                win = sb[
                    (sb["t_sec"].astype(float) >= rack_start)
                    & (sb["t_sec"].astype(float) <= rack_start + 10.0)
                ]
                valid_ap = win["active_player_idx"].dropna().astype(int)
                if not valid_ap.empty:
                    breaker = player_names[int(valid_ap.mode().iloc[0])]

            if breaker:
                racks_out.at[r_pos, "breaker"] = breaker
                racks_out.at[r_pos, "verified"] = False
                racks_out.at[r_pos, "notes"] = _append_note(
                    racks_out.at[r_pos, "notes"], "auto_scorebug_inferred"
                )

            if score_events:
                upper_bound = max(rack_end, next_rack_start if np.isfinite(next_rack_start) else rack_end) + 45.0
                if np.isfinite(next_rack_start):
                    upper_bound = min(upper_bound, next_rack_start + 45.0)
                candidates = [
                    ev
                    for ev in score_events
                    if ev[0] not in used_sc_indices and rack_start <= ev[1] <= upper_bound
                ]
                if candidates:
                    # Prefer event at/after rack end and closest to rack_end.
                    chosen = min(
                        candidates,
                        key=lambda ev: (0 if ev[1] >= rack_end - 5.0 else 1, abs(ev[1] - rack_end)),
                    )
                    used_sc_indices.add(chosen[0])
                    winner = player_names[chosen[2]]

                    racks_out.at[r_pos, "winner"] = winner
                    racks_out.at[r_pos, "is_completed_frame"] = True
                    racks_out.at[r_pos, "is_legal_break"] = True

                    v1_shots = 0
                    if not rack_visits.empty and _is_non_empty(rack_visits.iloc[0]["shot_count"]):
                        v1_shots = int(rack_visits.iloc[0]["shot_count"])
                    racks_out.at[r_pos, "break_outcome"] = (
                        "wet_legal" if v1_shots >= 2 else "dry_legal"
                    )

                    # If rack has only 1 visit and breaker is empty while winner is known,
                    # populate breaker and that visit's player.
                    if not breaker and len(rack_visits) == 1:
                        breaker = winner
                        racks_out.at[r_pos, "breaker"] = winner
                        only_v_idx = rack_visits.index[0]
                        visits_out.at[only_v_idx, "player"] = winner
                        visits_out.at[only_v_idx, "verified"] = False
                        visits_out.at[only_v_idx, "notes"] = _append_note(
                            visits_out.at[only_v_idx, "notes"], "auto_scorebug_inferred"
                        )

                    if breaker:
                        is_rad = (winner == breaker) and (len(rack_visits) == 1)
                        racks_out.at[r_pos, "rack_and_dish"] = bool(is_rad)

                        is_rev = False
                        if winner != breaker and not rack_visits.empty:
                            winner_visits = rack_visits[
                                rack_visits["player"].astype(str).str.strip() == winner
                            ]
                            last_visit_num = int(rack_visits.iloc[-1]["visit_number"])
                            if (
                                len(winner_visits) == 1
                                and int(winner_visits.iloc[0]["visit_number"]) == last_visit_num
                            ):
                                is_rev = True
                        racks_out.at[r_pos, "reverse_dish"] = bool(is_rev)
                        if is_rev:
                            racks_out.at[r_pos, "reverse_dish_player"] = winner
                            racks_out.at[r_pos, "balls_remaining_at_visit_start"] = 7
                            racks_out.at[r_pos, "had_ball_in_hand"] = False

                    racks_out.at[r_pos, "verified"] = False
                    racks_out.at[r_pos, "notes"] = _append_note(
                        racks_out.at[r_pos, "notes"], "auto_scorebug_inferred"
                    )

    return racks_out[RACK_SKELETON_COLUMNS], visits_out[VISIT_SKELETON_COLUMNS]


def generate_rack_skeleton_template(
    shots_df: pd.DataFrame,
    break_proposals_df: pd.DataFrame,
    match_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Build a human-verifiable Rack Skeleton CSV template from break proposals."""
    match_id = str(match_cfg.get("match_id", ""))
    cohort = str(match_cfg.get("cohort", ""))
    shot_clock_regime = str(
        match_cfg.get("shot_clock_regime") or match_cfg.get("shot_clock_status") or "unconfirmed"
    )
    youtube_id = str(match_cfg.get("youtube_id", ""))
    source_offset_sec = float(match_cfg.get("source_offset_sec", 0.0) or 0.0)

    if break_proposals_df is None or break_proposals_df.empty:
        if shots_df is None or shots_df.empty:
            return pd.DataFrame(columns=RACK_SKELETON_COLUMNS)
        match_shots = shots_df.copy()
        if match_id and "match_id" in match_shots.columns:
            filtered = match_shots[match_shots["match_id"].astype(str) == match_id]
            if not filtered.empty:
                match_shots = filtered
        first_shot = match_shots.sort_values(["t_strike", "shot_id"], kind="mergesort").iloc[0]
        break_t_sec = float(first_shot["t_strike"])
        yt_t_sec = float(
            first_shot["youtube_t_sec"]
            if "youtube_t_sec" in first_shot and _is_non_empty(first_shot["youtube_t_sec"])
            else source_offset_sec + break_t_sec
        )
        yt_url = (
            str(first_shot["youtube_url"])
            if "youtube_url" in first_shot and _is_non_empty(first_shot["youtube_url"])
            else _format_youtube_url(youtube_id, yt_t_sec)
        )
        return pd.DataFrame(
            [
                {
                    "match_id": match_id or str(first_shot.get("match_id", "")),
                    "cohort": cohort,
                    "rack_number": 1,
                    "breaker": "",
                    "winner": "",
                    "break_shot_id": str(first_shot["shot_id"]),
                    "break_t_sec": round(break_t_sec, 3),
                    "break_outcome": "",
                    "is_legal_break": None,
                    "is_completed_frame": None,
                    "eight_ball_on_break_respotted": None,
                    "rack_and_dish": None,
                    "reverse_dish": None,
                    "reverse_dish_player": "",
                    "balls_remaining_at_visit_start": None,
                    "had_ball_in_hand": None,
                    "shot_clock_regime": shot_clock_regime,
                    "youtube_t_sec": round(yt_t_sec, 3),
                    "youtube_url": yt_url,
                    "verified": False,
                    "notes": "fallback_single_rack_no_break_detected",
                }
            ],
            columns=RACK_SKELETON_COLUMNS,
        )

    ordered = break_proposals_df.copy()
    if match_id and "match_id" in ordered.columns:
        filtered = ordered[ordered["match_id"].astype(str) == match_id]
        if not filtered.empty:
            ordered = filtered
    ordered = ordered.sort_values("t_strike", kind="mergesort").reset_index(drop=True)

    shot_lookup: dict[str, pd.Series] = {}
    if shots_df is not None and not shots_df.empty and "shot_id" in shots_df.columns:
        shot_lookup = {str(r["shot_id"]): r for _, r in shots_df.iterrows()}

    rows: list[dict[str, Any]] = []
    for rack_num, prop in enumerate(ordered.itertuples(index=False), start=1):
        shot_id = str(getattr(prop, "shot_id", ""))
        break_t_sec = float(getattr(prop, "t_strike", 0.0))
        yt_t_sec = float(getattr(prop, "youtube_t_sec", source_offset_sec + break_t_sec))
        yt_url = str(getattr(prop, "youtube_url", "") or "")
        if not yt_url and shot_id in shot_lookup:
            yt_url = str(shot_lookup[shot_id].get("youtube_url", "") or "")
        if not yt_url:
            yt_url = _format_youtube_url(youtube_id, yt_t_sec)

        rows.append(
            {
                "match_id": match_id or str(getattr(prop, "match_id", "")),
                "cohort": cohort,
                "rack_number": rack_num,
                "breaker": "",
                "winner": "",
                "break_shot_id": shot_id,
                "break_t_sec": round(break_t_sec, 3),
                "break_outcome": "",
                "is_legal_break": None,
                "is_completed_frame": None,
                "eight_ball_on_break_respotted": None,
                "rack_and_dish": None,
                "reverse_dish": None,
                "reverse_dish_player": "",
                "balls_remaining_at_visit_start": None,
                "had_ball_in_hand": None,
                "shot_clock_regime": shot_clock_regime,
                "youtube_t_sec": round(yt_t_sec, 3),
                "youtube_url": yt_url,
                "verified": False,
                "notes": "",
            }
        )

    return pd.DataFrame(rows, columns=RACK_SKELETON_COLUMNS)


def generate_visit_skeleton_template(
    shots_df: pd.DataFrame,
    racks_df: pd.DataFrame,
    hud_proposals_df: pd.DataFrame | None,
    match_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Build a human-verifiable Visit Skeleton CSV template from racks and HUD cuts.

    Within each rack window (from ``break_t_sec`` up to the next rack's
    ``break_t_sec``), shots are partitioned at proposed HUD transition times.
    When ``hud_proposals_df`` is empty or ``None`` (no broadcast HUD), each rack
    starts with a single coarse visit spanning all shots in that rack.
    """
    match_id = str(match_cfg.get("match_id", ""))
    cohort = str(match_cfg.get("cohort", ""))
    shot_clock_regime = str(
        match_cfg.get("shot_clock_regime") or match_cfg.get("shot_clock_status") or "unconfirmed"
    )
    youtube_id = str(match_cfg.get("youtube_id", ""))
    source_offset_sec = float(match_cfg.get("source_offset_sec", 0.0) or 0.0)

    if shots_df is None or shots_df.empty or racks_df is None or racks_df.empty:
        return pd.DataFrame(columns=VISIT_SKELETON_COLUMNS)

    match_shots = shots_df.copy()
    if match_id and "match_id" in match_shots.columns:
        filtered = match_shots[match_shots["match_id"].astype(str) == match_id]
        if not filtered.empty:
            match_shots = filtered
    match_shots = match_shots.sort_values(["t_strike", "shot_id"], kind="mergesort").reset_index(
        drop=True
    )

    match_racks = racks_df.copy()
    if match_id and "match_id" in match_racks.columns:
        filtered = match_racks[match_racks["match_id"].astype(str) == match_id]
        if not filtered.empty:
            match_racks = filtered
    match_racks = match_racks.sort_values(["rack_number", "break_t_sec"], kind="mergesort").reset_index(
        drop=True
    )

    hud_times: list[float] = []
    if hud_proposals_df is not None and not hud_proposals_df.empty and "t_sec" in hud_proposals_df.columns:
        hud_times = sorted(float(t) for t in hud_proposals_df["t_sec"].dropna().tolist())

    rows: list[dict[str, Any]] = []
    num_racks = len(match_racks)

    for idx in range(num_racks):
        rack_row = match_racks.iloc[idx]
        rack_number = int(rack_row["rack_number"])
        rack_start = float(rack_row["break_t_sec"])
        rack_end = (
            float(match_racks.iloc[idx + 1]["break_t_sec"])
            if idx + 1 < num_racks
            else float("inf")
        )

        # Include shots from just before break_t_sec (floating point tolerance) to next break.
        rack_shots = match_shots[
            (match_shots["t_strike"].astype(float) >= rack_start - 1e-6)
            & (match_shots["t_strike"].astype(float) < rack_end - 1e-6)
        ].reset_index(drop=True)

        if rack_shots.empty:
            continue

        split_points = [t for t in hud_times if rack_start < t < rack_end]
        segments: list[pd.DataFrame] = []
        seg_start = rack_start - 1e-6
        for sp in split_points:
            seg = rack_shots[
                (rack_shots["t_strike"].astype(float) >= seg_start)
                & (rack_shots["t_strike"].astype(float) < sp)
            ]
            if not seg.empty:
                segments.append(seg)
            seg_start = sp
        tail = rack_shots[rack_shots["t_strike"].astype(float) >= seg_start]
        if not tail.empty:
            segments.append(tail)

        for visit_num, seg in enumerate(segments, start=1):
            first_shot = seg.iloc[0]
            last_shot = seg.iloc[-1]
            start_t = float(first_shot["t_strike"])
            end_t = float(last_shot["t_settle"])
            yt_t_sec = float(
                first_shot["youtube_t_sec"]
                if "youtube_t_sec" in first_shot and _is_non_empty(first_shot["youtube_t_sec"])
                else source_offset_sec + start_t
            )
            yt_url = (
                str(first_shot["youtube_url"])
                if "youtube_url" in first_shot and _is_non_empty(first_shot["youtube_url"])
                else _format_youtube_url(youtube_id, yt_t_sec)
            )

            rows.append(
                {
                    "match_id": match_id or str(rack_row.get("match_id", "")),
                    "cohort": cohort or str(rack_row.get("cohort", "")),
                    "rack_number": rack_number,
                    "visit_number": visit_num,
                    "player": "",
                    "shot_clock_regime": shot_clock_regime or str(rack_row.get("shot_clock_regime", "")),
                    "start_shot_id": str(first_shot["shot_id"]),
                    "end_shot_id": str(last_shot["shot_id"]),
                    "start_t_sec": round(start_t, 3),
                    "end_t_sec": round(end_t, 3),
                    "shot_count": int(len(seg)),
                    "balls_remaining_at_visit_start": None,
                    "had_ball_in_hand": None,
                    "is_break_visit": visit_num == 1,
                    "is_open_table_clearance": None,
                    "ended_with_pot": None,
                    "ended_with_foul": None,
                    "ended_with_non_pot_turn_end": None,
                    "turn_end_shot_id": str(last_shot["shot_id"]),
                    "turn_end_t_strike": round(float(last_shot["t_strike"]), 3),
                    "turn_end_t_settle": round(
                        max(float(last_shot["t_settle"]), float(last_shot["t_strike"])), 3
                    ),
                    "youtube_t_sec": round(yt_t_sec, 3),
                    "youtube_url": yt_url,
                    "verified": False,
                    "notes": "",
                }
            )

    if not rows:
        return pd.DataFrame(columns=VISIT_SKELETON_COLUMNS)

    return pd.DataFrame(rows, columns=VISIT_SKELETON_COLUMNS)


def save_skeleton_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist a skeleton DataFrame to UTF-8 CSV with LF line endings."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, lineterminator="\n", encoding="utf-8")
    return out_path


def load_skeleton_csv(
    path: str | Path,
    required_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load a skeleton CSV and optionally verify required columns are present."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Skeleton CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if required_columns:
        _require_columns(df, required_columns, str(csv_path))
    return df


def validate_rack_skeleton(racks_df: pd.DataFrame) -> list[str]:
    """Validate International 8-Ball Rules invariants on a rack skeleton table.

    Returns a list of error messages (empty list indicates a valid table).
    """
    errors: list[str] = []
    missing = [col for col in RACK_SKELETON_COLUMNS if col not in racks_df.columns]
    if missing:
        errors.append(f"Missing required rack skeleton columns: {missing}")
        return errors

    if racks_df.empty:
        return errors

    seen_keys: set[tuple[str, Any]] = set()
    for idx, row in racks_df.iterrows():
        label = f"row {idx} (match={row['match_id']}, rack={row['rack_number']})"
        key = (str(row["match_id"]), row["rack_number"])
        if key in seen_keys:
            errors.append(f"{label}: duplicate (match_id, rack_number)")
        seen_keys.add(key)

        break_outcome = (
            str(row["break_outcome"]).strip() if _is_non_empty(row["break_outcome"]) else ""
        )
        is_legal = _as_bool_or_none(row["is_legal_break"])
        is_completed = _as_bool_or_none(row["is_completed_frame"])
        is_rad = _as_bool_or_none(row["rack_and_dish"])
        is_rev = _as_bool_or_none(row["reverse_dish"])
        had_bih = _as_bool_or_none(row["had_ball_in_hand"])
        balls_rem = row["balls_remaining_at_visit_start"]

        if break_outcome and break_outcome not in VALID_BREAK_OUTCOMES:
            errors.append(
                f"{label}: invalid break_outcome '{break_outcome}' "
                f"(expected one of {VALID_BREAK_OUTCOMES})"
            )

        if break_outcome == "illegal_3pt_rerack":
            if is_legal is True:
                errors.append(f"{label}: illegal_3pt_rerack cannot have is_legal_break=True")
            if is_completed is True:
                errors.append(f"{label}: illegal_3pt_rerack cannot have is_completed_frame=True")
            if is_rad is True:
                errors.append(f"{label}: illegal_3pt_rerack cannot have rack_and_dish=True")
            if is_rev is True:
                errors.append(f"{label}: illegal_3pt_rerack cannot have reverse_dish=True")

        if break_outcome in ("wet_legal", "dry_legal") and is_legal is False:
            errors.append(f"{label}: break_outcome='{break_outcome}' conflicts with is_legal_break=False")

        if is_rad is True:
            if is_legal is False:
                errors.append(f"{label}: rack_and_dish=True cannot have is_legal_break=False")
            if is_completed is False:
                errors.append(f"{label}: rack_and_dish=True cannot have is_completed_frame=False")

        if is_rev is True:
            if not _is_non_empty(balls_rem):
                errors.append(
                    f"{label}: reverse_dish=True requires non-null balls_remaining_at_visit_start"
                )
            else:
                try:
                    balls_num = float(balls_rem)
                    if balls_num <= 0:
                        errors.append(
                            f"{label}: reverse_dish=True requires balls_remaining_at_visit_start > 0"
                        )
                except (TypeError, ValueError):
                    errors.append(
                        f"{label}: reverse_dish=True requires numeric balls_remaining_at_visit_start"
                    )
            if had_bih is None:
                errors.append(
                    f"{label}: reverse_dish=True requires boolean had_ball_in_hand (True/False)"
                )

    return errors


def validate_visit_skeleton(visits_df: pd.DataFrame) -> list[str]:
    """Validate structural and timing invariants on a visit skeleton table.

    Returns a list of error messages (empty list indicates a valid table).
    """
    errors: list[str] = []
    missing = [col for col in VISIT_SKELETON_COLUMNS if col not in visits_df.columns]
    if missing:
        errors.append(f"Missing required visit skeleton columns: {missing}")
        return errors

    if visits_df.empty:
        return errors

    seen_keys: set[tuple[str, Any, Any]] = set()
    for idx, row in visits_df.iterrows():
        label = (
            f"row {idx} (match={row['match_id']}, rack={row['rack_number']}, "
            f"visit={row['visit_number']})"
        )
        key = (str(row["match_id"]), row["rack_number"], row["visit_number"])
        if key in seen_keys:
            errors.append(f"{label}: duplicate (match_id, rack_number, visit_number)")
        seen_keys.add(key)

        if _is_non_empty(row["shot_count"]):
            try:
                if int(row["shot_count"]) < 0:
                    errors.append(f"{label}: shot_count must be >= 0")
            except (TypeError, ValueError):
                errors.append(f"{label}: shot_count must be an integer")

        ended_pot = _as_bool_or_none(row["ended_with_pot"])
        ended_non_pot = _as_bool_or_none(row["ended_with_non_pot_turn_end"])

        if ended_non_pot is True:
            if ended_pot is True:
                errors.append(
                    f"{label}: ended_with_non_pot_turn_end=True conflicts with ended_with_pot=True"
                )
            if not (_is_non_empty(row["turn_end_shot_id"]) or _is_non_empty(row["end_shot_id"])):
                errors.append(
                    f"{label}: ended_with_non_pot_turn_end=True requires turn_end_shot_id"
                )
            if _is_non_empty(row["turn_end_t_strike"]) and _is_non_empty(row["turn_end_t_settle"]):
                try:
                    t_strike = float(row["turn_end_t_strike"])
                    t_settle = float(row["turn_end_t_settle"])
                    if t_settle < t_strike:
                        errors.append(
                            f"{label}: turn_end_t_settle ({t_settle}) < turn_end_t_strike ({t_strike})"
                        )
                except (TypeError, ValueError):
                    errors.append(f"{label}: turn_end_t_strike/t_settle must be numeric")

    return errors


def extract_turn_ending_non_pot_candidates(
    visits_df: pd.DataFrame,
    shots_df: pd.DataFrame,
    require_verified: bool = True,
    allow_auto_fallback: bool = False,
) -> pd.DataFrame:
    """Join turn-ending non-pot visits to ``shots_df`` for clip export.

    By default (``require_verified=True, allow_auto_fallback=False``) returns
    only verified rows with ``ended_with_non_pot_turn_end == True``.

    When ``require_verified=False`` or ``allow_auto_fallback=True`` (and no
    verified turn-ending rows exist):
    1. Selects rows with ``ended_with_non_pot_turn_end == True`` regardless of
       ``verified``.
    2. If still empty, falls back to every visit with a non-empty
       ``turn_end_shot_id`` or ``end_shot_id`` (excluding single-shot break
       visits when other candidates exist).
    """
    _require_columns(
        visits_df,
        [
            "match_id",
            "cohort",
            "rack_number",
            "visit_number",
            "player",
            "verified",
            "ended_with_non_pot_turn_end",
            "turn_end_shot_id",
            "end_shot_id",
        ],
        "visits_df",
    )
    _require_columns(shots_df, ["shot_id", "t_strike", "t_settle"], "shots_df")

    if visits_df.empty:
        return pd.DataFrame(columns=CANDIDATE_CLIP_COLUMNS)

    selected_frames: list[pd.DataFrame] = []
    for _match_id, m_visits in visits_df.groupby("match_id", sort=False):
        verified_mask = m_visits["verified"].map(_as_bool_or_none).eq(True)
        non_pot_mask = m_visits["ended_with_non_pot_turn_end"].map(_as_bool_or_none).eq(True)

        m_selected = pd.DataFrame(columns=m_visits.columns)
        if require_verified:
            m_selected = m_visits[verified_mask & non_pot_mask].copy()

        if m_selected.empty and (not require_verified or allow_auto_fallback):
            m_selected = m_visits[non_pot_mask].copy()

        if m_selected.empty and (not require_verified or allow_auto_fallback):
            has_shot_id = m_visits["turn_end_shot_id"].map(_is_non_empty) | m_visits[
                "end_shot_id"
            ].map(_is_non_empty)
            with_shot = m_visits[has_shot_id].copy()
            if not with_shot.empty:
                if "is_break_visit" in with_shot.columns and "shot_count" in with_shot.columns:
                    single_break_mask = with_shot["is_break_visit"].map(_as_bool_or_none).eq(
                        True
                    ) & pd.to_numeric(with_shot["shot_count"], errors="coerce").eq(1)
                    non_single_break = with_shot[~single_break_mask]
                    m_selected = non_single_break if not non_single_break.empty else with_shot
                else:
                    m_selected = with_shot

        if not m_selected.empty:
            selected_frames.append(m_selected)

    if not selected_frames:
        return pd.DataFrame(columns=CANDIDATE_CLIP_COLUMNS)

    selected = pd.concat(selected_frames, ignore_index=True)

    shot_map = {str(r["shot_id"]): r for _, r in shots_df.iterrows()}
    rows: list[dict[str, Any]] = []
    missing_shots: list[str] = []

    for _, visit in selected.iterrows():
        shot_id = (
            str(visit["turn_end_shot_id"]).strip()
            if _is_non_empty(visit["turn_end_shot_id"])
            else str(visit["end_shot_id"]).strip()
        )
        if not shot_id or shot_id not in shot_map:
            missing_shots.append(shot_id or "<empty>")
            continue

        shot = shot_map[shot_id]
        t_strike = float(shot["t_strike"])
        t_settle = float(shot["t_settle"])
        source_offset_sec = float(
            shot["source_offset_sec"]
            if "source_offset_sec" in shot and _is_non_empty(shot["source_offset_sec"])
            else 0.0
        )
        youtube_id = (
            str(shot["youtube_id"])
            if "youtube_id" in shot and _is_non_empty(shot["youtube_id"])
            else ""
        )
        yt_t_sec = float(
            shot["youtube_t_sec"]
            if "youtube_t_sec" in shot and _is_non_empty(shot["youtube_t_sec"])
            else visit.get("youtube_t_sec", source_offset_sec + t_strike)
        )
        yt_url = (
            str(shot["youtube_url"])
            if "youtube_url" in shot and _is_non_empty(shot["youtube_url"])
            else (
                str(visit["youtube_url"])
                if _is_non_empty(visit.get("youtube_url"))
                else _format_youtube_url(youtube_id, yt_t_sec)
            )
        )

        rows.append(
            {
                "source_shot_id": shot_id,
                "match_id": str(visit["match_id"]),
                "cohort": str(visit["cohort"]),
                "player": str(visit["player"]) if _is_non_empty(visit["player"]) else "",
                "rack_number": int(visit["rack_number"]),
                "visit_number": int(visit["visit_number"]),
                "t_strike": t_strike,
                "t_settle": t_settle,
                "source_offset_sec": source_offset_sec,
                "youtube_id": youtube_id,
                "youtube_t_sec": yt_t_sec,
                "youtube_url": yt_url,
            }
        )

    if missing_shots:
        raise ValueError(
            f"Turn-ending non-pot shot IDs missing from shots_df: {missing_shots}"
        )

    return pd.DataFrame(rows, columns=CANDIDATE_CLIP_COLUMNS)


def enrich_shots_with_skeleton(
    shots_df: pd.DataFrame,
    racks_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    allow_unverified: bool = False,
) -> pd.DataFrame:
    """Enrich per-shot kinematics telemetry with rack & visit metadata.

    Matches shots per ``match_id`` to rows in ``visits_df`` using the
    chronological ``start_shot_id``..``end_shot_id`` span when both IDs exist in
    the match shot table, falling back to ``t_strike`` within
    ``[start_t_sec - 1e-3, end_t_sec + 1e-3]``.

    When ``allow_unverified=False`` (default), only rows with
    ``verified == True`` are used. When ``allow_unverified=True``, verified rows
    are preferred per match if present, otherwise all auto-populated visits for
    that match are used.

    Attaches ``cohort``, ``shot_clock_regime``, ``rack_number``, ``rack_id``
    (``"{match_id}__rack_{rack_number}"``), ``visit_number``, ``player``,
    1-based ``shot_index_in_visit``, and ``is_break_shot``.
    """
    _require_columns(shots_df, ["match_id", "shot_id", "t_strike"], "shots_df")

    enriched = shots_df.copy()
    if "cohort" not in enriched.columns:
        enriched["cohort"] = ""
    if "shot_clock_regime" not in enriched.columns:
        enriched["shot_clock_regime"] = ""
    enriched["rack_number"] = pd.Series([None] * len(enriched), index=enriched.index, dtype="object")
    enriched["rack_id"] = ""
    enriched["visit_number"] = pd.Series([None] * len(enriched), index=enriched.index, dtype="object")
    if "player" not in enriched.columns:
        enriched["player"] = ""
    enriched["shot_index_in_visit"] = pd.Series(
        [None] * len(enriched), index=enriched.index, dtype="object"
    )
    enriched["is_break_shot"] = False

    if enriched.empty:
        return enriched

    break_shot_ids: set[tuple[str, str]] = set()
    if (
        racks_df is not None
        and not racks_df.empty
        and "match_id" in racks_df.columns
        and "break_shot_id" in racks_df.columns
    ):
        for _, rrow in racks_df.iterrows():
            if _is_non_empty(rrow["break_shot_id"]):
                break_shot_ids.add((str(rrow["match_id"]), str(rrow["break_shot_id"]).strip()))

    if visits_df is None or visits_df.empty:
        for orig_idx, srow in enriched.iterrows():
            key = (str(srow["match_id"]), str(srow["shot_id"]).strip())
            if key in break_shot_ids:
                enriched.at[orig_idx, "is_break_shot"] = True
        return enriched

    _require_columns(visits_df, ["match_id", "rack_number", "visit_number"], "visits_df")

    all_visits = visits_df.copy()
    has_verified_col = "verified" in all_visits.columns
    if has_verified_col:
        all_visits["_is_verified"] = all_visits["verified"].map(_as_bool_or_none).eq(True)
    else:
        all_visits["_is_verified"] = False

    for match_id, match_shots in enriched.groupby("match_id", sort=False):
        match_id_str = str(match_id)
        match_visits = all_visits[all_visits["match_id"].astype(str) == match_id_str]
        if match_visits.empty:
            continue

        if has_verified_col:
            verified_only = match_visits[match_visits["_is_verified"]]
            if not verified_only.empty:
                match_visits = verified_only
            elif not allow_unverified:
                continue
        elif not allow_unverified:
            continue

        ordered = match_shots.sort_values(["t_strike", "shot_id"], kind="mergesort")
        ordered_indices = ordered.index.tolist()
        ordered_shot_ids = [str(s).strip() for s in ordered["shot_id"].tolist()]
        ordered_t_strikes = ordered["t_strike"].astype(float).tolist()
        shot_id_to_pos = {sid: pos for pos, sid in enumerate(ordered_shot_ids)}

        match_visits = match_visits.sort_values(
            ["rack_number", "visit_number"], kind="mergesort"
        )

        for _, vrow in match_visits.iterrows():
            start_sid = (
                str(vrow["start_shot_id"]).strip()
                if "start_shot_id" in vrow and _is_non_empty(vrow["start_shot_id"])
                else ""
            )
            end_sid = (
                str(vrow["end_shot_id"]).strip()
                if "end_shot_id" in vrow and _is_non_empty(vrow["end_shot_id"])
                else ""
            )

            matched_positions: list[int] = []
            if start_sid in shot_id_to_pos and end_sid in shot_id_to_pos:
                p0 = shot_id_to_pos[start_sid]
                p1 = shot_id_to_pos[end_sid]
                lo, hi = (p0, p1) if p0 <= p1 else (p1, p0)
                matched_positions = list(range(lo, hi + 1))
            elif (
                "start_t_sec" in vrow
                and "end_t_sec" in vrow
                and _is_non_empty(vrow["start_t_sec"])
                and _is_non_empty(vrow["end_t_sec"])
            ):
                t_start = float(vrow["start_t_sec"]) - 1e-3
                t_end = float(vrow["end_t_sec"]) + 1e-3
                matched_positions = [
                    pos
                    for pos, t_val in enumerate(ordered_t_strikes)
                    if t_start <= t_val <= t_end
                ]

            if not matched_positions:
                continue

            rack_num = int(vrow["rack_number"])
            visit_num = int(vrow["visit_number"])
            rack_id = f"{match_id_str}__rack_{rack_num}"
            cohort_val = (
                str(vrow["cohort"])
                if "cohort" in vrow and _is_non_empty(vrow["cohort"])
                else ""
            )
            regime_val = (
                str(vrow["shot_clock_regime"])
                if "shot_clock_regime" in vrow and _is_non_empty(vrow["shot_clock_regime"])
                else ""
            )
            player_val = (
                str(vrow["player"])
                if "player" in vrow and _is_non_empty(vrow["player"])
                else ""
            )
            is_break_visit = (
                _as_bool_or_none(vrow["is_break_visit"]) is True
                if "is_break_visit" in vrow
                else False
            )

            for shot_idx_in_visit, pos in enumerate(matched_positions, start=1):
                orig_idx = ordered_indices[pos]
                sid = ordered_shot_ids[pos]
                if cohort_val:
                    enriched.at[orig_idx, "cohort"] = cohort_val
                if regime_val:
                    enriched.at[orig_idx, "shot_clock_regime"] = regime_val
                enriched.at[orig_idx, "rack_number"] = rack_num
                enriched.at[orig_idx, "rack_id"] = rack_id
                enriched.at[orig_idx, "visit_number"] = visit_num
                if player_val:
                    enriched.at[orig_idx, "player"] = player_val
                enriched.at[orig_idx, "shot_index_in_visit"] = shot_idx_in_visit
                if ((match_id_str, sid) in break_shot_ids) or (
                    is_break_visit and shot_idx_in_visit == 1
                ):
                    enriched.at[orig_idx, "is_break_shot"] = True

    if break_shot_ids:
        for orig_idx, srow in enriched.iterrows():
            key = (str(srow["match_id"]), str(srow["shot_id"]).strip())
            if key in break_shot_ids:
                enriched.at[orig_idx, "is_break_shot"] = True

    return enriched
