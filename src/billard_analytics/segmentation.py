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
        candidate_mask = stillness_ok & energy_ok & blobs_ok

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
        return pd.DataFrame(columns=RACK_SKELETON_COLUMNS)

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
                    "turn_end_t_settle": round(float(last_shot["t_settle"]), 3),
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
) -> pd.DataFrame:
    """Join verified turn-ending non-pot visits to ``shots_df`` for clip export."""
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

    verified_mask = visits_df["verified"].map(_as_bool_or_none).eq(True)
    non_pot_mask = visits_df["ended_with_non_pot_turn_end"].map(_as_bool_or_none).eq(True)
    selected = visits_df[verified_mask & non_pot_mask].copy()

    if selected.empty:
        return pd.DataFrame(columns=CANDIDATE_CLIP_COLUMNS)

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
) -> pd.DataFrame:
    """Enrich per-shot kinematics telemetry with verified rack & visit metadata.

    Matches shots per ``match_id`` to verified rows in ``visits_df`` using the
    chronological ``start_shot_id``..``end_shot_id`` span when both IDs exist in
    the match shot table, falling back to ``t_strike`` within
    ``[start_t_sec - 1e-3, end_t_sec + 1e-3]``.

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

    verified_visits = visits_df.copy()
    if "verified" in verified_visits.columns:
        verified_mask = verified_visits["verified"].map(_as_bool_or_none).eq(True)
        verified_visits = verified_visits[verified_mask]

    if not verified_visits.empty:
        for match_id, match_shots in enriched.groupby("match_id", sort=False):
            match_id_str = str(match_id)
            match_visits = verified_visits[verified_visits["match_id"].astype(str) == match_id_str]
            if match_visits.empty:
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
