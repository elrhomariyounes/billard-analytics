"""Blinded, muted, HUD-masked clip export and review-bundle generation.

Implements the blinded adjudication pipeline from ``docs/DIRECTION.md``:
- Exact 8–12s clip windows: ``[max(0.0, t_strike - 4.0), min(t_settle + 2.0, t_strike + 8.0)]``
- Muted (``-an``), HUD-masked (``drawbox``), browser-ready H.264/``yuv420p`` clips.
- Shuffled opaque IDs (``clip_0001.mp4``, ...) with 15–20% spaced duplicate
  injection for intra-rater Cohen's kappa.
- Hard guard preventing private unblinding keys from ever being written inside
  a Git repository working tree.
"""

from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

PUBLIC_QUEUE_COLUMNS: list[str] = [
    "clip_id",
    "filename",
    "duration_sec",
]

PRIVATE_UNBLINDING_COLUMNS: list[str] = [
    "clip_id",
    "filename",
    "canonical_event_id",
    "source_shot_id",
    "is_duplicate",
    "duplicate_of_clip_id",
    "match_id",
    "cohort",
    "player",
    "rack_number",
    "visit_number",
    "t_strike",
    "t_settle",
    "clip_start_sec",
    "clip_end_sec",
    "source_offset_sec",
    "youtube_id",
    "youtube_t_sec",
    "youtube_url",
]


def compute_clip_window(
    t_strike: float,
    t_settle: float,
    video_duration_sec: float | None = None,
    pre_strike_sec: float = 4.0,
    post_settle_sec: float = 2.0,
    max_post_strike_sec: float = 8.0,
) -> tuple[float, float]:
    """Compute the exact blinded review clip window ``(start_sec, end_sec)``.

    By default implements:
    ``[max(0.0, t_strike - 4.0), min(t_settle + 2.0, t_strike + 8.0)]``
    clamped to ``video_duration_sec`` when provided.
    """
    strike = float(t_strike)
    settle = float(t_settle)
    start = max(0.0, strike - float(pre_strike_sec))
    end = min(settle + float(post_settle_sec), strike + float(max_post_strike_sec))

    if video_duration_sec is not None:
        dur = float(video_duration_sec)
        if dur <= 0.0:
            raise ValueError(f"video_duration_sec must be > 0, got {video_duration_sec}")
        end = min(end, dur)
        start = min(start, dur)

    if end <= start:
        raise ValueError(
            f"Computed clip window is empty or inverted: start={start}, end={end} "
            f"(t_strike={t_strike}, t_settle={t_settle})"
        )

    return (start, end)


def build_hud_mask_filter(hud_masks_px: list[dict[str, Any]] | None) -> str | None:
    """Build a chained ffmpeg ``drawbox`` filter string for opaque black HUD masks."""
    if not hud_masks_px:
        return None

    filters: list[str] = []
    for idx, mask in enumerate(hud_masks_px):
        for key in ("x", "y", "w", "h"):
            if key not in mask:
                raise ValueError(f"HUD mask at index {idx} is missing required key '{key}'")
        x, y, w, h = int(mask["x"]), int(mask["y"]), int(mask["w"]), int(mask["h"])
        if w <= 0 or h <= 0:
            raise ValueError(f"HUD mask at index {idx} must have positive w and h (got {w}x{h})")
        filters.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=black@1.0:t=fill")

    return ",".join(filters)


def build_export_clip_command(
    video_path: str | Path,
    output_mp4: str | Path,
    clip_start_sec: float,
    clip_end_sec: float,
    hud_masks_px: list[dict[str, Any]] | None = None,
    crf: int = 22,
    preset: str = "veryfast",
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build the ffmpeg command for exporting a muted, HUD-masked H.264 clip."""
    start = float(clip_start_sec)
    end = float(clip_end_sec)
    if start < 0.0:
        raise ValueError(f"clip_start_sec must be >= 0, got {clip_start_sec}")
    if end <= start:
        raise ValueError(f"clip_end_sec ({end}) must be > clip_start_sec ({start})")

    duration = end - start
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.3f}",
        "-an",
    ]

    vf = build_hud_mask_filter(hud_masks_px)
    if vf is not None:
        cmd.extend(["-vf", vf])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            str(preset),
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )
    return cmd


def export_blinded_clip(
    video_path: str | Path,
    output_mp4: str | Path,
    clip_start_sec: float,
    clip_end_sec: float,
    hud_masks_px: list[dict[str, Any]] | None = None,
    crf: int = 22,
    preset: str = "veryfast",
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Export a single muted (``-an``), HUD-masked browser-compatible MP4 clip."""
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_export_clip_command(
        video_path=video_path,
        output_mp4=out_path,
        clip_start_sec=clip_start_sec,
        clip_end_sec=clip_end_sec,
        hud_masks_px=hud_masks_px,
        crf=crf,
        preset=preset,
        ffmpeg_bin=ffmpeg_bin,
    )
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_path


def _has_min_spacing(items: list[dict[str, Any]], min_spacing: int) -> bool:
    """Return True if every duplicate pair is separated by at least ``min_spacing``."""
    last_pos: dict[str, int] = {}
    for pos, item in enumerate(items):
        evt_id = item["canonical_event_id"]
        if evt_id in last_pos and (pos - last_pos[evt_id]) < min_spacing:
            return False
        last_pos[evt_id] = pos
    return True


def _shuffle_with_spacing(
    items: list[dict[str, Any]],
    min_spacing: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Deterministically shuffle items while separating duplicate pairs."""
    if len(items) <= 1 or min_spacing <= 1:
        ordered = list(items)
        rng.shuffle(ordered)
        return ordered

    # First try pure random shuffles for strong uniform randomization.
    for _ in range(250):
        candidate = list(items)
        rng.shuffle(candidate)
        if _has_min_spacing(candidate, min_spacing):
            return candidate

    # Fall back to deterministic constructive placement, relaxing spacing only if impossible.
    originals = [it for it in items if not it["is_duplicate"]]
    duplicates = [it for it in items if it["is_duplicate"]]

    for target_spacing in range(min_spacing, 0, -1):
        ordered = list(originals)
        rng.shuffle(ordered)
        dups = list(duplicates)
        rng.shuffle(dups)

        placed = True
        for dup in dups:
            evt_id = dup["canonical_event_id"]
            orig_pos = next(
                i for i, existing in enumerate(ordered) if existing["canonical_event_id"] == evt_id
            )
            valid_slots = [
                slot
                for slot in range(len(ordered) + 1)
                if ((slot - orig_pos) if slot > orig_pos else (orig_pos + 1 - slot))
                >= target_spacing
            ]
            if not valid_slots:
                placed = False
                break
            ordered.insert(rng.choice(valid_slots), dup)

        if placed and _has_min_spacing(ordered, target_spacing):
            return ordered

    fallback = list(items)
    rng.shuffle(fallback)
    return fallback


def plan_blinded_review_queue(
    candidates_df: pd.DataFrame,
    duplicate_rate: float = 0.18,
    min_spacing: int = 5,
    seed: int = 42,
    id_prefix: str = "clip_",
    allow_custom_rate: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a shuffled opaque-ID review queue with spaced duplicate injection.

    Enforces ``0.15 <= duplicate_rate <= 0.20`` unless ``allow_custom_rate=True``.
    Returns ``(public_queue_df, private_unblinding_df)`` where ``public_queue_df``
    contains ONLY ``["clip_id", "filename", "duration_sec"]``.
    """
    if not allow_custom_rate and not (0.15 <= duplicate_rate <= 0.20):
        raise ValueError(
            f"duplicate_rate must be between 0.15 and 0.20 (got {duplicate_rate}). "
            "Pass allow_custom_rate=True to override for unit tests."
        )
    if duplicate_rate < 0.0 or duplicate_rate > 1.0:
        raise ValueError(f"duplicate_rate must be in [0.0, 1.0], got {duplicate_rate}")
    if min_spacing < 1:
        raise ValueError(f"min_spacing must be >= 1, got {min_spacing}")

    if candidates_df.empty:
        return (
            pd.DataFrame(columns=PUBLIC_QUEUE_COLUMNS),
            pd.DataFrame(columns=PRIVATE_UNBLINDING_COLUMNS),
        )

    rng = random.Random(seed)
    canonical_items: list[dict[str, Any]] = []

    for idx, (_, row) in enumerate(candidates_df.iterrows(), start=1):
        t_strike = float(row["t_strike"])
        t_settle = float(row["t_settle"])
        if (
            "clip_start_sec" in row
            and "clip_end_sec" in row
            and pd.notna(row["clip_start_sec"])
            and pd.notna(row["clip_end_sec"])
        ):
            clip_start = float(row["clip_start_sec"])
            clip_end = float(row["clip_end_sec"])
        else:
            clip_start, clip_end = compute_clip_window(t_strike, t_settle)

        source_shot_id = str(row.get("source_shot_id", row.get("shot_id", "")))
        canonical_items.append(
            {
                "canonical_event_id": f"evt_{idx:04d}",
                "source_shot_id": source_shot_id,
                "is_duplicate": False,
                "match_id": str(row.get("match_id", "")),
                "cohort": str(row.get("cohort", "")),
                "player": str(row.get("player", "")),
                "rack_number": int(row["rack_number"]) if pd.notna(row.get("rack_number")) else None,
                "visit_number": int(row["visit_number"]) if pd.notna(row.get("visit_number")) else None,
                "t_strike": t_strike,
                "t_settle": t_settle,
                "clip_start_sec": clip_start,
                "clip_end_sec": clip_end,
                "source_offset_sec": float(row["source_offset_sec"])
                if pd.notna(row.get("source_offset_sec"))
                else 0.0,
                "youtube_id": str(row.get("youtube_id", "")),
                "youtube_t_sec": float(row["youtube_t_sec"])
                if pd.notna(row.get("youtube_t_sec"))
                else float(row.get("source_offset_sec", 0.0) or 0.0) + t_strike,
                "youtube_url": str(row.get("youtube_url", "")),
            }
        )

    n = len(canonical_items)
    if n >= 2 and duplicate_rate > 0.0:
        n_dup = min(n, max(1, round(n * duplicate_rate)))
    else:
        n_dup = 0

    dup_sources = rng.sample(canonical_items, k=n_dup) if n_dup > 0 else []
    duplicate_items = [{**src, "is_duplicate": True} for src in dup_sources]

    ordered_items = _shuffle_with_spacing(
        items=canonical_items + duplicate_items,
        min_spacing=min_spacing,
        rng=rng,
    )

    # First pass: assign opaque clip IDs and record canonical event -> original clip_id.
    original_clip_id_by_event: dict[str, str] = {}
    for pos, item in enumerate(ordered_items, start=1):
        clip_id = f"{id_prefix}{pos:04d}"
        item["clip_id"] = clip_id
        item["filename"] = f"{clip_id}.mp4"
        if not item["is_duplicate"]:
            original_clip_id_by_event[item["canonical_event_id"]] = clip_id

    public_rows: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []

    for item in ordered_items:
        duration_sec = round(float(item["clip_end_sec"]) - float(item["clip_start_sec"]), 3)
        public_rows.append(
            {
                "clip_id": item["clip_id"],
                "filename": item["filename"],
                "duration_sec": duration_sec,
            }
        )
        dup_of = (
            original_clip_id_by_event[item["canonical_event_id"]]
            if item["is_duplicate"]
            else ""
        )
        private_rows.append(
            {
                "clip_id": item["clip_id"],
                "filename": item["filename"],
                "canonical_event_id": item["canonical_event_id"],
                "source_shot_id": item["source_shot_id"],
                "is_duplicate": item["is_duplicate"],
                "duplicate_of_clip_id": dup_of,
                "match_id": item["match_id"],
                "cohort": item["cohort"],
                "player": item["player"],
                "rack_number": item["rack_number"],
                "visit_number": item["visit_number"],
                "t_strike": item["t_strike"],
                "t_settle": item["t_settle"],
                "clip_start_sec": item["clip_start_sec"],
                "clip_end_sec": item["clip_end_sec"],
                "source_offset_sec": item["source_offset_sec"],
                "youtube_id": item["youtube_id"],
                "youtube_t_sec": item["youtube_t_sec"],
                "youtube_url": item["youtube_url"],
            }
        )

    public_queue_df = pd.DataFrame(public_rows, columns=PUBLIC_QUEUE_COLUMNS)
    private_unblinding_df = pd.DataFrame(private_rows, columns=PRIVATE_UNBLINDING_COLUMNS)
    return public_queue_df, private_unblinding_df


def is_path_inside_git_repo(path: str | Path) -> bool:
    """Return True if ``path`` lies inside any Git repository working tree."""
    resolved = Path(path).expanduser().resolve(strict=False)
    for parent in (resolved, *resolved.parents):
        if (parent / ".git").exists():
            return True
    return False


def assert_path_outside_git_repo(path: str | Path) -> Path:
    """Ensure ``path`` is outside any Git repository working tree.

    Raises ``ValueError`` before any file is written if a caller tries to store
    a private unblinding key inside a Git repo.
    """
    resolved = Path(path).expanduser().resolve(strict=False)
    if is_path_inside_git_repo(resolved):
        raise ValueError(
            f"Refusing to write private unblinding key inside a Git repository: {resolved}"
        )
    return resolved


def export_review_bundle(
    candidates_df: pd.DataFrame,
    match_video_map: dict[str, str | Path],
    match_hud_masks_map: dict[str, list[dict[str, Any]] | None],
    bundle_dir: str | Path,
    private_key_path: str | Path,
    duplicate_rate: float = 0.18,
    min_spacing: int = 5,
    seed: int = 42,
    reviewer_html_src: str | Path | None = None,
    dry_run: bool = False,
    allow_custom_rate: bool = False,
    crf: int = 22,
    preset: str = "veryfast",
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Generate a complete blinded review bundle and external private key.

    Validates that ``private_key_path`` is strictly outside any Git repository
    BEFORE creating directories or writing any files.
    """
    resolved_key_path = assert_path_outside_git_repo(private_key_path)

    public_queue_df, private_unblinding_df = plan_blinded_review_queue(
        candidates_df=candidates_df,
        duplicate_rate=duplicate_rate,
        min_spacing=min_spacing,
        seed=seed,
        allow_custom_rate=allow_custom_rate,
    )

    out_dir = Path(bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_key_path.parent.mkdir(parents=True, exist_ok=True)

    review_queue_csv = out_dir / "review_queue.csv"
    public_queue_df.to_csv(review_queue_csv, index=False, lineterminator="\n", encoding="utf-8")
    private_unblinding_df.to_csv(
        resolved_key_path, index=False, lineterminator="\n", encoding="utf-8"
    )

    copied_html: Path | None = None
    if reviewer_html_src is not None:
        html_src = Path(reviewer_html_src)
        if not html_src.exists():
            raise FileNotFoundError(f"Reviewer HTML not found: {html_src}")
        copied_html = out_dir / html_src.name
        shutil.copy2(html_src, copied_html)

    exported_clips = 0
    if not dry_run:
        for _, row in private_unblinding_df.iterrows():
            match_id = str(row["match_id"])
            if match_id not in match_video_map:
                raise KeyError(f"Missing video path in match_video_map for match_id='{match_id}'")
            video_path = match_video_map[match_id]
            hud_masks = match_hud_masks_map.get(match_id) if match_hud_masks_map else None
            output_mp4 = out_dir / str(row["filename"])
            export_blinded_clip(
                video_path=video_path,
                output_mp4=output_mp4,
                clip_start_sec=float(row["clip_start_sec"]),
                clip_end_sec=float(row["clip_end_sec"]),
                hud_masks_px=hud_masks,
                crf=crf,
                preset=preset,
                ffmpeg_bin=ffmpeg_bin,
            )
            exported_clips += 1

    canonical_count = int((~private_unblinding_df["is_duplicate"]).sum()) if not private_unblinding_df.empty else 0
    duplicate_count = int(private_unblinding_df["is_duplicate"].sum()) if not private_unblinding_df.empty else 0

    return {
        "bundle_dir": str(out_dir),
        "review_queue_csv": str(review_queue_csv),
        "private_key_path": str(resolved_key_path),
        "total_clips": int(len(public_queue_df)),
        "canonical_events": canonical_count,
        "duplicate_clips": duplicate_count,
        "exported_clips": exported_clips,
        "dry_run": bool(dry_run),
        "reviewer_html": str(copied_html) if copied_html is not None else None,
    }
