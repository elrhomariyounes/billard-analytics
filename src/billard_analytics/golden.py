"""Phase 2.0 Golden 10-Rack Ground Truth schemas, validators, and Gate 2.0 evaluator.

Provides:
- Locked CSV column schemas for ``ten_rack_golden_truth.csv`` (rack level) and
  ``ten_rack_shots_truth.csv`` (shot level).
- Header-only template generator (never fabricates match timestamps).
- Strict International 8-Ball Rules relational validator checking visit-parity
  alternation, Rack & Dish / Reverse Dish consistency, ball-count monotonicity
  (<= 7 per group, <= 1 black modulo break respot), and YouTube ``?t=...s``
  offset back-mapping.
- Fast (< 50 ms CPU) ``evaluate_gate_2_0(...)`` combining 4-match geometric
  calibration checks, ``config/matches.yaml`` rule-readiness checks, and
  10-rack golden bench validation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import yaml

from billard_analytics import calibration

GOLDEN_RACK_COLUMNS: list[str] = [
    "match_id",
    "cohort",
    "rack_number",
    "slice_start_offset_sec",
    "break_t_sec",
    "end_t_sec",
    "breaker",
    "winner",
    "break_outcome",
    "is_legal_break",
    "is_completed_frame",
    "eight_ball_on_break_respotted",
    "frame_end_type",
    "rack_and_dish",
    "reverse_dish",
    "reverse_dish_player",
    "balls_remaining_at_visit_start",
    "had_ball_in_hand_on_reverse_dish",
    "total_shots",
    "total_visits",
    "shot_clock_regime",
    "break_format_observed",
    "youtube_t_sec",
    "youtube_url",
    "notes",
]

GOLDEN_SHOT_COLUMNS: list[str] = [
    "shot_uid",
    "match_id",
    "cohort",
    "rack_number",
    "visit_number",
    "shot_in_rack",
    "shot_in_visit",
    "player",
    "t_strike",
    "is_break",
    "is_pot",
    "own_balls_potted",
    "opp_balls_potted",
    "black_potted",
    "cue_scratched",
    "had_ball_in_hand",
    "is_non_winning_visit_end",
    "tactical_category_truth",
    "is_soft_containing_safety",
    "youtube_t_sec",
    "youtube_url",
    "notes",
]

VALID_BREAK_OUTCOMES: frozenset[str] = frozenset(
    {
        "wet_legal",
        "dry_legal",
        "scratch_or_foul",
        "illegal_3pt_rerack",
    }
)

VALID_FRAME_END_TYPES: frozenset[str] = frozenset(
    {
        "legal_8ball",
        "foul_8ball",
        "concession",
        "rerack_3pt",
        "rerack_stalemate",
    }
)

VALID_TACTICAL_CATEGORIES: frozenset[str] = frozenset(
    {
        "unforced_pot_miss",
        "intentional_safety",
        "intentional_snooker",
        "two_way_shot",
        "forced_escape_unclassifiable",
    }
)

VALID_BREAK_FORMATS: frozenset[str] = frozenset(
    {
        "alternating",
        "winner_breaks",
        "loser_breaks",
    }
)

REQUIRED_GOLDEN_MATCH_RACKS: dict[str, int] = {
    "uk_up_masters_2026_final": 5,
    "ma_weq3_final": 5,
}

DEFAULT_RACKS_PATH: Path = Path("data/golden/ten_rack_golden_truth.csv")
DEFAULT_SHOTS_PATH: Path = Path("data/golden/ten_rack_shots_truth.csv")
DEFAULT_MATCHES_CONFIG_PATH: Path = Path("config/matches.yaml")

_YT_T_PARAM_RE = re.compile(r"^(\d+)s?$")

__all__ = [
    "GOLDEN_RACK_COLUMNS",
    "GOLDEN_SHOT_COLUMNS",
    "VALID_BREAK_OUTCOMES",
    "VALID_FRAME_END_TYPES",
    "VALID_TACTICAL_CATEGORIES",
    "VALID_BREAK_FORMATS",
    "REQUIRED_GOLDEN_MATCH_RACKS",
    "DEFAULT_RACKS_PATH",
    "DEFAULT_SHOTS_PATH",
    "DEFAULT_MATCHES_CONFIG_PATH",
    "build_youtube_timestamp_url",
    "write_golden_templates",
    "load_golden_racks",
    "load_golden_shots",
    "validate_config_rule_readiness",
    "validate_golden_bench",
    "evaluate_gate_2_0",
    "format_gate_2_0_report",
]


def _is_non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    if pd.isna(value):
        return False
    if isinstance(value, str) and value.strip() == "":
        return False
    return True


def _as_str(value: Any) -> str:
    if not _is_non_empty(value):
        return ""
    return str(value).strip()


def _as_bool(value: Any) -> bool | None:
    if not _is_non_empty(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        if int(value) in (0, 1):
            return bool(int(value))
        return None
    if isinstance(value, (float, np.floating)):
        if value in (0.0, 1.0):
            return bool(int(value))
        return None
    norm = str(value).strip().lower()
    if norm in ("true", "1", "yes", "y"):
        return True
    if norm in ("false", "0", "no", "n"):
        return False
    return None


def _as_int(value: Any) -> int | None:
    if not _is_non_empty(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(fval) or abs(fval - round(fval)) > 1e-6:
        return None
    return int(round(fval))


def _as_float(value: Any) -> float | None:
    if not _is_non_empty(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    return fval if np.isfinite(fval) else None


def build_youtube_timestamp_url(youtube_id: str, youtube_t_sec: float) -> str:
    """Format a clickable ``https://www.youtube.com/watch?v=...&t=...s`` URL."""
    yt_id = str(youtube_id or "").strip()
    if not yt_id or not np.isfinite(youtube_t_sec):
        return ""
    t_int = max(0, int(round(float(youtube_t_sec))))
    return f"https://www.youtube.com/watch?v={yt_id}&t={t_int}s"


def _parse_youtube_url(url: str) -> tuple[str | None, int | None]:
    """Extract ``(video_id, t_sec)`` from a YouTube timestamp URL."""
    text = _as_str(url)
    if not text:
        return None, None
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https"):
        return None, None
    host = (parsed.netloc or "").lower()
    if "youtube.com" not in host and "youtu.be" not in host:
        return None, None

    qs = parse_qs(parsed.query)
    vid: str | None = None
    if "v" in qs and qs["v"]:
        vid = qs["v"][0].strip()
    elif "youtu.be" in host:
        seg = parsed.path.strip("/").split("/")[0]
        vid = seg or None

    t_val: int | None = None
    if "t" in qs and qs["t"]:
        m = _YT_T_PARAM_RE.match(qs["t"][0].strip())
        if m:
            t_val = int(m.group(1))
    return vid, t_val


def write_golden_templates(
    golden_dir: str | Path = Path("data/golden"),
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Create header-only CSV templates for the 10-rack golden ground truth."""
    out_dir = Path(golden_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    racks_path = out_dir / "ten_rack_golden_truth.csv"
    shots_path = out_dir / "ten_rack_shots_truth.csv"

    if overwrite or not racks_path.exists():
        pd.DataFrame(columns=GOLDEN_RACK_COLUMNS).to_csv(racks_path, index=False)
    if overwrite or not shots_path.exists():
        pd.DataFrame(columns=GOLDEN_SHOT_COLUMNS).to_csv(shots_path, index=False)
    return racks_path, shots_path


def load_golden_racks(path: str | Path = DEFAULT_RACKS_PATH) -> pd.DataFrame:
    """Load ``ten_rack_golden_truth.csv`` and verify all locked columns exist."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Golden racks CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, keep_default_na=True)
    missing = [col for col in GOLDEN_RACK_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Golden racks CSV {csv_path} is missing required columns: {missing}")
    return df


def load_golden_shots(path: str | Path = DEFAULT_SHOTS_PATH) -> pd.DataFrame:
    """Load ``ten_rack_shots_truth.csv`` and verify all locked columns exist."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Golden shots CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, keep_default_na=True)
    missing = [col for col in GOLDEN_SHOT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Golden shots CSV {csv_path} is missing required columns: {missing}")
    return df


def _load_matches_yaml(path: str | Path = DEFAULT_MATCHES_CONFIG_PATH) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Matches config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "matches" not in data:
        raise ValueError(f"Invalid matches config structure in {cfg_path}")
    return data


def validate_config_rule_readiness(
    matches_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit ``config/matches.yaml`` for Gate 2.0 rule & geometry metadata readiness.

    Flags unconfirmed Moroccan ``break_format`` entries and unverified UK
    ``shot_clock_regime`` entries (``uk_shot_clock_verify_exact``) until
    confirmed via Notebook 05.
    """
    issues: list[str] = []
    per_match: dict[str, dict[str, Any]] = {}

    geom_defaults = matches_cfg.get("phase2_geometry_defaults")
    has_geom_defaults = isinstance(geom_defaults, Mapping) and all(
        k in geom_defaults
        for k in (
            "metric_canonical_size",
            "physical_table_mm",
            "ball_radius_mm",
            "native_crop_pad_px",
        )
    )
    if not has_geom_defaults:
        issues.append("config/matches.yaml is missing complete phase2_geometry_defaults.")

    matches = matches_cfg.get("matches") or {}
    for mid, mcfg in matches.items():
        m_issues: list[str] = []
        break_fmt = _as_str(mcfg.get("break_format"))
        clock_regime = _as_str(mcfg.get("shot_clock_regime"))
        clock_status = _as_str(mcfg.get("shot_clock_status"))
        frame_size = mcfg.get("frame_size_px")
        palette = _as_str(mcfg.get("ball_set_palette"))

        if not break_fmt or break_fmt.lower() == "unconfirmed" or break_fmt not in VALID_BREAK_FORMATS:
            m_issues.append(f"{mid}: break_format is '{break_fmt or 'missing'}' (must be verified in Notebook 05)")

        if (
            not clock_regime
            or "verify_exact" in clock_regime.lower()
            or "verify_exact" in clock_status.lower()
        ):
            m_issues.append(
                f"{mid}: shot_clock_regime='{clock_regime}' / status='{clock_status}' still pending exact verification"
            )

        if not (isinstance(frame_size, Sequence) and len(frame_size) == 2):
            m_issues.append(f"{mid}: missing frame_size_px")

        if not palette:
            m_issues.append(f"{mid}: missing ball_set_palette")

        per_match[mid] = {
            "passed": len(m_issues) == 0,
            "break_format": break_fmt,
            "shot_clock_regime": clock_regime,
            "shot_clock_status": clock_status,
            "frame_size_px": list(frame_size) if isinstance(frame_size, Sequence) else None,
            "ball_set_palette": palette,
            "issues": m_issues,
        }
        issues.extend(m_issues)

    return {
        "passed": len(issues) == 0,
        "has_phase2_geometry_defaults": has_geom_defaults,
        "per_match": per_match,
        "issues": issues,
    }


def validate_golden_bench(
    racks_df: pd.DataFrame,
    shots_df: pd.DataFrame,
    *,
    matches_cfg: Mapping[str, Any] | None = None,
    required_match_racks: Mapping[str, int] | None = None,
    youtube_offset_tol_sec: float = 0.5,
    youtube_url_tol_sec: int = 2,
    min_shots_warning_threshold: int = 100,
) -> dict[str, Any]:
    """Validate rack-level and shot-level golden ground truth tables.

    Enforces schema completeness, 5+5 consecutive rack coverage, valid players,
    exact YouTube ``?t=...s`` offset back-mapping, relational rack-to-shot counts,
    International 8-Ball strict 1-visit alternation (Visit-Parity Law),
    Rack & Dish / Reverse Dish definitions, and monotonic ball counts
    (``<= 7`` per color group, ``<= 1`` black modulo break respot).
    """
    errors: list[str] = []
    warnings: list[str] = []

    req_racks = dict(required_match_racks or REQUIRED_GOLDEN_MATCH_RACKS)
    matches_map: Mapping[str, Any] = (matches_cfg or {}).get("matches", {})

    # 1. Column presence
    missing_rack_cols = [c for c in GOLDEN_RACK_COLUMNS if c not in racks_df.columns]
    missing_shot_cols = [c for c in GOLDEN_SHOT_COLUMNS if c not in shots_df.columns]
    if missing_rack_cols:
        errors.append(f"racks_df missing columns: {missing_rack_cols}")
    if missing_shot_cols:
        errors.append(f"shots_df missing columns: {missing_shot_cols}")
    if missing_rack_cols or missing_shot_cols:
        return {
            "passed": False,
            "errors": errors,
            "warnings": warnings,
            "summary": {
                "logged_racks_total": int(len(racks_df)),
                "required_racks_total": int(sum(req_racks.values())),
                "logged_shots_total": int(len(shots_df)),
                "per_match_racks": {m: 0 for m in req_racks},
                "per_match_shots": {m: 0 for m in req_racks},
            },
        }

    # 2. Coverage counts (honestly report 0/10 when templates are empty)
    per_match_racks: dict[str, int] = {}
    per_match_shots: dict[str, int] = {}
    for mid, req_n in req_racks.items():
        n_r = int((racks_df["match_id"].astype(str) == mid).sum()) if len(racks_df) else 0
        n_s = int((shots_df["match_id"].astype(str) == mid).sum()) if len(shots_df) else 0
        per_match_racks[mid] = n_r
        per_match_shots[mid] = n_s
        if n_r != req_n:
            errors.append(
                f"Match '{mid}' has {n_r}/{req_n} logged golden racks (exact {req_n} consecutive racks required)."
            )

    if len(racks_df) == 0:
        if len(shots_df) > 0:
            errors.append(f"Found {len(shots_df)} orphan shot rows while racks_df is empty.")
        return {
            "passed": False,
            "errors": errors,
            "warnings": warnings,
            "summary": {
                "logged_racks_total": 0,
                "required_racks_total": int(sum(req_racks.values())),
                "logged_shots_total": int(len(shots_df)),
                "per_match_racks": per_match_racks,
                "per_match_shots": per_match_shots,
            },
        }

    # 3. Duplicate shot_uid check
    if len(shots_df) > 0:
        shot_uids = shots_df["shot_uid"].astype(str).str.strip()
        if (shot_uids == "").any():
            errors.append("shots_df contains empty shot_uid values.")
        dup_uids = shot_uids[shot_uids.duplicated()].unique().tolist()
        if dup_uids:
            errors.append(f"shots_df contains duplicate shot_uid values: {dup_uids[:5]}")

    # 4. Per-match consecutive rack numbers & duplicate (match_id, rack_number) check
    rack_keys_seen: set[tuple[str, int]] = set()
    racks_by_match: dict[str, list[int]] = {}
    rack_lookup: dict[tuple[str, int], dict[str, Any]] = {}

    for idx, row in racks_df.iterrows():
        mid = _as_str(row["match_id"])
        rnum = _as_int(row["rack_number"])
        label = f"rack row {idx} ({mid} R{rnum})"

        if not mid:
            errors.append(f"{label}: empty match_id.")
            continue
        if rnum is None or rnum < 1:
            errors.append(f"{label}: rack_number must be an integer >= 1.")
            continue

        key = (mid, rnum)
        if key in rack_keys_seen:
            errors.append(f"{label}: duplicate (match_id, rack_number)={key}.")
            continue
        rack_keys_seen.add(key)
        racks_by_match.setdefault(mid, []).append(rnum)

        mcfg = matches_map.get(mid)
        valid_players: list[str] = []
        expected_cohort = ""
        expected_yt_id = ""
        if matches_map:
            if mcfg is None:
                errors.append(f"{label}: match_id '{mid}' not found in config/matches.yaml.")
            else:
                valid_players = [str(p) for p in mcfg.get("players", [])]
                expected_cohort = _as_str(mcfg.get("cohort"))
                expected_yt_id = _as_str(mcfg.get("youtube_id"))

        cohort = _as_str(row["cohort"])
        if expected_cohort and cohort != expected_cohort:
            errors.append(f"{label}: cohort '{cohort}' != config cohort '{expected_cohort}'.")

        slice_off = _as_float(row["slice_start_offset_sec"])
        break_t = _as_float(row["break_t_sec"])
        end_t = _as_float(row["end_t_sec"])
        yt_t = _as_float(row["youtube_t_sec"])
        yt_url = _as_str(row["youtube_url"])

        if slice_off is None or slice_off < 0.0:
            errors.append(f"{label}: slice_start_offset_sec must be finite >= 0.")
        if break_t is None or break_t < 0.0:
            errors.append(f"{label}: break_t_sec must be finite >= 0.")
        if end_t is None or (break_t is not None and end_t < break_t):
            errors.append(f"{label}: end_t_sec must be finite and >= break_t_sec.")

        if slice_off is not None and break_t is not None:
            expected_yt_t = slice_off + break_t
            if yt_t is None or abs(yt_t - expected_yt_t) > youtube_offset_tol_sec:
                errors.append(
                    f"{label}: youtube_t_sec={yt_t} deviates from "
                    f"slice_start_offset_sec + break_t_sec ({expected_yt_t:.3f})."
                )
        if yt_t is not None:
            parsed_vid, parsed_t = _parse_youtube_url(yt_url)
            if parsed_vid is None or parsed_t is None:
                errors.append(f"{label}: invalid youtube_url '{yt_url}' (must include video ID and &t=...s).")
            else:
                if expected_yt_id and parsed_vid != expected_yt_id:
                    errors.append(f"{label}: youtube_url video ID '{parsed_vid}' != '{expected_yt_id}'.")
                if abs(parsed_t - int(round(yt_t))) > youtube_url_tol_sec:
                    errors.append(
                        f"{label}: youtube_url t={parsed_t}s does not match youtube_t_sec={yt_t:.2f}s."
                    )

        breaker = _as_str(row["breaker"])
        winner = _as_str(row["winner"])
        break_outcome = _as_str(row["break_outcome"])
        frame_end_type = _as_str(row["frame_end_type"])
        is_legal_break = _as_bool(row["is_legal_break"])
        is_completed = _as_bool(row["is_completed_frame"])
        respotted_8 = _as_bool(row["eight_ball_on_break_respotted"])
        rack_and_dish = _as_bool(row["rack_and_dish"])
        reverse_dish = _as_bool(row["reverse_dish"])
        rd_player = _as_str(row["reverse_dish_player"])
        balls_rem_vs = _as_int(row["balls_remaining_at_visit_start"])
        bih_rd = _as_bool(row["had_ball_in_hand_on_reverse_dish"])
        total_shots = _as_int(row["total_shots"])
        total_visits = _as_int(row["total_visits"])

        if not breaker:
            errors.append(f"{label}: missing breaker.")
        elif valid_players and breaker not in valid_players:
            errors.append(f"{label}: breaker '{breaker}' not in match players {valid_players}.")

        if break_outcome not in VALID_BREAK_OUTCOMES:
            errors.append(
                f"{label}: invalid break_outcome '{break_outcome}' (allowed: {sorted(VALID_BREAK_OUTCOMES)})."
            )
        if frame_end_type not in VALID_FRAME_END_TYPES:
            errors.append(
                f"{label}: invalid frame_end_type '{frame_end_type}' (allowed: {sorted(VALID_FRAME_END_TYPES)})."
            )

        for fname, fval in (
            ("is_legal_break", is_legal_break),
            ("is_completed_frame", is_completed),
            ("eight_ball_on_break_respotted", respotted_8),
            ("rack_and_dish", rack_and_dish),
            ("reverse_dish", reverse_dish),
        ):
            if fval is None:
                errors.append(f"{label}: boolean field '{fname}' is missing or invalid.")

        if total_shots is None or total_shots < 1:
            errors.append(f"{label}: total_shots must be an integer >= 1.")
        if total_visits is None or total_visits < 1:
            errors.append(f"{label}: total_visits must be an integer >= 1.")

        # Rules consistency on rack row
        if break_outcome == "illegal_3pt_rerack":
            if is_legal_break is True:
                errors.append(f"{label}: illegal_3pt_rerack must have is_legal_break=False.")
            if is_completed is True:
                errors.append(f"{label}: illegal_3pt_rerack must have is_completed_frame=False.")
            if frame_end_type != "rerack_3pt":
                errors.append(f"{label}: illegal_3pt_rerack must have frame_end_type='rerack_3pt'.")
        elif break_outcome in ("wet_legal", "dry_legal"):
            if is_legal_break is False:
                errors.append(f"{label}: break_outcome='{break_outcome}' must have is_legal_break=True.")

        if frame_end_type in ("rerack_3pt", "rerack_stalemate"):
            if is_completed is True:
                errors.append(f"{label}: frame_end_type='{frame_end_type}' must have is_completed_frame=False.")
            if rack_and_dish is True or reverse_dish is True:
                errors.append(f"{label}: re-rack cannot be rack_and_dish or reverse_dish.")
        elif frame_end_type in ("legal_8ball", "foul_8ball", "concession"):
            if is_completed is False:
                errors.append(f"{label}: frame_end_type='{frame_end_type}' must have is_completed_frame=True.")
            if not winner:
                errors.append(f"{label}: completed frame must have a winner.")
            elif valid_players and winner not in valid_players:
                errors.append(f"{label}: winner '{winner}' not in match players {valid_players}.")

        if rack_and_dish is True and reverse_dish is True:
            errors.append(f"{label}: rack_and_dish and reverse_dish are mutually exclusive.")

        if rack_and_dish is True:
            if not is_completed or not is_legal_break or break_outcome != "wet_legal":
                errors.append(f"{label}: rack_and_dish requires completed frame and wet_legal break.")
            if winner != breaker:
                errors.append(f"{label}: rack_and_dish requires winner == breaker ('{winner}' != '{breaker}').")
            if total_visits != 1:
                errors.append(f"{label}: rack_and_dish requires total_visits == 1 (got {total_visits}).")
            if frame_end_type == "foul_8ball":
                errors.append(f"{label}: rack_and_dish cannot have frame_end_type='foul_8ball'.")

        if reverse_dish is True:
            if not is_completed or not is_legal_break:
                errors.append(f"{label}: reverse_dish requires completed frame and legal break.")
            if total_visits != 2:
                errors.append(f"{label}: reverse_dish requires total_visits == 2 (got {total_visits}).")
            if winner == breaker:
                errors.append(f"{label}: reverse_dish requires winner != breaker.")
            if rd_player != winner:
                errors.append(
                    f"{label}: reverse_dish_player '{rd_player}' must equal winner '{winner}'."
                )
            if frame_end_type == "foul_8ball":
                errors.append(f"{label}: reverse_dish cannot have frame_end_type='foul_8ball'.")
            if balls_rem_vs is None or not (1 <= balls_rem_vs <= 8):
                errors.append(
                    f"{label}: reverse_dish requires balls_remaining_at_visit_start in [1, 8] (got {balls_rem_vs})."
                )
            if bih_rd is None:
                errors.append(
                    f"{label}: reverse_dish requires boolean had_ball_in_hand_on_reverse_dish."
                )

        rack_lookup[key] = {
            "match_id": mid,
            "cohort": cohort,
            "rack_number": rnum,
            "slice_start_offset_sec": slice_off,
            "break_t_sec": break_t,
            "end_t_sec": end_t,
            "breaker": breaker,
            "winner": winner,
            "break_outcome": break_outcome,
            "is_legal_break": is_legal_break,
            "is_completed_frame": is_completed,
            "eight_ball_on_break_respotted": respotted_8,
            "frame_end_type": frame_end_type,
            "rack_and_dish": rack_and_dish,
            "reverse_dish": reverse_dish,
            "reverse_dish_player": rd_player,
            "had_ball_in_hand_on_reverse_dish": bih_rd,
            "total_shots": total_shots,
            "total_visits": total_visits,
            "valid_players": valid_players,
            "expected_yt_id": expected_yt_id,
        }

    # Verify consecutive rack numbers within every match
    for mid, rnums in racks_by_match.items():
        ordered = sorted(rnums)
        expected = list(range(ordered[0], ordered[0] + len(ordered)))
        if ordered != expected:
            errors.append(
                f"Match '{mid}' rack numbers are not consecutive: got {ordered}, expected {expected}."
            )

    # 5. Group shots by (match_id, rack_number) and check relational + International 8-Ball invariants
    shots_grouped: dict[tuple[str, int], list[tuple[int, pd.Series]]] = {}
    for sidx, srow in shots_df.iterrows():
        smid = _as_str(srow["match_id"])
        srnum = _as_int(srow["rack_number"])
        skey = (smid, srnum if srnum is not None else -1)
        if skey not in rack_lookup:
            errors.append(
                f"shot row {sidx} ({_as_str(srow['shot_uid'])}): orphan (match_id, rack_number)={skey} not in racks table."
            )
            continue
        shots_grouped.setdefault(skey, []).append((int(sidx), srow))

    soft_safeties_count = 0
    non_winning_visit_ends_count = 0

    for key, rinfo in rack_lookup.items():
        mid, rnum = key
        rlabel = f"{mid} R{rnum}"
        rshots_raw = shots_grouped.get(key, [])

        if not rshots_raw:
            errors.append(f"{rlabel}: no shot rows found in shots table.")
            continue

        # Sort by shot_in_rack (falling back to original row order)
        def _shot_sort_key(item: tuple[int, pd.Series]) -> tuple[int, int]:
            sir = _as_int(item[1]["shot_in_rack"])
            return (sir if sir is not None else 10**9, item[0])

        rshots = sorted(rshots_raw, key=_shot_sort_key)

        if rinfo["total_shots"] is not None and len(rshots) != rinfo["total_shots"]:
            errors.append(
                f"{rlabel}: rack total_shots={rinfo['total_shots']} != {len(rshots)} shot rows."
            )

        valid_players = rinfo["valid_players"]
        breaker = rinfo["breaker"]
        opponent = ""
        if len(valid_players) == 2 and breaker in valid_players:
            opponent = valid_players[1] if valid_players[0] == breaker else valid_players[0]

        prev_t_strike: float | None = None
        prev_visit_num = 0
        expected_shot_in_visit = 0
        visit_players: dict[int, str] = {}
        visit_shots_map: dict[int, list[dict[str, Any]]] = {}
        group_balls_potted: dict[str, int] = {}
        total_obj_potted = 0
        total_black_potted = 0
        post_break_black_potted = 0

        for pos, (sidx, srow) in enumerate(rshots, start=1):
            uid = _as_str(srow["shot_uid"]) or f"row_{sidx}"
            slabel = f"{rlabel} shot#{pos} ({uid})"

            sir = _as_int(srow["shot_in_rack"])
            vnum = _as_int(srow["visit_number"])
            siv = _as_int(srow["shot_in_visit"])
            player = _as_str(srow["player"])
            t_strike = _as_float(srow["t_strike"])
            is_break = _as_bool(srow["is_break"])
            is_pot = _as_bool(srow["is_pot"])
            own_pot = _as_int(srow["own_balls_potted"])
            opp_pot = _as_int(srow["opp_balls_potted"])
            blk_pot = _as_int(srow["black_potted"])
            scratched = _as_bool(srow["cue_scratched"])
            bih = _as_bool(srow["had_ball_in_hand"])
            is_nwve = _as_bool(srow["is_non_winning_visit_end"])
            tac_cat = _as_str(srow["tactical_category_truth"])
            soft_safe = _as_bool(srow["is_soft_containing_safety"])
            s_yt_t = _as_float(srow["youtube_t_sec"])
            s_yt_url = _as_str(srow["youtube_url"])

            if sir != pos:
                errors.append(f"{slabel}: shot_in_rack={sir} expected {pos}.")

            if vnum is None or vnum < 1:
                errors.append(f"{slabel}: visit_number must be >= 1.")
            else:
                if prev_visit_num == 0:
                    if vnum != 1:
                        errors.append(f"{slabel}: first shot must have visit_number=1 (got {vnum}).")
                    expected_shot_in_visit = 1
                elif vnum == prev_visit_num:
                    expected_shot_in_visit += 1
                elif vnum == prev_visit_num + 1:
                    expected_shot_in_visit = 1
                else:
                    errors.append(
                        f"{slabel}: non-sequential visit_number jump {prev_visit_num} -> {vnum}."
                    )
                    expected_shot_in_visit = 1
                prev_visit_num = vnum

                if siv != expected_shot_in_visit:
                    errors.append(
                        f"{slabel}: shot_in_visit={siv} expected {expected_shot_in_visit}."
                    )

            if not player:
                errors.append(f"{slabel}: missing player.")
            elif valid_players and player not in valid_players:
                errors.append(f"{slabel}: player '{player}' not in match players {valid_players}.")

            if vnum is not None and player:
                if vnum in visit_players:
                    if visit_players[vnum] != player:
                        errors.append(
                            f"{slabel}: player changed mid-visit {vnum} ('{visit_players[vnum]}' -> '{player}')."
                        )
                else:
                    visit_players[vnum] = player

            if t_strike is None or t_strike < 0.0:
                errors.append(f"{slabel}: t_strike must be finite >= 0.")
            else:
                if prev_t_strike is not None and t_strike < prev_t_strike - 1e-6:
                    errors.append(
                        f"{slabel}: t_strike={t_strike:.3f} < previous t_strike={prev_t_strike:.3f}."
                    )
                prev_t_strike = t_strike

                if pos == 1 and rinfo["break_t_sec"] is not None:
                    if abs(t_strike - rinfo["break_t_sec"]) > 0.5:
                        errors.append(
                            f"{slabel}: break shot t_strike={t_strike:.3f} != rack break_t_sec={rinfo['break_t_sec']:.3f}."
                        )
                if pos == len(rshots) and rinfo["end_t_sec"] is not None:
                    if t_strike > rinfo["end_t_sec"] + 0.5:
                        errors.append(
                            f"{slabel}: final shot t_strike={t_strike:.3f} > rack end_t_sec={rinfo['end_t_sec']:.3f}."
                        )

                if rinfo["slice_start_offset_sec"] is not None:
                    exp_s_yt = rinfo["slice_start_offset_sec"] + t_strike
                    if s_yt_t is None or abs(s_yt_t - exp_s_yt) > youtube_offset_tol_sec:
                        errors.append(
                            f"{slabel}: youtube_t_sec={s_yt_t} != slice_start_offset_sec + t_strike ({exp_s_yt:.3f})."
                        )

            if s_yt_t is not None:
                p_vid, p_t = _parse_youtube_url(s_yt_url)
                if p_vid is None or p_t is None:
                    errors.append(f"{slabel}: invalid youtube_url '{s_yt_url}'.")
                else:
                    if rinfo["expected_yt_id"] and p_vid != rinfo["expected_yt_id"]:
                        errors.append(
                            f"{slabel}: youtube_url video ID '{p_vid}' != '{rinfo['expected_yt_id']}'."
                        )
                    if abs(p_t - int(round(s_yt_t))) > youtube_url_tol_sec:
                        errors.append(
                            f"{slabel}: youtube_url t={p_t}s does not match youtube_t_sec={s_yt_t:.2f}s."
                        )

            # Break flag check
            if pos == 1 and is_break is not True:
                errors.append(f"{slabel}: first shot of rack must have is_break=True.")
            if pos > 1 and is_break is True:
                errors.append(f"{slabel}: only shot_in_rack=1 may have is_break=True.")

            # Ball count validation
            if own_pot is None or own_pot < 0 or own_pot > 7:
                errors.append(f"{slabel}: own_balls_potted must be in [0, 7] (got {own_pot}).")
                own_pot_safe = 0
            else:
                own_pot_safe = own_pot

            if opp_pot is None or opp_pot < 0 or opp_pot > 7:
                errors.append(f"{slabel}: opp_balls_potted must be in [0, 7] (got {opp_pot}).")
                opp_pot_safe = 0
            else:
                opp_pot_safe = opp_pot

            if blk_pot is None or blk_pot not in (0, 1):
                errors.append(f"{slabel}: black_potted must be 0 or 1 (got {blk_pot}).")
                blk_pot_safe = 0
            else:
                blk_pot_safe = blk_pot

            total_obj_potted += own_pot_safe + opp_pot_safe
            total_black_potted += blk_pot_safe
            if pos > 1:
                post_break_black_potted += blk_pot_safe

            if player:
                other = (
                    opponent
                    if player == breaker and opponent
                    else (breaker if player != breaker and breaker else f"opp_of_{player}")
                )
                group_balls_potted[player] = group_balls_potted.get(player, 0) + own_pot_safe
                group_balls_potted[other] = group_balls_potted.get(other, 0) + opp_pot_safe

            # Tactical category / soft safety consistency
            if is_nwve is True:
                non_winning_visit_ends_count += 1
                if tac_cat not in VALID_TACTICAL_CATEGORIES:
                    errors.append(
                        f"{slabel}: is_non_winning_visit_end=True requires valid tactical_category_truth "
                        f"(got '{tac_cat}')."
                    )
            elif tac_cat and tac_cat not in VALID_TACTICAL_CATEGORIES:
                errors.append(f"{slabel}: unknown tactical_category_truth '{tac_cat}'.")

            if soft_safe is True:
                soft_safeties_count += 1
                if is_nwve is not True or tac_cat != "intentional_safety":
                    errors.append(
                        f"{slabel}: is_soft_containing_safety=True requires "
                        f"is_non_winning_visit_end=True and tactical_category_truth='intentional_safety'."
                    )

            if vnum is not None:
                visit_shots_map.setdefault(vnum, []).append(
                    {
                        "slabel": slabel,
                        "pos": pos,
                        "is_break": is_break,
                        "is_pot": is_pot,
                        "own_pot": own_pot_safe,
                        "opp_pot": opp_pot_safe,
                        "blk_pot": blk_pot_safe,
                        "scratched": scratched,
                        "bih": bih,
                        "is_nwve": is_nwve,
                    }
                )

        # Rack-level relational checks against decoded visits & ball counts
        n_visits_observed = len(visit_players)
        if rinfo["total_visits"] is not None and n_visits_observed != rinfo["total_visits"]:
            errors.append(
                f"{rlabel}: rack total_visits={rinfo['total_visits']} != {n_visits_observed} distinct visits in shots."
            )

        # Strict 1-visit alternation (Visit-Parity Law)
        ordered_vnums = sorted(visit_players.keys())
        if ordered_vnums:
            if visit_players[ordered_vnums[0]] != breaker:
                errors.append(
                    f"{rlabel}: Visit 1 player '{visit_players[ordered_vnums[0]]}' != rack breaker '{breaker}'."
                )
            for i in range(1, len(ordered_vnums)):
                v_prev = ordered_vnums[i - 1]
                v_curr = ordered_vnums[i]
                if visit_players[v_curr] == visit_players[v_prev]:
                    errors.append(
                        f"{rlabel}: Visit-Parity violation — consecutive visits {v_prev} and {v_curr} "
                        f"both assigned to '{visit_players[v_curr]}' (International 8-Ball requires strict 1-visit alternation)."
                    )

            last_v = ordered_vnums[-1]
            last_player = visit_players[last_v]
            if rinfo["frame_end_type"] == "legal_8ball" and rinfo["winner"] and last_player != rinfo["winner"]:
                errors.append(
                    f"{rlabel}: Visit-Parity mismatch — frame_end_type='legal_8ball' but last visit {last_v} "
                    f"player '{last_player}' != winner '{rinfo['winner']}'."
                )
            if rinfo["frame_end_type"] == "foul_8ball" and rinfo["winner"] and last_player == rinfo["winner"]:
                errors.append(
                    f"{rlabel}: Visit-Parity mismatch — frame_end_type='foul_8ball' means last visit {last_v} "
                    f"shooter '{last_player}' lost the frame and cannot equal winner '{rinfo['winner']}'."
                )

        # Mid-visit vs visit-end consistency
        for vnum in ordered_vnums:
            vshots = visit_shots_map.get(vnum, [])
            is_last_visit = vnum == ordered_vnums[-1]
            for j, sh in enumerate(vshots):
                is_last_in_visit = j == len(vshots) - 1
                if not is_last_in_visit:
                    if sh["is_nwve"] is True:
                        errors.append(
                            f"{sh['slabel']}: non-final shot in visit {vnum} cannot have is_non_winning_visit_end=True."
                        )
                    if sh["scratched"] is True:
                        errors.append(
                            f"{sh['slabel']}: cue_scratched=True must end visit {vnum}."
                        )
                    if sh["is_pot"] is False:
                        errors.append(
                            f"{sh['slabel']}: continuing shot inside visit {vnum} must have is_pot=True."
                        )
                else:
                    if not is_last_visit and sh["is_nwve"] is not True:
                        errors.append(
                            f"{sh['slabel']}: last shot of non-final visit {vnum} must have is_non_winning_visit_end=True."
                        )
                    if is_last_visit and rinfo["frame_end_type"] == "legal_8ball":
                        if sh["blk_pot"] != 1:
                            errors.append(
                                f"{sh['slabel']}: legal_8ball frame end requires black_potted=1 on final shot."
                            )
                        if sh["scratched"] is True:
                            errors.append(
                                f"{sh['slabel']}: legal_8ball frame end cannot have cue_scratched=True on final shot."
                            )
                        if sh["is_nwve"] is True:
                            errors.append(
                                f"{sh['slabel']}: legal_8ball winning shot cannot have is_non_winning_visit_end=True."
                            )

        # Reverse-dish BIH agreement with Visit 2 shot 1
        if rinfo["reverse_dish"] is True and 2 in visit_shots_map and visit_shots_map[2]:
            v2_s1_bih = visit_shots_map[2][0]["bih"]
            if (
                rinfo["had_ball_in_hand_on_reverse_dish"] is not None
                and v2_s1_bih is not None
                and v2_s1_bih != rinfo["had_ball_in_hand_on_reverse_dish"]
            ):
                errors.append(
                    f"{rlabel}: rack had_ball_in_hand_on_reverse_dish={rinfo['had_ball_in_hand_on_reverse_dish']} "
                    f"!= Visit 2 shot 1 had_ball_in_hand={v2_s1_bih}."
                )

        # Monotonic ball count bounds (<= 7 per group, <= 14 total, <= 1 black modulo break respot)
        if total_obj_potted > 14:
            errors.append(f"{rlabel}: total object balls potted={total_obj_potted} exceeds 14.")
        for grp_owner, grp_cnt in group_balls_potted.items():
            if grp_cnt > 7:
                errors.append(
                    f"{rlabel}: color group count for '{grp_owner}'={grp_cnt} exceeds 7 balls."
                )

        max_black_allowed = 2 if rinfo["eight_ball_on_break_respotted"] is True else 1
        if total_black_potted > max_black_allowed:
            errors.append(
                f"{rlabel}: total black_potted={total_black_potted} exceeds allowed {max_black_allowed} "
                f"(eight_ball_on_break_respotted={rinfo['eight_ball_on_break_respotted']})."
            )
        if post_break_black_potted > 1:
            errors.append(
                f"{rlabel}: post-break black_potted={post_break_black_potted} exceeds 1."
            )
        if rinfo["eight_ball_on_break_respotted"] is True:
            first_shot_dict = visit_shots_map.get(1, [{}])[0]
            if first_shot_dict.get("blk_pot", 0) != 1:
                errors.append(
                    f"{rlabel}: eight_ball_on_break_respotted=True requires black_potted=1 on break shot."
                )
            if rinfo["is_completed_frame"] is True and len(rshots) < 2:
                errors.append(
                    f"{rlabel}: International 8-Ball has no Golden Break; respotted 8-ball frame requires >= 2 shots."
                )

    if len(racks_df) >= sum(req_racks.values()) and len(shots_df) < min_shots_warning_threshold:
        warnings.append(
            f"Logged only {len(shots_df)} shots across {len(racks_df)} racks "
            f"(typical 10-rack International 8-Ball target is ~120-160 shots)."
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "logged_racks_total": int(len(racks_df)),
            "required_racks_total": int(sum(req_racks.values())),
            "logged_shots_total": int(len(shots_df)),
            "per_match_racks": per_match_racks,
            "per_match_shots": per_match_shots,
            "non_winning_visit_ends_count": non_winning_visit_ends_count,
            "soft_safeties_count": soft_safeties_count,
        },
    }


def evaluate_gate_2_0(
    *,
    racks_path: str | Path = DEFAULT_RACKS_PATH,
    shots_path: str | Path = DEFAULT_SHOTS_PATH,
    matches_config_path: str | Path = DEFAULT_MATCHES_CONFIG_PATH,
    racks_df: pd.DataFrame | None = None,
    shots_df: pd.DataFrame | None = None,
    matches_cfg: Mapping[str, Any] | None = None,
    required_match_racks: Mapping[str, int] | None = None,
    pocket_tol_px: float = calibration.GATE_2_0_POCKET_TOL_PX,
) -> dict[str, Any]:
    """Evaluate all Gate 2.0 criteria in < 50 ms on CPU.

    Checks:
      1. Fast matrix-only metric ``320x640`` calibration & parallax verification
         on every match in ``config/matches.yaml``.
      2. ``config/matches.yaml`` rule-readiness (verified Moroccan ``break_format``
         and exact UK ``shot_clock_regime``).
      3. 10-rack Golden Ground Truth schema, coverage (5 UK + 5 Morocco),
         YouTube ``?t=...s`` mapping, and International 8-Ball relational validity.
    """
    cfg = dict(matches_cfg) if matches_cfg is not None else _load_matches_yaml(matches_config_path)
    geom_defaults = cfg.get("phase2_geometry_defaults") or {}

    # 1. Calibration geometry checks on all configured matches
    calib_per_match: dict[str, Any] = {}
    calib_errors: list[str] = []
    for mid, mcfg in (cfg.get("matches") or {}).items():
        try:
            calib = calibration.calibrate_from_match_config(mcfg, geom_defaults)
            res = calibration.verify_calibration_geometry(calib, pocket_tol_px=pocket_tol_px)
            calib_per_match[mid] = res
            if not res["passed"]:
                for err in res["errors"]:
                    calib_errors.append(f"{mid}: {err}")
        except Exception as exc:
            calib_per_match[mid] = {"passed": False, "errors": [str(exc)]}
            calib_errors.append(f"{mid}: {exc}")

    calib_passed = len(calib_per_match) > 0 and len(calib_errors) == 0

    # 2. Config rule readiness checks
    config_rules = validate_config_rule_readiness(cfg)
    config_rules_passed = bool(config_rules["passed"])

    # 3. 10-rack golden bench validation
    if racks_df is None:
        r_df = load_golden_racks(racks_path)
    else:
        r_df = racks_df
    if shots_df is None:
        s_df = load_golden_shots(shots_path)
    else:
        s_df = shots_df

    golden_bench = validate_golden_bench(
        r_df,
        s_df,
        matches_cfg=cfg,
        required_match_racks=required_match_racks,
    )
    golden_passed = bool(golden_bench["passed"])

    summary = golden_bench["summary"]
    logged_r = summary["logged_racks_total"]
    req_r = summary["required_racks_total"]
    logged_s = summary["logged_shots_total"]

    checklist: list[dict[str, Any]] = [
        {
            "id": "calibration_matrix_4_matches",
            "label": "Metric 320x640 + 3D parallax calibration across all configured matches",
            "passed": calib_passed,
            "detail": (
                f"{sum(1 for v in calib_per_match.values() if v.get('passed'))}/{len(calib_per_match)} matches passed"
            ),
        },
        {
            "id": "matches_yaml_rules_verified",
            "label": "Verified Moroccan break_format & exact UK shot_clock_regime in config/matches.yaml",
            "passed": config_rules_passed,
            "detail": (
                "All rules confirmed"
                if config_rules_passed
                else f"{len(config_rules['issues'])} pending rule confirmation(s)"
            ),
        },
        {
            "id": "golden_ten_rack_truth",
            "label": "10/10 Golden Racks (5 UK + 5 Morocco) & relational shot truth validated",
            "passed": golden_passed,
            "detail": f"{logged_r}/{req_r} racks, {logged_s} shots logged",
        },
    ]

    pending_actions: list[str] = []
    if not calib_passed:
        pending_actions.extend(calib_errors)
    if not config_rules_passed:
        pending_actions.extend(config_rules["issues"])
    if not golden_passed:
        pending_actions.extend(golden_bench["errors"])

    gate_passed = calib_passed and config_rules_passed and golden_passed
    return {
        "gate_passed": gate_passed,
        "status": "PASS" if gate_passed else "FAIL",
        "calibration": {
            "passed": calib_passed,
            "per_match": calib_per_match,
            "errors": calib_errors,
        },
        "config_rules": config_rules,
        "golden_bench": golden_bench,
        "checklist": checklist,
        "pending_actions": pending_actions,
    }


def format_gate_2_0_report(result: Mapping[str, Any]) -> str:
    """Format an ``evaluate_gate_2_0(...)`` result as a concise readable report."""
    lines: list[str] = [f"=== Gate 2.0 Status: {result['status']} ==="]
    for item in result.get("checklist", []):
        mark = "PASS" if item["passed"] else "FAIL"
        lines.append(f"  [{mark}] {item['label']} — {item['detail']}")

    calib_map = result.get("calibration", {}).get("per_match", {})
    if calib_map:
        lines.append("Calibration Summary:")
        for mid, cinfo in calib_map.items():
            mark = "OK" if cinfo.get("passed") else "ERR"
            f_val = cinfo.get("focal_length_px")
            f_txt = f"{f_val:.1f}px" if isinstance(f_val, (int, float)) else "fallback"
            lines.append(
                f"  - [{mark}] {mid}: mode={cinfo.get('calibration_mode')} | "
                f"f={f_txt} | elev={cinfo.get('elevation_deg')}deg | "
                f"pocket_err={cinfo.get('max_pocket_roundtrip_err_px')}px | "
                f"top_parallax={cinfo.get('parallax_shift_top_metric_px')}px"
            )

    pending = result.get("pending_actions", [])
    if pending:
        lines.append(f"Pending / Failing Items ({len(pending)}):")
        for msg in pending[:20]:
            lines.append(f"  - {msg}")
        if len(pending) > 20:
            lines.append(f"  ... and {len(pending) - 20} more.")
    return "\n".join(lines)
