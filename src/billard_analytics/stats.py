"""Statistical benchmarking, uncertainty intervals, and audit ledger for 8-ball pool.

Implements Section 6 of ``docs/DIRECTION.md`` using only Python stdlib, ``numpy``,
``pandas``, and ``scipy`` (with a clean ``statistics.NormalDist`` fallback when
``scipy`` is unavailable). Zero paid AI APIs or external network calls.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

try:
    from scipy.stats import norm as _scipy_norm
except ImportError:  # pragma: no cover - fallback when scipy is absent
    _scipy_norm = None

# ---------------------------------------------------------------------------
# Public schema constants
# ---------------------------------------------------------------------------

VALID_BREAK_OUTCOMES: tuple[str, ...] = (
    "wet_legal",
    "dry_legal",
    "scratch_or_foul",
    "illegal_3pt_rerack",
)

RUBRIC_CATEGORY_CODES: tuple[str, ...] = (
    "unforced_pot_miss",
    "intentional_safety",
    "intentional_snooker",
    "two_way_shot",
    "forced_escape_unclassifiable",
)

EXCLUSION_CATEGORY_CODES: tuple[str, ...] = ("not_turn_ending_pot",)

MISS_DIFFICULTY_CODES: tuple[str, ...] = ("routine", "medium", "tough")

EVIDENCE_LEDGER_COLUMNS: tuple[str, ...] = (
    "event_type",
    "match_id",
    "cohort",
    "player",
    "rack_number",
    "visit_number",
    "source_shot_id",
    "shot_clock_regime",
    "balls_remaining_at_visit_start",
    "had_ball_in_hand",
    "difficulty_code",
    "youtube_t_sec",
    "youtube_url",
    "notes",
)

UNCONFIRMED_CLOCK_VALUES: frozenset[str] = frozenset(
    {"", "unconfirmed", "unknown", "none", "nan"}
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normal_z(alpha: float) -> float:
    """Return the two-sided standard normal critical value ``z_{1 - alpha/2}``."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    p = 1.0 - alpha / 2.0
    if _scipy_norm is not None:
        return float(_scipy_norm.ppf(p))
    return float(NormalDist().inv_cdf(p))


def _coerce_bool_series(series: pd.Series, default: bool = False) -> pd.Series:
    """Coerce a pandas Series of booleans/strings/numbers to a clean bool Series."""
    if series.dtype == bool:
        return series.fillna(default)

    def _to_bool(val: Any) -> bool:
        if pd.isna(val):
            return default
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, (int, float, np.integer, np.floating)):
            return bool(val != 0)
        text = str(val).strip().lower()
        if text in {"true", "1", "yes", "y", "t"}:
            return True
        if text in {"false", "0", "no", "n", "f", ""}:
            return False
        return default

    return series.map(_to_bool).astype(bool)


def _normalize_group_cols(group_cols: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(group_cols, str):
        return (group_cols,)
    return tuple(group_cols)


def _is_unconfirmed_regime(value: Any) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip().lower() in UNCONFIRMED_CLOCK_VALUES


def _balls_remaining_bucket(n_balls: Any) -> str:
    if pd.isna(n_balls):
        return "unknown"
    val = int(round(float(n_balls)))
    if val <= 3:
        return "1-3"
    if val <= 6:
        return "4-6"
    if val <= 8:
        return "7-8"
    return "9+"


def _ensure_cluster_col(df: pd.DataFrame, cluster_col: str) -> pd.DataFrame:
    """Ensure ``cluster_col`` exists; synthesize ``rack_id`` when possible."""
    if cluster_col in df.columns:
        return df
    if cluster_col == "rack_id" and {"match_id", "rack_number"}.issubset(df.columns):
        out = df.copy()
        out["rack_id"] = (
            out["match_id"].astype(str) + "__rack_" + out["rack_number"].astype(str)
        )
        return out
    raise ValueError(
        f"Cluster column {cluster_col!r} not found in DataFrame columns: "
        f"{list(df.columns)}"
    )


def _iter_groups(
    df: pd.DataFrame, group_cols: tuple[str, ...]
) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    """Iterate deterministically over ``group_cols`` (or whole DataFrame if empty).

    Handles both pandas 1.x and pandas 2.x ``groupby`` key conventions so single
    grouping columns ALWAYS unpack to scalar values (never 1-tuples).
    """
    if not group_cols:
        return [({}, df)]
    missing = [c for c in group_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing grouping columns: {missing}")
    if df.empty:
        return []
    groups: list[tuple[dict[str, Any], pd.DataFrame]] = []
    groupby_by: Any = group_cols[0] if len(group_cols) == 1 else list(group_cols)
    for keys, sub in df.groupby(groupby_by, dropna=False, sort=True):
        if len(group_cols) == 1:
            key_tuple = keys if isinstance(keys, tuple) and len(keys) == 1 else (keys,)
        else:
            key_tuple = keys if isinstance(keys, tuple) else (keys,)
        groups.append((dict(zip(group_cols, key_tuple)), sub))
    return groups


# ---------------------------------------------------------------------------
# 1. Wilson score confidence interval
# ---------------------------------------------------------------------------


def wilson_ci(
    successes: int,
    trials: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute the exact Wilson score confidence interval for a binomial proportion.

    Parameters
    ----------
    successes:
        Number of observed successes (``0 <= successes <= trials``).
    trials:
        Total number of trials (``trials >= 0``).
    alpha:
        Two-sided significance level (default ``0.05`` for a 95% CI).

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``rate``, ``ci_low``, ``ci_high``, ``successes``,
        and ``trials``. Returns ``np.nan`` for rate/bounds when ``trials == 0``.
    """
    n = int(trials)
    k = int(successes)
    if n < 0:
        raise ValueError(f"trials must be >= 0, got {trials!r}")
    if k < 0 or k > n:
        raise ValueError(f"successes must be in [0, trials], got {k} / {n}")
    z = _normal_z(alpha)

    if n == 0:
        return {
            "rate": float(np.nan),
            "ci_low": float(np.nan),
            "ci_high": float(np.nan),
            "successes": 0,
            "trials": 0,
        }

    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom

    ci_low = 0.0 if k == 0 else max(0.0, min(p, center - half_width))
    ci_high = 1.0 if k == n else min(1.0, max(p, center + half_width))
    return {
        "rate": float(p),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "successes": k,
        "trials": n,
    }


# ---------------------------------------------------------------------------
# 2. Cluster-bootstrap confidence intervals (rack/match level, never IID shots)
# ---------------------------------------------------------------------------


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    value_col: str,
    cluster_col: str,
    stat_fn: Callable[[np.ndarray], float] = np.median,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    small_sample_threshold: int = 10,
) -> dict[str, Any]:
    """Compute a percentile cluster-bootstrap CI by resampling whole clusters.

    Whole clusters (e.g., ``rack_id`` or ``match_id``) are resampled with
    replacement—never individual IID shots—to preserve within-rack and
    within-match dependence.
    """
    if value_col not in df.columns:
        raise ValueError(f"value_col {value_col!r} not found in DataFrame.")
    df = _ensure_cluster_col(df, cluster_col)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}")

    valid = df[[cluster_col, value_col]].copy()
    valid[value_col] = pd.to_numeric(valid[value_col], errors="coerce")
    valid = valid.dropna(subset=[cluster_col, value_col])
    valid = valid[np.isfinite(valid[value_col].to_numpy(dtype=float))]

    if valid.empty:
        return {
            "estimate": float(np.nan),
            "ci_low": float(np.nan),
            "ci_high": float(np.nan),
            "n_clusters": 0,
            "n_obs": 0,
            "small_sample_warning": True,
        }

    cluster_arrays: list[np.ndarray] = [
        grp[value_col].to_numpy(dtype=float)
        for _, grp in valid.groupby(cluster_col, sort=True)
    ]
    n_clusters = len(cluster_arrays)
    all_values = np.concatenate(cluster_arrays)
    n_obs = int(all_values.size)
    estimate = float(stat_fn(all_values))

    if n_clusters == 1:
        return {
            "estimate": estimate,
            "ci_low": estimate,
            "ci_high": estimate,
            "n_clusters": 1,
            "n_obs": n_obs,
            "small_sample_warning": bool(1 < small_sample_threshold),
        }

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_stats = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = np.concatenate([cluster_arrays[idx] for idx in boot_indices[i]])
        boot_stats[i] = float(stat_fn(sample))

    finite_boot = boot_stats[np.isfinite(boot_stats)]
    if finite_boot.size == 0:
        ci_low, ci_high = float(np.nan), float(np.nan)
    else:
        ci_low = float(np.quantile(finite_boot, alpha / 2.0))
        ci_high = float(np.quantile(finite_boot, 1.0 - alpha / 2.0))

    return {
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_clusters": int(n_clusters),
        "n_obs": n_obs,
        "small_sample_warning": bool(n_clusters < small_sample_threshold),
    }


def cluster_bootstrap_rate_ci(
    df: pd.DataFrame,
    numerator_col: str,
    denominator_col: str | None,
    cluster_col: str,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    small_sample_threshold: int = 10,
) -> dict[str, Any]:
    """Compute a cluster-bootstrap CI for a ratio/rate by resampling whole clusters.

    If ``denominator_col`` is ``None``, each valid row counts as ``1`` in the
    denominator (i.e., cluster-bootstrapped proportion of ``numerator_col``).
    Otherwise, the ratio is ``sum(numerator_col) / sum(denominator_col)`` across
    each resampled set of whole clusters.
    """
    if numerator_col not in df.columns:
        raise ValueError(f"numerator_col {numerator_col!r} not found in DataFrame.")
    if denominator_col is not None and denominator_col not in df.columns:
        raise ValueError(f"denominator_col {denominator_col!r} not found in DataFrame.")
    df = _ensure_cluster_col(df, cluster_col)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}")

    cols = [cluster_col, numerator_col] + (
        [denominator_col] if denominator_col is not None else []
    )
    work = df[cols].copy()
    work[numerator_col] = pd.to_numeric(work[numerator_col], errors="coerce")
    if denominator_col is not None:
        work[denominator_col] = pd.to_numeric(work[denominator_col], errors="coerce")
        work = work.dropna(subset=[cluster_col, numerator_col, denominator_col])
    else:
        work = work.dropna(subset=[cluster_col, numerator_col])

    if work.empty:
        return {
            "estimate": float(np.nan),
            "ci_low": float(np.nan),
            "ci_high": float(np.nan),
            "numerator": 0.0,
            "denominator": 0.0,
            "n_clusters": 0,
            "n_obs": 0,
            "small_sample_warning": True,
        }

    if denominator_col is None:
        work["_den"] = 1.0
        den_col = "_den"
    else:
        den_col = denominator_col

    grouped = work.groupby(cluster_col, sort=True)[[numerator_col, den_col]].sum()
    cluster_nums = grouped[numerator_col].to_numpy(dtype=float)
    cluster_dens = grouped[den_col].to_numpy(dtype=float)
    n_clusters = int(len(grouped))
    n_obs = int(len(work))

    total_num = float(cluster_nums.sum())
    total_den = float(cluster_dens.sum())
    if total_den <= 0.0:
        return {
            "estimate": float(np.nan),
            "ci_low": float(np.nan),
            "ci_high": float(np.nan),
            "numerator": total_num,
            "denominator": total_den,
            "n_clusters": n_clusters,
            "n_obs": n_obs,
            "small_sample_warning": bool(n_clusters < small_sample_threshold),
        }

    estimate = total_num / total_den
    if n_clusters == 1:
        return {
            "estimate": float(estimate),
            "ci_low": float(estimate),
            "ci_high": float(estimate),
            "numerator": total_num,
            "denominator": total_den,
            "n_clusters": 1,
            "n_obs": n_obs,
            "small_sample_warning": bool(1 < small_sample_threshold),
        }

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_nums = cluster_nums[boot_indices].sum(axis=1)
    boot_dens = cluster_dens[boot_indices].sum(axis=1)
    valid_mask = boot_dens > 0.0

    if not np.any(valid_mask):
        ci_low, ci_high = float(np.nan), float(np.nan)
    else:
        boot_rates = boot_nums[valid_mask] / boot_dens[valid_mask]
        ci_low = float(np.quantile(boot_rates, alpha / 2.0))
        ci_high = float(np.quantile(boot_rates, 1.0 - alpha / 2.0))
        if np.all(cluster_nums >= 0.0):
            ci_low = max(0.0, ci_low)
        if np.all(cluster_nums >= 0.0) and np.all(cluster_nums <= cluster_dens):
            ci_high = min(1.0, ci_high)

    return {
        "estimate": float(estimate),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "numerator": total_num,
        "denominator": total_den,
        "n_clusters": n_clusters,
        "n_obs": n_obs,
        "small_sample_warning": bool(n_clusters < small_sample_threshold),
    }


# ---------------------------------------------------------------------------
# 3. Shot pace summary & hard shot-clock comparison guard
# ---------------------------------------------------------------------------


def _prepare_clean_shot_pace(
    shots_df: pd.DataFrame,
    cluster_col: str,
) -> pd.DataFrame:
    """Filter valid, uncensored, non-break shot-pace intervals and tag shot phase."""
    df = _ensure_cluster_col(shots_df.copy(), cluster_col)

    if "shot_clock_regime" not in df.columns:
        df["shot_clock_regime"] = "unconfirmed"
    else:
        df["shot_clock_regime"] = (
            df["shot_clock_regime"]
            .fillna("unconfirmed")
            .astype(str)
            .str.strip()
            .replace("", "unconfirmed")
        )

    if "shot_pace_sec" in df.columns:
        pace = pd.to_numeric(df["shot_pace_sec"], errors="coerce")
        if {"t_strike", "t_rest"}.issubset(df.columns):
            fallback = pd.to_numeric(df["t_strike"], errors="coerce") - pd.to_numeric(
                df["t_rest"], errors="coerce"
            )
            pace = pace.fillna(fallback)
    elif {"t_strike", "t_rest"}.issubset(df.columns):
        pace = pd.to_numeric(df["t_strike"], errors="coerce") - pd.to_numeric(
            df["t_rest"], errors="coerce"
        )
    else:
        raise ValueError(
            "shots_df must contain either 'shot_pace_sec' or both 't_strike' and 't_rest'."
        )
    df["_pace_sec"] = pace

    # Exclusion masks from docs/DIRECTION.md Section 6
    keep = np.isfinite(df["_pace_sec"].to_numpy(dtype=float)) & (df["_pace_sec"] > 0.0)
    if "is_break_shot" in df.columns:
        keep &= ~_coerce_bool_series(df["is_break_shot"], default=False)
    if "is_extension_or_referee_interruption" in df.columns:
        keep &= ~_coerce_bool_series(
            df["is_extension_or_referee_interruption"], default=False
        )
    if "timing_censored" in df.columns:
        keep &= ~_coerce_bool_series(df["timing_censored"], default=False)

    df = df.loc[keep].copy()

    if "shot_index_in_visit" not in df.columns:
        raise ValueError(
            "shots_df must contain 'shot_index_in_visit' to split "
            "'shot_1_of_visit' vs 'shot_2plus_runout'."
        )
    idx = pd.to_numeric(df["shot_index_in_visit"], errors="coerce")
    df = df.loc[idx.notna() & (idx >= 1)].copy()
    idx = pd.to_numeric(df["shot_index_in_visit"], errors="coerce")
    df["shot_phase"] = np.where(idx == 1, "shot_1_of_visit", "shot_2plus_runout")
    return df


def summarize_shot_pace(
    shots_df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("cohort", "shot_clock_regime"),
    cluster_col: str = "rack_id",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Summarize shot pace (``t_strike - t_rest``) split by visit phase and shot clock.

    Hard shot-clock guard: ``"shot_clock_regime"`` is ALWAYS included in the
    stratification columns (auto-appended if omitted by the caller) so shots from
    different or unconfirmed clock regimes are never silently pooled.
    """
    gcols = list(_normalize_group_cols(group_cols))
    if "shot_clock_regime" not in gcols:
        gcols.append("shot_clock_regime")
    final_group_cols = tuple(gcols) + ("shot_phase",)

    clean = _prepare_clean_shot_pace(shots_df, cluster_col=cluster_col)

    out_cols = list(final_group_cols) + [
        "n_shots",
        "n_clusters",
        "median",
        "q25",
        "q75",
        "iqr",
        "p90",
        "median_ci_low",
        "median_ci_high",
        "small_sample_warning",
        "shot_clock_unconfirmed",
    ]
    if clean.empty:
        return pd.DataFrame(columns=out_cols)

    rows: list[dict[str, Any]] = []
    for idx_offset, (key_map, sub) in enumerate(_iter_groups(clean, final_group_cols)):
        vals = sub["_pace_sec"].to_numpy(dtype=float)
        q25, med, q75, p90 = np.quantile(vals, [0.25, 0.50, 0.75, 0.90])
        boot = cluster_bootstrap_ci(
            sub,
            value_col="_pace_sec",
            cluster_col=cluster_col,
            stat_fn=np.median,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed + idx_offset,
        )
        row: dict[str, Any] = dict(key_map)
        row.update(
            {
                "n_shots": int(vals.size),
                "n_clusters": int(boot["n_clusters"]),
                "median": float(med),
                "q25": float(q25),
                "q75": float(q75),
                "iqr": float(q75 - q25),
                "p90": float(p90),
                "median_ci_low": float(boot["ci_low"]),
                "median_ci_high": float(boot["ci_high"]),
                "small_sample_warning": bool(boot["small_sample_warning"]),
                "shot_clock_unconfirmed": _is_unconfirmed_regime(
                    key_map.get("shot_clock_regime")
                ),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows, columns=out_cols)


def compare_shot_pace_cohorts(
    shots_df: pd.DataFrame,
    cohort_col: str = "cohort",
    regime_col: str = "shot_clock_regime",
    cluster_col: str = "rack_id",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    allow_unmatched_regimes: bool = False,
) -> dict[str, Any]:
    """Compare shot pace across cohorts while enforcing the hard shot-clock guard.

    Raw head-to-head comparison is explicitly refused whenever any cohort has an
    ``"unconfirmed"`` shot-clock regime or cohorts do not share a common confirmed
    shot-clock regime. Pairwise cluster-bootstrap median differences are computed
    only within shared confirmed regimes (unless ``allow_unmatched_regimes=True``,
    which still attaches an explicit warning).
    """
    if cohort_col not in shots_df.columns:
        raise ValueError(f"cohort_col {cohort_col!r} not found in shots_df.")

    df = shots_df.copy()
    if regime_col != "shot_clock_regime":
        df["shot_clock_regime"] = df[regime_col] if regime_col in df.columns else "unconfirmed"

    clean = _prepare_clean_shot_pace(df, cluster_col=cluster_col)
    stratified = summarize_shot_pace(
        df,
        group_cols=(cohort_col, "shot_clock_regime"),
        cluster_col=cluster_col,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )

    regimes_by_cohort: dict[str, list[str]] = {}
    if not clean.empty:
        for cohort, sub in clean.groupby(cohort_col, sort=True):
            regimes_by_cohort[str(cohort)] = sorted(
                sub["shot_clock_regime"].astype(str).unique().tolist()
            )

    cohorts = sorted(regimes_by_cohort.keys())
    all_regimes = {r for regs in regimes_by_cohort.values() for r in regs}
    has_unconfirmed = any(_is_unconfirmed_regime(r) for r in all_regimes)

    confirmed_sets = [
        {r for r in regimes_by_cohort[c] if not _is_unconfirmed_regime(r)}
        for c in cohorts
    ]
    shared_confirmed_regimes = (
        sorted(set.intersection(*confirmed_sets)) if len(confirmed_sets) >= 2 else []
    )
    all_regimes_identical = (
        len({tuple(regimes_by_cohort[c]) for c in cohorts}) <= 1 and not has_unconfirmed
    )

    guard_reasons: list[str] = []
    if len(cohorts) < 2:
        guard_reasons.append("Fewer than two cohorts have valid uncensored shots.")
    if has_unconfirmed:
        unconf_cohorts = [
            c
            for c, regs in regimes_by_cohort.items()
            if any(_is_unconfirmed_regime(r) for r in regs)
        ]
        guard_reasons.append(
            f"Unconfirmed shot-clock regime present for cohort(s): {unconf_cohorts}."
        )
    if len(cohorts) >= 2 and not shared_confirmed_regimes:
        guard_reasons.append(
            f"No shared confirmed shot-clock regime across cohorts: {regimes_by_cohort}."
        )
    elif len(cohorts) >= 2 and not all_regimes_identical:
        guard_reasons.append(
            f"Shot-clock regimes differ across cohorts ({regimes_by_cohort}); "
            "comparisons restricted to shared confirmed regimes only."
        )

    comparable = len(cohorts) >= 2 and all_regimes_identical and bool(shared_confirmed_regimes)
    head_to_head_refused = (not shared_confirmed_regimes) or (
        has_unconfirmed and not allow_unmatched_regimes
    )

    comp_cols = [
        "shot_clock_regime",
        "shot_phase",
        "cohort_a",
        "cohort_b",
        "median_a",
        "median_b",
        "diff_median_a_minus_b",
        "diff_ci_low",
        "diff_ci_high",
        "n_clusters_a",
        "n_clusters_b",
        "small_sample_warning",
        "unmatched_regime_warning",
    ]
    comp_rows: list[dict[str, Any]] = []

    def _pairwise_boot_diff(
        sub_a: pd.DataFrame,
        sub_b: pd.DataFrame,
        rng_seed: int,
    ) -> dict[str, Any]:
        arr_a = [
            g["_pace_sec"].to_numpy(dtype=float)
            for _, g in sub_a.groupby(cluster_col, sort=True)
        ]
        arr_b = [
            g["_pace_sec"].to_numpy(dtype=float)
            for _, g in sub_b.groupby(cluster_col, sort=True)
        ]
        med_a = float(np.median(np.concatenate(arr_a)))
        med_b = float(np.median(np.concatenate(arr_b)))
        diff_est = med_a - med_b
        nc_a, nc_b = len(arr_a), len(arr_b)
        if nc_a == 1 and nc_b == 1:
            ci_lo, ci_hi = diff_est, diff_est
        else:
            rng = np.random.default_rng(rng_seed)
            idx_a = rng.integers(0, nc_a, size=(n_boot, nc_a))
            idx_b = rng.integers(0, nc_b, size=(n_boot, nc_b))
            diffs = np.empty(n_boot, dtype=float)
            for i in range(n_boot):
                sa = np.concatenate([arr_a[k] for k in idx_a[i]])
                sb = np.concatenate([arr_b[k] for k in idx_b[i]])
                diffs[i] = float(np.median(sa) - np.median(sb))
            ci_lo = float(np.quantile(diffs, alpha / 2.0))
            ci_hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
        return {
            "median_a": med_a,
            "median_b": med_b,
            "diff_median_a_minus_b": diff_est,
            "diff_ci_low": ci_lo,
            "diff_ci_high": ci_hi,
            "n_clusters_a": nc_a,
            "n_clusters_b": nc_b,
            "small_sample_warning": bool(min(nc_a, nc_b) < 10),
        }

    # Matched confirmed-regime comparisons
    pair_counter = 0
    for regime in shared_confirmed_regimes:
        reg_df = clean[clean["shot_clock_regime"] == regime]
        for phase in ("shot_1_of_visit", "shot_2plus_runout"):
            ph_df = reg_df[reg_df["shot_phase"] == phase]
            present_cohorts = sorted(ph_df[cohort_col].astype(str).unique().tolist())
            for i in range(len(present_cohorts)):
                for j in range(i + 1, len(present_cohorts)):
                    ca, cb = present_cohorts[i], present_cohorts[j]
                    sub_a = ph_df[ph_df[cohort_col].astype(str) == ca]
                    sub_b = ph_df[ph_df[cohort_col].astype(str) == cb]
                    if sub_a.empty or sub_b.empty:
                        continue
                    res = _pairwise_boot_diff(sub_a, sub_b, seed + pair_counter)
                    pair_counter += 1
                    comp_rows.append(
                        {
                            "shot_clock_regime": regime,
                            "shot_phase": phase,
                            "cohort_a": ca,
                            "cohort_b": cb,
                            **res,
                            "unmatched_regime_warning": False,
                        }
                    )

    # Optional explicit override for exploratory diagnostic comparison only
    if not shared_confirmed_regimes and allow_unmatched_regimes and len(cohorts) >= 2:
        for phase in ("shot_1_of_visit", "shot_2plus_runout"):
            ph_df = clean[clean["shot_phase"] == phase]
            present_cohorts = sorted(ph_df[cohort_col].astype(str).unique().tolist())
            for i in range(len(present_cohorts)):
                for j in range(i + 1, len(present_cohorts)):
                    ca, cb = present_cohorts[i], present_cohorts[j]
                    sub_a = ph_df[ph_df[cohort_col].astype(str) == ca]
                    sub_b = ph_df[ph_df[cohort_col].astype(str) == cb]
                    if sub_a.empty or sub_b.empty:
                        continue
                    res = _pairwise_boot_diff(sub_a, sub_b, seed + pair_counter)
                    pair_counter += 1
                    comp_rows.append(
                        {
                            "shot_clock_regime": "UNMATCHED_REGIMES",
                            "shot_phase": phase,
                            "cohort_a": ca,
                            "cohort_b": cb,
                            **res,
                            "unmatched_regime_warning": True,
                        }
                    )

    return {
        "comparable": comparable,
        "head_to_head_refused": head_to_head_refused,
        "guard_reason": " ".join(guard_reasons) if guard_reasons else None,
        "regimes_by_cohort": regimes_by_cohort,
        "stratified_summary": stratified,
        "comparisons": pd.DataFrame(comp_rows, columns=comp_cols),
    }


# ---------------------------------------------------------------------------
# 4. Rack & Break metrics (International 8-Ball Rules)
# ---------------------------------------------------------------------------


def summarize_rack_metrics(
    racks_df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("cohort",),
    cluster_col: str = "match_id",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Summarize break outcomes and Rack & Dish rates under International 8-Ball Rules.

    Rules enforced:
    - ``illegal_3pt_rerack`` is tracked separately and NEVER counted as a
      completed frame, legal break, dry break, or Rack & Dish.
    - ``eight_ball_on_break_respotted`` is tracked separately and NEVER treated
      as an automatic Golden Break win.
    - Reports Rack & Dish per **total legal breaks** AND per **wet legal breaks**,
      each with both Wilson score CIs and cluster-bootstrap CIs.
    """
    gcols = _normalize_group_cols(group_cols)
    df = _ensure_cluster_col(racks_df.copy(), cluster_col)

    out_cols = list(gcols) + [
        "n_total_break_attempts",
        "n_illegal_3pt_reracks",
        "illegal_3pt_rerack_rate",
        "illegal_3pt_rerack_wilson_low",
        "illegal_3pt_rerack_wilson_high",
        "n_completed_frames",
        "n_legal_breaks",
        "n_wet_legal_breaks",
        "n_dry_legal_breaks",
        "n_foul_breaks",
        "n_eight_ball_on_break_respotted",
        "legal_break_rate",
        "legal_break_wilson_low",
        "legal_break_wilson_high",
        "wet_break_rate",
        "wet_break_wilson_low",
        "wet_break_wilson_high",
        "dry_break_rate",
        "dry_break_wilson_low",
        "dry_break_wilson_high",
        "foul_break_rate",
        "foul_break_wilson_low",
        "foul_break_wilson_high",
        "n_rack_and_dish",
        "rd_per_legal_break_rate",
        "rd_per_legal_break_wilson_low",
        "rd_per_legal_break_wilson_high",
        "rd_per_legal_break_boot_low",
        "rd_per_legal_break_boot_high",
        "rd_per_wet_break_rate",
        "rd_per_wet_break_wilson_low",
        "rd_per_wet_break_wilson_high",
        "rd_per_wet_break_boot_low",
        "rd_per_wet_break_boot_high",
        "n_clusters",
        "small_sample_warning",
    ]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    outcome = (
        df["break_outcome"].fillna("").astype(str).str.strip().str.lower()
        if "break_outcome" in df.columns
        else pd.Series("", index=df.index)
    )
    is_rerack = outcome == "illegal_3pt_rerack"

    if "is_completed_frame" in df.columns:
        is_completed = _coerce_bool_series(df["is_completed_frame"], default=True) & ~is_rerack
    else:
        is_completed = ~is_rerack

    if "is_legal_break" in df.columns:
        is_legal = _coerce_bool_series(df["is_legal_break"], default=False) & ~is_rerack
    else:
        is_legal = outcome.isin({"wet_legal", "dry_legal", "scratch_or_foul"})

    is_wet = (outcome == "wet_legal") & is_legal
    is_dry = (outcome == "dry_legal") & is_legal
    is_foul = (outcome == "scratch_or_foul") & is_completed

    if "eight_ball_on_break_respotted" in df.columns:
        is_8b_respot = _coerce_bool_series(df["eight_ball_on_break_respotted"], default=False)
    else:
        is_8b_respot = pd.Series(False, index=df.index)

    if "rack_and_dish" in df.columns:
        # International 8-Ball Rules: never count illegal_3pt_rerack as Rack & Dish
        is_rd = _coerce_bool_series(df["rack_and_dish"], default=False) & ~is_rerack & is_completed
    else:
        is_rd = pd.Series(False, index=df.index)

    df["_is_rerack"] = is_rerack.astype(int)
    df["_is_completed"] = is_completed.astype(int)
    df["_is_legal"] = is_legal.astype(int)
    df["_is_wet"] = is_wet.astype(int)
    df["_is_dry"] = is_dry.astype(int)
    df["_is_foul"] = is_foul.astype(int)
    df["_is_8b_respot"] = is_8b_respot.astype(int)
    df["_is_rd"] = is_rd.astype(int)
    df["_is_rd_on_legal"] = (is_rd & is_legal).astype(int)
    df["_is_rd_on_wet"] = (is_rd & is_wet).astype(int)

    rows: list[dict[str, Any]] = []
    for idx_offset, (key_map, sub) in enumerate(_iter_groups(df, gcols)):
        n_attempts = int(len(sub))
        n_reracks = int(sub["_is_rerack"].sum())
        n_completed = int(sub["_is_completed"].sum())
        n_legal = int(sub["_is_legal"].sum())
        n_wet = int(sub["_is_wet"].sum())
        n_dry = int(sub["_is_dry"].sum())
        n_foul = int(sub["_is_foul"].sum())
        n_8b = int(sub["_is_8b_respot"].sum())
        n_rd = int(sub["_is_rd"].sum())
        n_rd_legal = int(sub["_is_rd_on_legal"].sum())
        n_rd_wet = int(sub["_is_rd_on_wet"].sum())

        w_rerack = wilson_ci(n_reracks, n_attempts, alpha=alpha)
        w_legal = wilson_ci(n_legal, n_attempts, alpha=alpha)
        w_wet = wilson_ci(n_wet, n_legal, alpha=alpha)
        w_dry = wilson_ci(n_dry, n_legal, alpha=alpha)
        w_foul = wilson_ci(n_foul, n_completed, alpha=alpha)
        w_rd_legal = wilson_ci(n_rd_legal, n_legal, alpha=alpha)
        w_rd_wet = wilson_ci(n_rd_wet, n_wet, alpha=alpha)

        b_rd_legal = cluster_bootstrap_rate_ci(
            sub,
            numerator_col="_is_rd_on_legal",
            denominator_col="_is_legal",
            cluster_col=cluster_col,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed + 2 * idx_offset,
        )
        b_rd_wet = cluster_bootstrap_rate_ci(
            sub,
            numerator_col="_is_rd_on_wet",
            denominator_col="_is_wet",
            cluster_col=cluster_col,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed + 2 * idx_offset + 1,
        )

        n_clusters = int(sub[cluster_col].dropna().nunique())
        row: dict[str, Any] = dict(key_map)
        row.update(
            {
                "n_total_break_attempts": n_attempts,
                "n_illegal_3pt_reracks": n_reracks,
                "illegal_3pt_rerack_rate": w_rerack["rate"],
                "illegal_3pt_rerack_wilson_low": w_rerack["ci_low"],
                "illegal_3pt_rerack_wilson_high": w_rerack["ci_high"],
                "n_completed_frames": n_completed,
                "n_legal_breaks": n_legal,
                "n_wet_legal_breaks": n_wet,
                "n_dry_legal_breaks": n_dry,
                "n_foul_breaks": n_foul,
                "n_eight_ball_on_break_respotted": n_8b,
                "legal_break_rate": w_legal["rate"],
                "legal_break_wilson_low": w_legal["ci_low"],
                "legal_break_wilson_high": w_legal["ci_high"],
                "wet_break_rate": w_wet["rate"],
                "wet_break_wilson_low": w_wet["ci_low"],
                "wet_break_wilson_high": w_wet["ci_high"],
                "dry_break_rate": w_dry["rate"],
                "dry_break_wilson_low": w_dry["ci_low"],
                "dry_break_wilson_high": w_dry["ci_high"],
                "foul_break_rate": w_foul["rate"],
                "foul_break_wilson_low": w_foul["ci_low"],
                "foul_break_wilson_high": w_foul["ci_high"],
                "n_rack_and_dish": n_rd,
                "rd_per_legal_break_rate": w_rd_legal["rate"],
                "rd_per_legal_break_wilson_low": w_rd_legal["ci_low"],
                "rd_per_legal_break_wilson_high": w_rd_legal["ci_high"],
                "rd_per_legal_break_boot_low": b_rd_legal["ci_low"],
                "rd_per_legal_break_boot_high": b_rd_legal["ci_high"],
                "rd_per_wet_break_rate": w_rd_wet["rate"],
                "rd_per_wet_break_wilson_low": w_rd_wet["ci_low"],
                "rd_per_wet_break_wilson_high": w_rd_wet["ci_high"],
                "rd_per_wet_break_boot_low": b_rd_wet["ci_low"],
                "rd_per_wet_break_boot_high": b_rd_wet["ci_high"],
                "n_clusters": n_clusters,
                "small_sample_warning": bool(n_clusters < 10),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows, columns=out_cols)


# ---------------------------------------------------------------------------
# 5. Reverse Dish & visit conversion context
# ---------------------------------------------------------------------------


def summarize_reverse_dish(
    racks_df: pd.DataFrame,
    visits_df: pd.DataFrame | None = None,
    group_cols: tuple[str, ...] = ("cohort",),
    alpha: float = 0.05,
) -> dict[str, pd.DataFrame]:
    """Summarize Reverse Dish frequency while preserving difficulty context.

    Preserves ``balls_remaining_at_visit_start`` (summary stats + per-count/bucket
    breakdown) and ``had_ball_in_hand`` (``True`` vs ``False`` stratified counts
    and Wilson CIs). When ``visits_df`` is provided, also reports Open-Table
    1-Visit Clearance rate and Ball-in-Hand conversion rate.
    """
    gcols = _normalize_group_cols(group_cols)
    df = racks_df.copy()

    if "break_outcome" in df.columns:
        is_rerack = (
            df["break_outcome"].fillna("").astype(str).str.strip().str.lower()
            == "illegal_3pt_rerack"
        )
    else:
        is_rerack = pd.Series(False, index=df.index)

    if "is_completed_frame" in df.columns:
        completed_mask = _coerce_bool_series(df["is_completed_frame"], default=True) & ~is_rerack
    else:
        completed_mask = ~is_rerack

    completed = df.loc[completed_mask].copy()
    if "reverse_dish" in completed.columns:
        completed["_is_rev_dish"] = _coerce_bool_series(completed["reverse_dish"], default=False)
    else:
        completed["_is_rev_dish"] = False

    if "had_ball_in_hand" in completed.columns:
        completed["_had_bih"] = completed["had_ball_in_hand"].map(
            lambda v: np.nan
            if pd.isna(v)
            else bool(_coerce_bool_series(pd.Series([v])).iloc[0])
        )
    else:
        completed["_had_bih"] = np.nan

    if "balls_remaining_at_visit_start" in completed.columns:
        completed["_balls_rem"] = pd.to_numeric(
            completed["balls_remaining_at_visit_start"], errors="coerce"
        )
    else:
        completed["_balls_rem"] = np.nan

    summary_cols = list(gcols) + [
        "n_completed_frames",
        "n_reverse_dish",
        "reverse_dish_rate",
        "reverse_dish_wilson_low",
        "reverse_dish_wilson_high",
        "n_reverse_dish_with_bih",
        "n_reverse_dish_no_bih",
        "bih_share_of_reverse_dish",
        "balls_remaining_n",
        "balls_remaining_median",
        "balls_remaining_q25",
        "balls_remaining_q75",
        "balls_remaining_min",
        "balls_remaining_max",
        "balls_remaining_mean",
        "n_open_table_clearances",
        "open_table_clearance_trials",
        "open_table_clearance_rate",
        "open_table_clearance_wilson_low",
        "open_table_clearance_wilson_high",
        "n_bih_visits",
        "n_bih_conversions",
        "bih_conversion_rate",
        "bih_conversion_wilson_low",
        "bih_conversion_wilson_high",
    ]
    bih_cols = list(gcols) + [
        "had_ball_in_hand",
        "n_reverse_dish",
        "n_completed_frames",
        "rate_of_completed_frames",
        "wilson_low",
        "wilson_high",
        "share_of_reverse_dishes",
        "balls_remaining_median",
        "balls_remaining_min",
        "balls_remaining_max",
    ]
    balls_cols = list(gcols) + [
        "balls_remaining_at_visit_start",
        "balls_remaining_bucket",
        "n_reverse_dish",
        "n_with_bih",
        "n_without_bih",
        "share_of_reverse_dishes",
    ]

    if completed.empty:
        return {
            "summary": pd.DataFrame(columns=summary_cols),
            "by_ball_in_hand": pd.DataFrame(columns=bih_cols),
            "by_balls_remaining": pd.DataFrame(columns=balls_cols),
        }

    # Pre-index visits_df by group_cols if available
    visits_by_key: dict[tuple[Any, ...], pd.DataFrame] = {}
    if visits_df is not None and not visits_df.empty and all(c in visits_df.columns for c in gcols):
        for k_map, v_sub in _iter_groups(visits_df, gcols):
            visits_by_key[tuple(k_map[c] for c in gcols)] = v_sub

    summary_rows: list[dict[str, Any]] = []
    bih_rows: list[dict[str, Any]] = []
    balls_rows: list[dict[str, Any]] = []

    for key_map, sub in _iter_groups(completed, gcols):
        n_frames = int(len(sub))
        rev = sub.loc[sub["_is_rev_dish"]].copy()
        n_rev = int(len(rev))
        w_rev = wilson_ci(n_rev, n_frames, alpha=alpha)

        n_rev_bih = int((rev["_had_bih"] == True).sum())  # noqa: E712
        n_rev_nobih = int((rev["_had_bih"] == False).sum())  # noqa: E712
        bih_share = (n_rev_bih / n_rev) if n_rev > 0 else float(np.nan)

        balls = rev["_balls_rem"].dropna().to_numpy(dtype=float)
        if balls.size > 0:
            b_q25, b_med, b_q75 = np.quantile(balls, [0.25, 0.50, 0.75])
            b_min, b_max, b_mean = float(balls.min()), float(balls.max()), float(balls.mean())
        else:
            b_q25 = b_med = b_q75 = b_min = b_max = b_mean = float(np.nan)

        # Optional visit-level context: Open-Table 1-Visit Clearance & BiH conversion
        key_tuple = tuple(key_map[c] for c in gcols)
        v_sub = visits_by_key.get(key_tuple)
        if v_sub is not None and not v_sub.empty:
            if "is_open_table_clearance" in v_sub.columns:
                n_otc = int(_coerce_bool_series(v_sub["is_open_table_clearance"]).sum())
                if "is_open_table_opportunity" in v_sub.columns:
                    otc_trials = int(_coerce_bool_series(v_sub["is_open_table_opportunity"]).sum())
                else:
                    otc_trials = max(n_frames, n_otc)
                w_otc = wilson_ci(n_otc, otc_trials, alpha=alpha)
            else:
                n_otc, otc_trials = 0, 0
                w_otc = wilson_ci(0, 0, alpha=alpha)

            if "had_ball_in_hand" in v_sub.columns:
                bih_visits = v_sub.loc[_coerce_bool_series(v_sub["had_ball_in_hand"])]
                n_bih_v = int(len(bih_visits))
                if "visit_won_rack" in bih_visits.columns:
                    n_bih_conv = int(_coerce_bool_series(bih_visits["visit_won_rack"]).sum())
                elif "cleared_table" in bih_visits.columns:
                    n_bih_conv = int(_coerce_bool_series(bih_visits["cleared_table"]).sum())
                elif "ended_with_pot" in bih_visits.columns:
                    ended_pot = _coerce_bool_series(bih_visits["ended_with_pot"])
                    ended_foul = (
                        _coerce_bool_series(bih_visits["ended_with_foul"])
                        if "ended_with_foul" in bih_visits.columns
                        else pd.Series(False, index=bih_visits.index)
                    )
                    ended_non_pot = (
                        _coerce_bool_series(bih_visits["ended_with_non_pot_turn_end"])
                        if "ended_with_non_pot_turn_end" in bih_visits.columns
                        else pd.Series(False, index=bih_visits.index)
                    )
                    n_bih_conv = int((ended_pot & ~ended_foul & ~ended_non_pot).sum())
                else:
                    n_bih_conv = 0
                w_bih_conv = wilson_ci(n_bih_conv, n_bih_v, alpha=alpha)
            else:
                n_bih_v, n_bih_conv = 0, 0
                w_bih_conv = wilson_ci(0, 0, alpha=alpha)
        else:
            n_otc, otc_trials = 0, 0
            w_otc = wilson_ci(0, 0, alpha=alpha)
            n_bih_v, n_bih_conv = 0, 0
            w_bih_conv = wilson_ci(0, 0, alpha=alpha)

        s_row: dict[str, Any] = dict(key_map)
        s_row.update(
            {
                "n_completed_frames": n_frames,
                "n_reverse_dish": n_rev,
                "reverse_dish_rate": w_rev["rate"],
                "reverse_dish_wilson_low": w_rev["ci_low"],
                "reverse_dish_wilson_high": w_rev["ci_high"],
                "n_reverse_dish_with_bih": n_rev_bih,
                "n_reverse_dish_no_bih": n_rev_nobih,
                "bih_share_of_reverse_dish": float(bih_share),
                "balls_remaining_n": int(balls.size),
                "balls_remaining_median": float(b_med),
                "balls_remaining_q25": float(b_q25),
                "balls_remaining_q75": float(b_q75),
                "balls_remaining_min": b_min,
                "balls_remaining_max": b_max,
                "balls_remaining_mean": b_mean,
                "n_open_table_clearances": n_otc,
                "open_table_clearance_trials": otc_trials,
                "open_table_clearance_rate": w_otc["rate"],
                "open_table_clearance_wilson_low": w_otc["ci_low"],
                "open_table_clearance_wilson_high": w_otc["ci_high"],
                "n_bih_visits": n_bih_v,
                "n_bih_conversions": n_bih_conv,
                "bih_conversion_rate": w_bih_conv["rate"],
                "bih_conversion_wilson_low": w_bih_conv["ci_low"],
                "bih_conversion_wilson_high": w_bih_conv["ci_high"],
            }
        )
        summary_rows.append(s_row)

        # Stratified by had_ball_in_hand (True vs False)
        for bih_flag in (True, False):
            rev_bih = rev.loc[rev["_had_bih"] == bih_flag]
            n_sub = int(len(rev_bih))
            w_sub = wilson_ci(n_sub, n_frames, alpha=alpha)
            b_vals = rev_bih["_balls_rem"].dropna().to_numpy(dtype=float)
            b_row: dict[str, Any] = dict(key_map)
            b_row.update(
                {
                    "had_ball_in_hand": bih_flag,
                    "n_reverse_dish": n_sub,
                    "n_completed_frames": n_frames,
                    "rate_of_completed_frames": w_sub["rate"],
                    "wilson_low": w_sub["ci_low"],
                    "wilson_high": w_sub["ci_high"],
                    "share_of_reverse_dishes": (n_sub / n_rev) if n_rev > 0 else float(np.nan),
                    "balls_remaining_median": float(np.median(b_vals)) if b_vals.size > 0 else float(np.nan),
                    "balls_remaining_min": float(b_vals.min()) if b_vals.size > 0 else float(np.nan),
                    "balls_remaining_max": float(b_vals.max()) if b_vals.size > 0 else float(np.nan),
                }
            )
            bih_rows.append(b_row)

        # Per balls_remaining_at_visit_start breakdown
        if not rev.empty:
            for b_count, b_sub in rev.groupby("_balls_rem", dropna=False, sort=True):
                n_b = int(len(b_sub))
                balls_row: dict[str, Any] = dict(key_map)
                balls_row.update(
                    {
                        "balls_remaining_at_visit_start": (
                            np.nan if pd.isna(b_count) else int(round(float(b_count)))
                        ),
                        "balls_remaining_bucket": _balls_remaining_bucket(b_count),
                        "n_reverse_dish": n_b,
                        "n_with_bih": int((b_sub["_had_bih"] == True).sum()),  # noqa: E712
                        "n_without_bih": int((b_sub["_had_bih"] == False).sum()),  # noqa: E712
                        "share_of_reverse_dishes": (n_b / n_rev) if n_rev > 0 else float(np.nan),
                    }
                )
                balls_rows.append(balls_row)

    return {
        "summary": pd.DataFrame(summary_rows, columns=summary_cols),
        "by_ball_in_hand": pd.DataFrame(bih_rows, columns=bih_cols),
        "by_balls_remaining": pd.DataFrame(balls_rows, columns=balls_cols),
    }


# ---------------------------------------------------------------------------
# 6. Blinded label join & shot-intent adjudication metrics
# ---------------------------------------------------------------------------


def join_blinded_labels(
    labels_df: pd.DataFrame,
    unblinding_key_df: pd.DataFrame,
    deduplicate_primary: bool = True,
) -> pd.DataFrame:
    """Join blinded reviewer labels onto the private unblinding key.

    Parameters
    ----------
    labels_df:
        Blinded CSV exported by ``tools/clip_reviewer.html`` with columns
        ``clip_id,category_key,category_code,difficulty_code,notes,reviewed_at_utc,playback_count``.
    unblinding_key_df:
        Private unblinding key produced by ``clips.plan_blinded_review_queue``.
    deduplicate_primary:
        When ``True`` (default), filters out intra-rater duplicate QC clips
        (``is_duplicate == True``) so headline counts never double-count events.
    """
    if "clip_id" not in labels_df.columns:
        raise ValueError("labels_df must contain 'clip_id'.")
    if "clip_id" not in unblinding_key_df.columns:
        raise ValueError("unblinding_key_df must contain 'clip_id'.")

    lbl = labels_df.copy()
    key = unblinding_key_df.copy()
    lbl["clip_id"] = lbl["clip_id"].astype(str).str.strip()
    key["clip_id"] = key["clip_id"].astype(str).str.strip()

    if lbl["clip_id"].duplicated().any():
        dup_ids = lbl.loc[lbl["clip_id"].duplicated(), "clip_id"].tolist()[:5]
        raise ValueError(f"Duplicate clip_id rows in labels_df: {dup_ids}")
    if key["clip_id"].duplicated().any():
        dup_ids = key.loc[key["clip_id"].duplicated(), "clip_id"].tolist()[:5]
        raise ValueError(f"Duplicate clip_id rows in unblinding_key_df: {dup_ids}")

    # Avoid column collisions if both frames carry optional columns like notes
    overlap = [c for c in key.columns if c in lbl.columns and c != "clip_id"]
    if overlap:
        key = key.rename(columns={c: f"key_{c}" for c in overlap})

    joined = lbl.merge(key, on="clip_id", how="inner", validate="one_to_one")

    if "is_duplicate" in joined.columns:
        joined["is_duplicate"] = _coerce_bool_series(joined["is_duplicate"], default=False)
    else:
        joined["is_duplicate"] = False

    if "category_code" in joined.columns:
        joined["category_code"] = (
            joined["category_code"].fillna("").astype(str).str.strip().str.lower()
        )
    if "difficulty_code" in joined.columns:
        joined["difficulty_code"] = (
            joined["difficulty_code"].fillna("").astype(str).str.strip().str.lower()
        )

    if deduplicate_primary:
        joined = joined.loc[~joined["is_duplicate"]].copy()

    # Backfill clickable youtube_url when youtube_id and youtube_t_sec are present
    if {"youtube_id", "youtube_t_sec"}.issubset(joined.columns):
        if "youtube_url" not in joined.columns:
            joined["youtube_url"] = ""
        missing_url = joined["youtube_url"].isna() | (
            joined["youtube_url"].astype(str).str.strip() == ""
        )
        for idx in joined.index[missing_url]:
            yid = joined.at[idx, "youtube_id"]
            tsec = joined.at[idx, "youtube_t_sec"]
            if pd.notna(yid) and str(yid).strip() and pd.notna(tsec):
                joined.at[idx, "youtube_url"] = build_youtube_url(str(yid), float(tsec))

    return joined.reset_index(drop=True)


def _count_racks_for_group(
    racks_df: pd.DataFrame | None,
    visits_df: pd.DataFrame | None,
    gcols: tuple[str, ...],
    key_map: dict[str, Any],
) -> int:
    """Count completed racks for a cohort or per-player group."""
    if racks_df is not None and not racks_df.empty and all(c in racks_df.columns for c in gcols):
        sub = racks_df.copy()
        for c, v in key_map.items():
            sub = sub[sub[c] == v]
        if "break_outcome" in sub.columns:
            sub = sub[
                sub["break_outcome"].fillna("").astype(str).str.strip().str.lower()
                != "illegal_3pt_rerack"
            ]
        if "is_completed_frame" in sub.columns:
            sub = sub[_coerce_bool_series(sub["is_completed_frame"], default=True)]
        return int(len(sub))

    # Per-player rack count fallback via visits_df unique (match_id, rack_number)
    if (
        visits_df is not None
        and not visits_df.empty
        and all(c in visits_df.columns for c in gcols)
        and {"match_id", "rack_number"}.issubset(visits_df.columns)
    ):
        v_sub = visits_df.copy()
        for c, v in key_map.items():
            v_sub = v_sub[v_sub[c] == v]
        return int(v_sub[["match_id", "rack_number"]].drop_duplicates().shape[0])

    return 0


def summarize_intent_metrics(
    adjudicated_df: pd.DataFrame,
    visits_df: pd.DataFrame | None = None,
    racks_df: pd.DataFrame | None = None,
    group_cols: tuple[str, ...] = ("cohort",),
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Summarize adjudicated turn-ending shot intent metrics.

    Automatically deduplicates ``is_duplicate == True`` rows if present,
    excludes triage key ``"0"`` (``category_code == "not_turn_ending_pot"``),
    and excludes missing/blank unlabeled rows (``category_code`` empty or
    ``NaN``) from ``n_adjudicated_clips``, tactical rates, and unforced-miss
    denominators while reporting ``excluded_not_turn_end_count`` and
    ``unlabeled_clip_count`` for audit transparency. Supports both regional
    cohort summaries (``group_cols=("cohort",)``) and per-player breakdowns
    (``group_cols=("cohort", "player")``).
    """
    gcols = _normalize_group_cols(group_cols)
    df = adjudicated_df.copy()

    if "is_duplicate" in df.columns:
        df = df.loc[~_coerce_bool_series(df["is_duplicate"], default=False)].copy()

    out_cols = list(gcols) + [
        "n_adjudicated_clips",
        "excluded_not_turn_end_count",
        "unlabeled_clip_count",
        "n_unforced_pot_miss",
        "n_intentional_safety",
        "n_intentional_snooker",
        "n_two_way_shot",
        "n_forced_escape_unclassifiable",
        "unforced_miss_share",
        "intentional_safety_rate",
        "intentional_snooker_rate",
        "two_way_shot_rate",
        "forced_escape_rate",
        "defensive_intent_rate",
        "n_miss_routine",
        "n_miss_medium",
        "n_miss_tough",
        "miss_routine_share",
        "miss_medium_share",
        "miss_tough_share",
        "n_racks",
        "n_visits",
        "n_visit_shots",
        "n_foul_visits",
        "foul_rate_per_visit",
        "foul_rate_wilson_low",
        "foul_rate_wilson_high",
        "estimated_pot_attempts",
        "unforced_misses_per_rack",
        "unforced_misses_per_visit",
        "unforced_misses_per_100_pot_attempts",
        "unforced_misses_per_100_wilson_low",
        "unforced_misses_per_100_wilson_high",
    ]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    if "category_code" not in df.columns:
        raise ValueError("adjudicated_df must contain 'category_code'.")
    norm_cat = df["category_code"].fillna("").astype(str).str.strip().str.lower()
    df["category_code"] = norm_cat.where(~norm_cat.isin({"nan", "none", "null"}), "")
    if "difficulty_code" in df.columns:
        df["difficulty_code"] = (
            df["difficulty_code"].fillna("").astype(str).str.strip().str.lower()
        )
    else:
        df["difficulty_code"] = ""

    # Determine union of groups across adjudicated_df and visits_df (if provided)
    group_frames = _iter_groups(df, gcols)
    rows: list[dict[str, Any]] = []

    for key_map, sub in group_frames:
        unlabeled_mask = sub["category_code"] == ""
        n_unlabeled = int(unlabeled_mask.sum())
        excluded_mask = sub["category_code"].isin(EXCLUSION_CATEGORY_CODES)
        n_excluded_not_turn_end = int(excluded_mask.sum())
        valid_sub = sub.loc[~(excluded_mask | unlabeled_mask)]

        n_adj = int(len(valid_sub))
        cats = valid_sub["category_code"]
        n_miss = int((cats == "unforced_pot_miss").sum())
        n_safe = int((cats == "intentional_safety").sum())
        n_snook = int((cats == "intentional_snooker").sum())
        n_twoway = int((cats == "two_way_shot").sum())
        n_forced = int((cats == "forced_escape_unclassifiable").sum())

        miss_sub = valid_sub.loc[cats == "unforced_pot_miss"]
        n_routine = int((miss_sub["difficulty_code"] == "routine").sum())
        n_medium = int((miss_sub["difficulty_code"] == "medium").sum())
        n_tough = int((miss_sub["difficulty_code"] == "tough").sum())

        n_racks = _count_racks_for_group(racks_df, visits_df, gcols, key_map)

        if visits_df is not None and not visits_df.empty and all(c in visits_df.columns for c in gcols):
            v_sub = visits_df.copy()
            for c, v in key_map.items():
                v_sub = v_sub[v_sub[c] == v]
            n_visits = int(len(v_sub))
            n_visit_shots = (
                int(pd.to_numeric(v_sub["shot_count"], errors="coerce").fillna(0).sum())
                if "shot_count" in v_sub.columns
                else 0
            )
            n_fouls = (
                int(_coerce_bool_series(v_sub["ended_with_foul"], default=False).sum())
                if "ended_with_foul" in v_sub.columns
                else 0
            )
            w_foul = wilson_ci(n_fouls, n_visits, alpha=alpha)
            est_pots = max(0, n_visit_shots - (n_safe + n_snook) - n_fouls)
            if est_pots > 0:
                per_100 = 100.0 * n_miss / est_pots
                if n_miss <= est_pots:
                    w_pot = wilson_ci(n_miss, est_pots, alpha=alpha)
                    per_100_lo = 100.0 * w_pot["ci_low"]
                    per_100_hi = 100.0 * w_pot["ci_high"]
                else:
                    per_100_lo = float(np.nan)
                    per_100_hi = float(np.nan)
            else:
                per_100 = per_100_lo = per_100_hi = float(np.nan)
        else:
            n_visits = 0
            n_visit_shots = 0
            n_fouls = 0
            w_foul = wilson_ci(0, 0, alpha=alpha)
            est_pots = 0
            per_100 = per_100_lo = per_100_hi = float(np.nan)

        row: dict[str, Any] = dict(key_map)
        row.update(
            {
                "n_adjudicated_clips": n_adj,
                "excluded_not_turn_end_count": n_excluded_not_turn_end,
                "unlabeled_clip_count": n_unlabeled,
                "n_unforced_pot_miss": n_miss,
                "n_intentional_safety": n_safe,
                "n_intentional_snooker": n_snook,
                "n_two_way_shot": n_twoway,
                "n_forced_escape_unclassifiable": n_forced,
                "unforced_miss_share": (n_miss / n_adj) if n_adj > 0 else float(np.nan),
                "intentional_safety_rate": (n_safe / n_adj) if n_adj > 0 else float(np.nan),
                "intentional_snooker_rate": (n_snook / n_adj) if n_adj > 0 else float(np.nan),
                "two_way_shot_rate": (n_twoway / n_adj) if n_adj > 0 else float(np.nan),
                "forced_escape_rate": (n_forced / n_adj) if n_adj > 0 else float(np.nan),
                "defensive_intent_rate": (
                    (n_safe + n_snook + n_twoway) / n_adj if n_adj > 0 else float(np.nan)
                ),
                "n_miss_routine": n_routine,
                "n_miss_medium": n_medium,
                "n_miss_tough": n_tough,
                "miss_routine_share": (n_routine / n_miss) if n_miss > 0 else float(np.nan),
                "miss_medium_share": (n_medium / n_miss) if n_miss > 0 else float(np.nan),
                "miss_tough_share": (n_tough / n_miss) if n_miss > 0 else float(np.nan),
                "n_racks": n_racks,
                "n_visits": n_visits,
                "n_visit_shots": n_visit_shots,
                "n_foul_visits": n_fouls,
                "foul_rate_per_visit": w_foul["rate"],
                "foul_rate_wilson_low": w_foul["ci_low"],
                "foul_rate_wilson_high": w_foul["ci_high"],
                "estimated_pot_attempts": est_pots,
                "unforced_misses_per_rack": (n_miss / n_racks) if n_racks > 0 else float(np.nan),
                "unforced_misses_per_visit": (n_miss / n_visits) if n_visits > 0 else float(np.nan),
                "unforced_misses_per_100_pot_attempts": per_100,
                "unforced_misses_per_100_wilson_low": per_100_lo,
                "unforced_misses_per_100_wilson_high": per_100_hi,
            }
        )
        rows.append(row)

    return pd.DataFrame(rows, columns=out_cols)


# ---------------------------------------------------------------------------
# 7. Blinded intra-rater Cohen's kappa
# ---------------------------------------------------------------------------


def compute_intrarater_kappa(
    labels_df: pd.DataFrame,
    unblinding_key_df: pd.DataFrame,
    category_col: str = "category_code",
    include_difficulty: bool = False,
) -> dict[str, Any]:
    """Compute intra-rater Cohen's kappa on blinded duplicate clip pairs.

    Pairs each duplicate clip (``is_duplicate == True``) with its original clip
    via ``duplicate_of_clip_id`` (falling back to shared ``canonical_event_id``).
    """
    joined = join_blinded_labels(
        labels_df, unblinding_key_df, deduplicate_primary=False
    )
    if category_col not in joined.columns:
        raise ValueError(f"category_col {category_col!r} not found in joined labels.")

    base_label = joined[category_col].fillna("").astype(str).str.strip().str.lower()
    if include_difficulty and "difficulty_code" in joined.columns:
        diff = joined["difficulty_code"].fillna("").astype(str).str.strip().str.lower()
        joined["_label"] = np.where(
            (base_label != "") & (diff != ""),
            base_label + ":" + diff,
            base_label,
        )
    else:
        joined["_label"] = base_label

    orig_df = joined.loc[~joined["is_duplicate"]].copy()
    dup_df = joined.loc[joined["is_duplicate"]].copy()

    orig_by_clip = orig_df.set_index("clip_id", drop=False)
    orig_by_event = (
        orig_df.drop_duplicates(subset=["canonical_event_id"]).set_index(
            "canonical_event_id", drop=False
        )
        if "canonical_event_id" in orig_df.columns
        else pd.DataFrame()
    )

    pair_records: list[dict[str, Any]] = []
    for _, dup_row in dup_df.iterrows():
        orig_row = None
        dup_of = dup_row.get("duplicate_of_clip_id")
        if pd.notna(dup_of) and str(dup_of).strip() in orig_by_clip.index:
            orig_row = orig_by_clip.loc[str(dup_of).strip()]
        elif (
            "canonical_event_id" in dup_row.index
            and pd.notna(dup_row["canonical_event_id"])
            and dup_row["canonical_event_id"] in orig_by_event.index
        ):
            orig_row = orig_by_event.loc[dup_row["canonical_event_id"]]

        if orig_row is None:
            continue

        lbl_orig = str(orig_row["_label"]).strip()
        lbl_dup = str(dup_row["_label"]).strip()
        if not lbl_orig or not lbl_dup:
            continue

        pair_records.append(
            {
                "canonical_event_id": dup_row.get("canonical_event_id"),
                "original_clip_id": str(orig_row["clip_id"]),
                "duplicate_clip_id": str(dup_row["clip_id"]),
                "original_label": lbl_orig,
                "duplicate_label": lbl_dup,
                "agree": bool(lbl_orig == lbl_dup),
            }
        )

    pair_details = pd.DataFrame(
        pair_records,
        columns=[
            "canonical_event_id",
            "original_clip_id",
            "duplicate_clip_id",
            "original_label",
            "duplicate_label",
            "agree",
        ],
    )
    n_pairs = int(len(pair_details))

    if n_pairs == 0:
        return {
            "kappa": float(np.nan),
            "observed_agreement": float(np.nan),
            "expected_agreement": float(np.nan),
            "n_pairs": 0,
            "confusion_matrix": pd.DataFrame(),
            "pair_details": pair_details,
            "note": "No labeled original/duplicate clip pairs available.",
        }

    classes = sorted(
        set(pair_details["original_label"]).union(set(pair_details["duplicate_label"]))
    )
    cm = pd.crosstab(
        pair_details["original_label"],
        pair_details["duplicate_label"],
        rownames=["original_label"],
        colnames=["duplicate_label"],
    ).reindex(index=classes, columns=classes, fill_value=0)

    po = float(pair_details["agree"].mean())
    p_orig = cm.sum(axis=1).to_numpy(dtype=float) / n_pairs
    p_dup = cm.sum(axis=0).to_numpy(dtype=float) / n_pairs
    pe = float(np.sum(p_orig * p_dup))

    note: str | None = None
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        kappa = 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
        note = (
            "Perfect single-class agreement (expected_agreement == 1.0); "
            "kappa set to 1.0 by convention."
            if kappa == 1.0
            else "Degenerate expected_agreement == 1.0."
        )
    else:
        kappa = float((po - pe) / (1.0 - pe))

    return {
        "kappa": kappa,
        "observed_agreement": po,
        "expected_agreement": pe,
        "n_pairs": n_pairs,
        "confusion_matrix": cm,
        "pair_details": pair_details,
        "note": note,
    }


# ---------------------------------------------------------------------------
# 8. Clickable YouTube timestamp URL & Public Evidence Ledger
# ---------------------------------------------------------------------------


def build_youtube_url(youtube_id: str, t_sec: float) -> str:
    """Build a canonical clickable public YouTube timestamp URL (``?t=...s``)."""
    yid = str(youtube_id).strip()
    if not yid:
        raise ValueError("youtube_id must be a non-empty string.")
    t_val = float(t_sec)
    if not math.isfinite(t_val):
        raise ValueError(f"t_sec must be finite, got {t_sec!r}")
    t_int = int(round(max(0.0, t_val)))
    return f"https://www.youtube.com/watch?v={yid}&t={t_int}s"


def _resolve_youtube_url(row: pd.Series) -> str:
    url = row.get("youtube_url")
    if pd.notna(url) and str(url).strip():
        return str(url).strip()
    yid = row.get("youtube_id")
    tsec = row.get("youtube_t_sec")
    if pd.notna(yid) and str(yid).strip() and pd.notna(tsec):
        try:
            return build_youtube_url(str(yid), float(tsec))
        except ValueError:
            return ""
    return ""


def build_evidence_ledger(
    racks_df: pd.DataFrame,
    adjudicated_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the public clickable YouTube ``?t=...s`` evidence ledger.

    Includes every counted:
    - ``rack_and_dish`` (excluding ``illegal_3pt_rerack``)
    - ``reverse_dish`` (excluding ``illegal_3pt_rerack``; preserves
      ``balls_remaining_at_visit_start`` and ``had_ball_in_hand``)
    - ``unforced_pot_miss`` (deduplicated primary clips from ``adjudicated_df``;
      preserves ``difficulty_code``)
    """
    records: list[dict[str, Any]] = []

    # Map (match_id, rack_number) and match_id -> shot_clock_regime for enrichment
    rack_clock_map: dict[tuple[str, Any], str] = {}
    match_clock_map: dict[str, str] = {}

    if racks_df is not None and not racks_df.empty:
        rdf = racks_df.copy()
        if "break_outcome" in rdf.columns:
            not_rerack = (
                rdf["break_outcome"].fillna("").astype(str).str.strip().str.lower()
                != "illegal_3pt_rerack"
            )
        else:
            not_rerack = pd.Series(True, index=rdf.index)

        if "shot_clock_regime" in rdf.columns:
            for _, r in rdf.iterrows():
                mid = str(r.get("match_id", ""))
                reg = (
                    str(r["shot_clock_regime"]).strip()
                    if pd.notna(r["shot_clock_regime"])
                    and str(r["shot_clock_regime"]).strip()
                    else "unconfirmed"
                )
                match_clock_map.setdefault(mid, reg)
                if "rack_number" in rdf.columns and pd.notna(r.get("rack_number")):
                    rack_clock_map[(mid, r["rack_number"])] = reg

        rd_mask = (
            _coerce_bool_series(rdf["rack_and_dish"], default=False) & not_rerack
            if "rack_and_dish" in rdf.columns
            else pd.Series(False, index=rdf.index)
        )
        for _, r in rdf.loc[rd_mask].iterrows():
            reg = r.get("shot_clock_regime")
            records.append(
                {
                    "event_type": "rack_and_dish",
                    "match_id": r.get("match_id"),
                    "cohort": r.get("cohort"),
                    "player": r.get("breaker", r.get("winner")),
                    "rack_number": r.get("rack_number"),
                    "visit_number": 1,
                    "source_shot_id": r.get("break_shot_id"),
                    "shot_clock_regime": (
                        str(reg).strip() if pd.notna(reg) and str(reg).strip() else "unconfirmed"
                    ),
                    "balls_remaining_at_visit_start": np.nan,
                    "had_ball_in_hand": False,
                    "difficulty_code": "",
                    "youtube_t_sec": r.get("youtube_t_sec"),
                    "youtube_url": _resolve_youtube_url(r),
                    "notes": r.get("notes", ""),
                }
            )

        rev_mask = (
            _coerce_bool_series(rdf["reverse_dish"], default=False) & not_rerack
            if "reverse_dish" in rdf.columns
            else pd.Series(False, index=rdf.index)
        )
        for _, r in rdf.loc[rev_mask].iterrows():
            reg = r.get("shot_clock_regime")
            player = r.get("reverse_dish_player")
            if pd.isna(player) or not str(player).strip():
                player = r.get("winner")
            records.append(
                {
                    "event_type": "reverse_dish",
                    "match_id": r.get("match_id"),
                    "cohort": r.get("cohort"),
                    "player": player,
                    "rack_number": r.get("rack_number"),
                    "visit_number": np.nan,
                    "source_shot_id": r.get("break_shot_id"),
                    "shot_clock_regime": (
                        str(reg).strip() if pd.notna(reg) and str(reg).strip() else "unconfirmed"
                    ),
                    "balls_remaining_at_visit_start": r.get(
                        "balls_remaining_at_visit_start", np.nan
                    ),
                    "had_ball_in_hand": r.get("had_ball_in_hand", np.nan),
                    "difficulty_code": "",
                    "youtube_t_sec": r.get("youtube_t_sec"),
                    "youtube_url": _resolve_youtube_url(r),
                    "notes": r.get("notes", ""),
                }
            )

    if adjudicated_df is not None and not adjudicated_df.empty:
        adf = adjudicated_df.copy()
        if "is_duplicate" in adf.columns:
            adf = adf.loc[~_coerce_bool_series(adf["is_duplicate"], default=False)]
        if "category_code" in adf.columns:
            misses = adf.loc[
                adf["category_code"].fillna("").astype(str).str.strip().str.lower()
                == "unforced_pot_miss"
            ]
            for _, r in misses.iterrows():
                mid = str(r.get("match_id", ""))
                rnum = r.get("rack_number")
                reg = r.get("shot_clock_regime")
                if pd.isna(reg) or not str(reg).strip():
                    reg = rack_clock_map.get(
                        (mid, rnum), match_clock_map.get(mid, "unconfirmed")
                    )
                records.append(
                    {
                        "event_type": "unforced_pot_miss",
                        "match_id": r.get("match_id"),
                        "cohort": r.get("cohort"),
                        "player": r.get("player"),
                        "rack_number": rnum,
                        "visit_number": r.get("visit_number", np.nan),
                        "source_shot_id": r.get("source_shot_id", r.get("clip_id")),
                        "shot_clock_regime": str(reg).strip(),
                        "balls_remaining_at_visit_start": r.get(
                            "balls_remaining_at_visit_start", np.nan
                        ),
                        "had_ball_in_hand": r.get("had_ball_in_hand", np.nan),
                        "difficulty_code": (
                            str(r.get("difficulty_code", "")).strip().lower()
                            if pd.notna(r.get("difficulty_code"))
                            else ""
                        ),
                        "youtube_t_sec": r.get("youtube_t_sec"),
                        "youtube_url": _resolve_youtube_url(r),
                        "notes": r.get("notes", ""),
                    }
                )

    ledger = pd.DataFrame(records, columns=list(EVIDENCE_LEDGER_COLUMNS))
    if not ledger.empty:
        ledger = ledger.sort_values(
            by=["cohort", "match_id", "rack_number", "youtube_t_sec", "event_type"],
            na_position="last",
            kind="mergesort",
        ).reset_index(drop=True)
    return ledger


# ---------------------------------------------------------------------------
# 9. Timing & Signal Quality Audit
# ---------------------------------------------------------------------------


def summarize_timing_quality(
    shots_df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("match_id",),
) -> pd.DataFrame:
    """Summarize kinematics timing, audio-snap, censoring, and pot-delta quality.

    Useful for Milestone 1/2 parity audits comparing UK vs. Moroccan broadcasts
    on audio-snap rate, SNR, camera-cut censoring, valid pace availability, and
    (when ``estimated_balls_potted`` is present) deterministic pot classification.
    """
    gcols = _normalize_group_cols(group_cols)
    has_pot_est = "estimated_balls_potted" in shots_df.columns

    out_cols = list(gcols) + [
        "n_shots",
        "n_audio_snapped",
        "audio_snap_rate",
        "n_visual_only",
        "median_audio_snr_db",
        "n_timing_censored",
        "timing_censored_rate",
        "n_valid_pace",
    ]
    if has_pot_est:
        out_cols.extend(["n_est_non_pot", "n_est_pot", "n_est_pot_uncertain"])

    if shots_df.empty:
        return pd.DataFrame(columns=out_cols)

    df = shots_df.copy()
    rows: list[dict[str, Any]] = []

    for key_map, sub in _iter_groups(df, gcols):
        n_shots = int(len(sub))

        if "timing_source" in sub.columns:
            tsrc = sub["timing_source"].fillna("").astype(str).str.strip().str.lower()
            n_audio_snapped = int((tsrc == "visual_audio_snap").sum())
            n_visual_only = int((tsrc == "visual_only").sum())
        else:
            n_audio_snapped = 0
            n_visual_only = 0

        if "audio_snr_db" in sub.columns:
            snr = pd.to_numeric(sub["audio_snr_db"], errors="coerce").to_numpy(dtype=float)
            snr_fin = snr[np.isfinite(snr)]
            med_snr = float(np.median(snr_fin)) if snr_fin.size > 0 else float(np.nan)
        else:
            med_snr = float(np.nan)

        if "timing_censored" in sub.columns:
            censored = _coerce_bool_series(sub["timing_censored"], default=False)
        else:
            censored = pd.Series(False, index=sub.index)
        n_censored = int(censored.sum())

        if "shot_pace_sec" in sub.columns:
            pace = pd.to_numeric(sub["shot_pace_sec"], errors="coerce")
        elif {"t_strike", "t_rest"}.issubset(sub.columns):
            pace = pd.to_numeric(sub["t_strike"], errors="coerce") - pd.to_numeric(
                sub["t_rest"], errors="coerce"
            )
        else:
            pace = pd.Series(np.nan, index=sub.index)
        pace_arr = pace.to_numpy(dtype=float)
        n_valid_pace = int(
            (np.isfinite(pace_arr) & (pace_arr > 0.0) & (~censored.to_numpy(dtype=bool))).sum()
        )

        row: dict[str, Any] = dict(key_map)
        row.update(
            {
                "n_shots": n_shots,
                "n_audio_snapped": n_audio_snapped,
                "audio_snap_rate": (n_audio_snapped / n_shots) if n_shots > 0 else float(np.nan),
                "n_visual_only": n_visual_only,
                "median_audio_snr_db": med_snr,
                "n_timing_censored": n_censored,
                "timing_censored_rate": (n_censored / n_shots) if n_shots > 0 else float(np.nan),
                "n_valid_pace": n_valid_pace,
            }
        )

        if has_pot_est:
            pot_vals = pd.to_numeric(sub["estimated_balls_potted"], errors="coerce").to_numpy(
                dtype=float
            )
            fin_pot = np.isfinite(pot_vals) & (pot_vals >= 0.0)
            row["n_est_non_pot"] = int((fin_pot & (pot_vals == 0.0)).sum())
            row["n_est_pot"] = int((fin_pot & (pot_vals >= 1.0)).sum())
            row["n_est_pot_uncertain"] = int((~fin_pot).sum())

        rows.append(row)

    return pd.DataFrame(rows, columns=out_cols)
