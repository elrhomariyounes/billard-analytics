"""Ultra-fast (< 2s total) local unit tests for Phase 2.0 calibration & Gate 2.0.

Strictly pure NumPy / Pandas / OpenCV-matrix tests on synthetic coordinates and
CSVs — zero video files, zero FFmpeg, zero GPU/ML packages.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

import billard_analytics
from billard_analytics import calibration, golden

REPO_ROOT = Path(__file__).resolve().parents[1]
MATCHES_YAML_PATH = REPO_ROOT / "config" / "matches.yaml"
GOLDEN_RACKS_TEMPLATE = REPO_ROOT / "data" / "golden" / "ten_rack_golden_truth.csv"
GOLDEN_SHOTS_TEMPLATE = REPO_ROOT / "data" / "golden" / "ten_rack_shots_truth.csv"


# ---------------------------------------------------------------------------
# Helpers: Exact synthetic 3D oblique pinhole camera generator
# ---------------------------------------------------------------------------


def _build_synthetic_oblique_camera(
    *,
    frame_size_px: tuple[int, int],
    focal_length_px: float,
    elevation_deg: float,
    cam_dist_mm: float = 3400.0,
    table_w_mm: float = 990.0,
    table_l_mm: float = 1980.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build an exact 3D pinhole camera looking down the table's long axis.

    World coordinate system (millimeters):
      - Cloth plane is Z = 0: TL=(0,0,0), TR=(W,0,0), BR=(W,L,0), BL=(0,L,0).
      - +X goes right along short rail (TL -> TR).
      - +Y goes toward the camera along left long rail (TL -> BL).
      - +Z points UP above the cloth (so 3D sphere centers sit at Z = +25.4 mm).

    Returns ``(K, R_cam, t_cam_mm, corners_px)`` where camera coordinates of a
    3D world point ``P = (X, Y, Z)`` are ``P_cam = R_cam @ P + t_cam_mm``.
    """
    fw, fh = float(frame_size_px[0]), float(frame_size_px[1])
    cx, cy = fw / 2.0, fh / 2.0
    K = np.array(
        [
            [focal_length_px, 0.0, cx],
            [0.0, focal_length_px, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    center = np.array([0.5 * table_w_mm, 0.5 * table_l_mm, 0.0], dtype=np.float64)
    elev_rad = math.radians(elevation_deg)
    # Camera sits behind the near rail (+Y beyond center) and elevated (+Z above cloth)
    cam_pos = np.array(
        [
            0.5 * table_w_mm,
            0.5 * table_l_mm + cam_dist_mm * math.cos(elev_rad),
            cam_dist_mm * math.sin(elev_rad),
        ],
        dtype=np.float64,
    )

    # Camera axes expressed in world coordinates:
    # z_c = forward optical axis (from camera toward table center)
    z_c = center - cam_pos
    z_c /= np.linalg.norm(z_c)
    # x_c = right (+X_world)
    x_c = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # y_c = down in image = z_c x x_c (since +x_c=right, +z_c=forward => z_c x x_c points DOWN)
    # Verify: z_c = (0, -cos, -sin), x_c = (1, 0, 0) => z_c x x_c = (0, -sin, +cos)? Wait:
    # (0, -cos, -sin) x (1, 0, 0) = (0, -sin, +cos) -> +Z is UP! So DOWN is x_c x z_c = (0, +sin, -cos)!
    y_c = np.cross(x_c, z_c)
    y_c /= np.linalg.norm(y_c)
    # Verify right-handed OpenCV camera frame (x_c, y_c, z_c):
    # (1,0,0) x (0, sin, -cos) = (0, cos, sin) = -z_c? Wait:
    # In our world frame (X=right, Y=toward-viewer, Z=up) which is left-handed if using standard cross,
    # we just directly project using dot products with world unit vectors x_c (right), y_c (down), z_c (forward):
    #   P_cam_x = dot(P - cam_pos, x_c)  (positive = right in image)
    #   P_cam_y = dot(P - cam_pos, y_c)  (positive = down in image, so higher Z => negative P_cam_y!)
    #   P_cam_z = dot(P - cam_pos, z_c)  (positive = in front of camera)
    # Check with P = center + (0, 0, +R): dot((0,0,R), y_c) = -R*cos(elev) < 0 => UP in image!
    # Check with P = BL (larger Y): dot((0, +dY, 0), y_c) = +dY*sin(elev) > 0 => DOWN in image!
    # Check with P = TR (larger X): dot((+dX, 0, 0), x_c) = +dX > 0 => RIGHT in image!
    R_cam = np.vstack([x_c, y_c, z_c])
    t_cam_mm = -(R_cam @ cam_pos)

    def _project_3d(pts_3d: np.ndarray) -> np.ndarray:
        p_cam = (R_cam @ pts_3d.T).T + t_cam_mm
        uvw = (K @ p_cam.T).T
        return uvw[:, :2] / uvw[:, 2:3]

    world_corners_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [table_w_mm, 0.0, 0.0],
            [table_w_mm, table_l_mm, 0.0],
            [0.0, table_l_mm, 0.0],
        ],
        dtype=np.float64,
    )
    corners_px = _project_3d(world_corners_3d)
    return K, R_cam, t_cam_mm, corners_px


def _project_world_3d(
    K: np.ndarray, R_cam: np.ndarray, t_cam_mm: np.ndarray, pts_3d: np.ndarray
) -> np.ndarray:
    p_cam = (R_cam @ pts_3d.T).T + t_cam_mm
    uvw = (K @ p_cam.T).T
    return uvw[:, :2] / uvw[:, 2:3]


# ---------------------------------------------------------------------------
# 1. Calibration 3D Pinhole Oblique Math Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "frame_size_px,focal_px,elev_deg",
    [
        ((1280, 720), 1450.0, 26.0),
        ((854, 480), 960.0, 28.5),
    ],
)
def test_pinhole_3d_parallax_recovery_and_top_cushion_crop(
    frame_size_px: tuple[int, int],
    focal_px: float,
    elev_deg: float,
) -> None:
    """Exact 3D pinhole oblique camera: H_{z=R} recovers metric (X, Y) < 0.5 px
    while naive H_{z=0} overflows y < 0 by > 10 px on top-cushion-frozen balls."""
    K_gt, R_gt, t_gt, corners_px = _build_synthetic_oblique_camera(
        frame_size_px=frame_size_px,
        focal_length_px=focal_px,
        elevation_deg=elev_deg,
    )

    calib = calibration.calibrate_table_geometry(corners_px, frame_size_px)
    assert calib.calibration_mode == "pinhole_3d"
    assert calib.focal_length_px is not None
    assert abs(calib.focal_length_px - focal_px) < 1.0
    assert abs(calib.elevation_deg - elev_deg) < 0.25
    assert abs(calib.mm_per_px_x - 3.09375) < 1e-9
    assert abs(calib.mm_per_px_y - 3.09375) < 1e-9

    # Test 3D sphere centers at Z = +25.4 mm across the whole table, including top-cushion-frozen balls
    R = calibration.BALL_RADIUS_MM
    test_balls_world = np.array(
        [
            [R, R, R],                  # top-left frozen ball
            [495.0, R, R],              # top-center frozen ball
            [990.0 - R, R, R],          # top-right frozen ball
            [250.0, 660.0, R],          # upper-mid ball
            [495.0, 990.0, R],          # center spot ball
            [740.0, 1450.0, R],         # lower-mid ball
            [495.0, 1980.0 - R, R],     # bottom-cushion frozen ball
        ],
        dtype=np.float64,
    )
    gt_metric = np.column_stack(
        [
            test_balls_world[:, 0] / calib.mm_per_px_x,
            test_balls_world[:, 1] / calib.mm_per_px_y,
        ]
    )
    ball_centers_img = _project_world_3d(K_gt, R_gt, t_gt, test_balls_world)

    # 1. H_{z=R} recovers exact metric cloth footpoints within < 0.5 px
    recovered_metric = calibration.image_ball_center_to_metric_px(calib, ball_centers_img)
    errs_px = np.linalg.norm(recovered_metric - gt_metric, axis=1)
    assert float(np.max(errs_px)) < 0.5

    # 2. Naive H_{z=0} overflows y < 0 by > 10 px on top-cushion-frozen balls (y_true ≈ +8.21 px)
    naive_metric = calibration.image_cloth_to_metric_px(calib, ball_centers_img)
    top_naive_y = naive_metric[:3, 1]
    assert np.all(top_naive_y < 0.0)
    # Overflow distance beyond true y (+8.21) is > 15 px, and even past y = 0 is > 10 px!
    assert float(np.mean(gt_metric[:3, 1] - top_naive_y)) > 15.0
    assert float(np.max(top_naive_y)) < -5.0
    # Specifically for 26 deg elevation, check naive overflow past y < 0 is > 10 px:
    if elev_deg <= 26.5:
        assert float(np.min(top_naive_y)) < -10.0

    # 3. Inverse helpers round-trip cleanly
    reproj_ball_img = calibration.metric_to_image_ball_center_px(calib, gt_metric)
    assert float(np.max(np.linalg.norm(reproj_ball_img - ball_centers_img, axis=1))) < 0.5

    gt_footpoints_img = _project_world_3d(
        K_gt,
        R_gt,
        t_gt,
        np.column_stack([test_balls_world[:, :2], np.zeros(len(test_balls_world))]),
    )
    pred_footpoints_img = calibration.image_ball_center_to_footpoint_px(calib, ball_centers_img)
    assert float(np.max(np.linalg.norm(pred_footpoints_img - gt_footpoints_img, axis=1))) < 0.5

    pred_cloth_img = calibration.metric_to_image_cloth_px(calib, gt_metric)
    assert float(np.max(np.linalg.norm(pred_cloth_img - gt_footpoints_img, axis=1))) < 0.5

    # 4. All 6 canonical pockets match ground-truth 3D pocket projections within < 0.5 px
    pockets_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [990.0, 0.0, 0.0],
            [0.0, 990.0, 0.0],
            [990.0, 990.0, 0.0],
            [0.0, 1980.0, 0.0],
            [990.0, 1980.0, 0.0],
        ],
        dtype=np.float64,
    )
    gt_pockets_img = _project_world_3d(K_gt, R_gt, t_gt, pockets_3d)
    pred_pockets_img = calib.pockets_image_px()
    assert float(np.max(np.linalg.norm(pred_pockets_img - gt_pockets_img, axis=1))) < 0.5

    # 5. Top-cushion 3D spheres stay strictly inside the +30 px padded native crop box
    for u, v in ball_centers_img[:3]:
        assert calib.crop_box.contains_point(float(u), float(v))

    crop_pts = calib.full_px_to_crop_px(ball_centers_img)
    crop_to_metric = calibration.crop_ball_center_to_metric(calib, crop_pts)
    assert float(np.max(np.linalg.norm(crop_to_metric - recovered_metric, axis=1))) < 1e-9


def test_non_perspective_fallbacks_and_diagnostic_renderer() -> None:
    """Verify orthographic fallback, foreshortening fallback, and diagnostic image output."""
    # Orthographic top-down rectangle (zero perspective foreshortening)
    ortho_corners = [[100.0, 40.0], [420.0, 40.0], [420.0, 680.0], [100.0, 680.0]]
    calib_ortho = calibration.calibrate_table_geometry(ortho_corners, (640, 720))
    assert calib_ortho.calibration_mode == "orthographic_fallback"
    assert abs(calib_ortho.elevation_deg - 90.0) < 1e-6
    assert np.allclose(calib_ortho.H_img_to_metric_zR, calib_ortho.H_img_to_metric_z0)

    # Render diagnostic overlay on a tiny synthetic blank frame (fast, < 20 ms)
    blank = np.full((360, 640, 3), 30, dtype=np.uint8)
    small_corners = [[200.0, 80.0], [440.0, 80.0], [500.0, 290.0], [140.0, 290.0]]
    calib_small = calibration.calibrate_table_geometry(small_corners, (640, 360))
    canvas = calibration.render_calibration_diagnostic(
        blank, calib_small, match_id="synthetic_check"
    )
    assert canvas.dtype == np.uint8
    assert canvas.ndim == 3 and canvas.shape[2] == 3
    assert canvas.shape[0] > 640
    assert canvas.shape[1] > 400


# ---------------------------------------------------------------------------
# 2. Real config/matches.yaml Matrix-Only Calibration & Phase 1 Compatibility
# ---------------------------------------------------------------------------


def test_all_four_matches_config_calibration_and_phase1_compat() -> None:
    """Matrix-only Gate 2.0 calibration check on all 4 config/matches.yaml matches."""
    assert hasattr(billard_analytics, "calibration")
    assert hasattr(billard_analytics, "golden")
    for p1_mod in ("ingest", "kinematics", "segmentation", "clips", "stats"):
        assert p1_mod in billard_analytics.__all__

    with MATCHES_YAML_PATH.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    assert "phase2_geometry_defaults" in cfg
    geom_defaults = cfg["phase2_geometry_defaults"]
    assert geom_defaults["metric_canonical_size"] == [320, 640]
    assert geom_defaults["physical_table_mm"] == [990.0, 1980.0]
    assert geom_defaults["ball_radius_mm"] == 25.4
    assert geom_defaults["native_crop_pad_px"] == 30

    matches = cfg["matches"]
    assert len(matches) == 4
    for mid, mcfg in matches.items():
        # Preserve Phase 1 MainCamGate canonical_size [640, 320]
        assert mcfg["roi"]["canonical_size"] == [640, 320]
        assert "frame_size_px" in mcfg and len(mcfg["frame_size_px"]) == 2
        assert mcfg["ball_set_palette"] == "red_yellow"

        # Phase 2 metric 320x640 + 3D parallax calibration passes
        calib = calibration.calibrate_from_match_config(mcfg, geom_defaults)
        res = calibration.verify_calibration_geometry(calib)
        assert res["passed"], f"{mid} failed calibration verification: {res['errors']}"
        assert res["calibration_mode"] == "pinhole_3d"
        assert res["max_pocket_roundtrip_err_px"] < 1e-4
        assert res["top_cushion_recovery_err_px"] < 1e-4
        assert res["parallax_shift_top_metric_px"] > 10.0


# ---------------------------------------------------------------------------
# 3. Golden Truth Validator & Gate 2.0 Unit Tests
# ---------------------------------------------------------------------------


def _build_synthetic_ten_rack_bench(
    matches_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a valid synthetic 10-rack (5 UK + 5 MA) fixture strictly for unit tests."""
    racks_rows: list[dict[str, Any]] = []
    shots_rows: list[dict[str, Any]] = []

    match_specs = [
        ("uk_up_masters_2026_final", 0.0, "uk_up_30s"),
        ("ma_weq3_final", 38993.0, "morocco_weq_45s"),
    ]

    for mid, offset_sec, clock_regime in match_specs:
        mcfg = matches_cfg["matches"][mid]
        cohort = mcfg["cohort"]
        p0, p1 = mcfg["players"]
        yt_id = mcfg["youtube_id"]

        for r_idx in range(1, 6):
            breaker = p0 if (r_idx % 2 == 1) else p1
            opp = p1 if breaker == p0 else p0
            base_t = 100.0 + (r_idx - 1) * 180.0

            # Vary rack archetypes across the 5 racks to exercise all International 8-Ball branches:
            # R1: Rack & Dish (1 visit, wet break, 8 shots)
            # R2: Reverse Dish with BIH after break scratch (2 visits, 9 shots)
            # R3: Multi-visit tactical rack with soft containing safety & 8-ball respot on break (4 visits, 14 shots)
            # R4: Foul on 8-ball frame loss (3 visits, 11 shots)
            # R5: Concession win after Visit 2 safety battle (3 visits, 11 shots)
            rack_shots: list[dict[str, Any]] = []

            def _add_shot(
                vnum: int,
                player: str,
                t_strike: float,
                *,
                is_break: bool = False,
                is_pot: bool = True,
                own_p: int = 1,
                opp_p: int = 0,
                blk_p: int = 0,
                scratch: bool = False,
                bih: bool = False,
                nwve: bool = False,
                cat: str = "",
                soft_safe: bool = False,
            ) -> None:
                sir = len(rack_shots) + 1
                siv = sum(1 for s in rack_shots if s["visit_number"] == vnum) + 1
                yt_t = round(offset_sec + t_strike, 3)
                rack_shots.append(
                    {
                        "shot_uid": f"{mid}_R{r_idx:02d}_S{sir:02d}",
                        "match_id": mid,
                        "cohort": cohort,
                        "rack_number": r_idx,
                        "visit_number": vnum,
                        "shot_in_rack": sir,
                        "shot_in_visit": siv,
                        "player": player,
                        "t_strike": round(t_strike, 3),
                        "is_break": is_break,
                        "is_pot": is_pot,
                        "own_balls_potted": own_p,
                        "opp_balls_potted": opp_p,
                        "black_potted": blk_p,
                        "cue_scratched": scratch,
                        "had_ball_in_hand": bih,
                        "is_non_winning_visit_end": nwve,
                        "tactical_category_truth": cat,
                        "is_soft_containing_safety": soft_safe,
                        "youtube_t_sec": yt_t,
                        "youtube_url": golden.build_youtube_timestamp_url(yt_id, yt_t),
                        "notes": "",
                    }
                )

            if r_idx == 1:
                # Rack & Dish: 1 ball on break + 6 own + 8-ball = 8 shots, 1 visit
                _add_shot(1, breaker, base_t, is_break=True, is_pot=True, own_p=1)
                for k in range(1, 7):
                    _add_shot(1, breaker, base_t + k * 8.0, is_pot=True, own_p=1)
                _add_shot(1, breaker, base_t + 56.0, is_pot=True, own_p=0, blk_p=1)
                rack_meta = dict(
                    winner=breaker,
                    break_outcome="wet_legal",
                    is_legal_break=True,
                    is_completed_frame=True,
                    eight_ball_on_break_respotted=False,
                    frame_end_type="legal_8ball",
                    rack_and_dish=True,
                    reverse_dish=False,
                    reverse_dish_player="",
                    balls_remaining_at_visit_start="",
                    had_ball_in_hand_on_reverse_dish="",
                )
            elif r_idx == 2:
                # Break scratch -> Reverse Dish with BIH (8 balls remaining)
                _add_shot(
                    1,
                    breaker,
                    base_t,
                    is_break=True,
                    is_pot=False,
                    own_p=0,
                    scratch=True,
                    nwve=True,
                    cat="forced_escape_unclassifiable",
                )
                for k in range(7):
                    _add_shot(
                        2,
                        opp,
                        base_t + 12.0 + k * 8.0,
                        is_pot=True,
                        own_p=1,
                        bih=(k == 0),
                    )
                _add_shot(2, opp, base_t + 72.0, is_pot=True, own_p=0, blk_p=1)
                rack_meta = dict(
                    winner=opp,
                    break_outcome="scratch_or_foul",
                    is_legal_break=True,
                    is_completed_frame=True,
                    eight_ball_on_break_respotted=False,
                    frame_end_type="legal_8ball",
                    rack_and_dish=False,
                    reverse_dish=True,
                    reverse_dish_player=opp,
                    balls_remaining_at_visit_start=8,
                    had_ball_in_hand_on_reverse_dish=True,
                )
            elif r_idx == 3:
                # Wet break with respotted 8-ball + soft containing safety + 4 visits
                _add_shot(1, breaker, base_t, is_break=True, is_pot=True, own_p=1, blk_p=1)
                _add_shot(1, breaker, base_t + 10.0, is_pot=True, own_p=1)
                _add_shot(
                    1,
                    breaker,
                    base_t + 20.0,
                    is_pot=False,
                    own_p=0,
                    nwve=True,
                    cat="intentional_safety",
                    soft_safe=True,
                )
                _add_shot(
                    2,
                    opp,
                    base_t + 34.0,
                    is_pot=False,
                    own_p=0,
                    nwve=True,
                    cat="forced_escape_unclassifiable",
                )
                _add_shot(
                    3,
                    breaker,
                    base_t + 46.0,
                    is_pot=False,
                    own_p=0,
                    nwve=True,
                    cat="unforced_pot_miss",
                )
                for k in range(7):
                    _add_shot(4, opp, base_t + 58.0 + k * 7.0, is_pot=True, own_p=1)
                _add_shot(4, opp, base_t + 112.0, is_pot=True, own_p=0, blk_p=1)
                rack_meta = dict(
                    winner=opp,
                    break_outcome="wet_legal",
                    is_legal_break=True,
                    is_completed_frame=True,
                    eight_ball_on_break_respotted=True,
                    frame_end_type="legal_8ball",
                    rack_and_dish=False,
                    reverse_dish=False,
                    reverse_dish_player="",
                    balls_remaining_at_visit_start="",
                    had_ball_in_hand_on_reverse_dish="",
                )
            elif r_idx == 4:
                # Dry break -> Visit 2 miss -> Visit 3 fouls on 8-ball (opponent wins!)
                _add_shot(
                    1,
                    breaker,
                    base_t,
                    is_break=True,
                    is_pot=False,
                    own_p=0,
                    nwve=True,
                    cat="forced_escape_unclassifiable",
                )
                _add_shot(2, opp, base_t + 12.0, is_pot=True, own_p=1)
                _add_shot(
                    2,
                    opp,
                    base_t + 22.0,
                    is_pot=False,
                    own_p=0,
                    nwve=True,
                    cat="two_way_shot",
                )
                for k in range(7):
                    _add_shot(3, breaker, base_t + 32.0 + k * 7.0, is_pot=True, own_p=1)
                _add_shot(
                    3,
                    breaker,
                    base_t + 88.0,
                    is_pot=False,
                    own_p=0,
                    blk_p=1,
                    scratch=True,
                    nwve=False,
                )
                rack_meta = dict(
                    winner=opp,
                    break_outcome="dry_legal",
                    is_legal_break=True,
                    is_completed_frame=True,
                    eight_ball_on_break_respotted=False,
                    frame_end_type="foul_8ball",
                    rack_and_dish=False,
                    reverse_dish=False,
                    reverse_dish_player="",
                    balls_remaining_at_visit_start="",
                    had_ball_in_hand_on_reverse_dish="",
                )
            else:
                # R5: Concession frame after snooker + runout
                _add_shot(1, breaker, base_t, is_break=True, is_pot=True, own_p=1)
                _add_shot(
                    1,
                    breaker,
                    base_t + 12.0,
                    is_pot=False,
                    own_p=0,
                    nwve=True,
                    cat="intentional_snooker",
                )
                _add_shot(
                    2,
                    opp,
                    base_t + 26.0,
                    is_pot=False,
                    own_p=0,
                    scratch=True,
                    nwve=True,
                    cat="forced_escape_unclassifiable",
                )
                for k in range(6):
                    _add_shot(
                        3,
                        breaker,
                        base_t + 38.0 + k * 7.0,
                        is_pot=True,
                        own_p=1,
                        bih=(k == 0),
                    )
                rack_meta = dict(
                    winner=breaker,
                    break_outcome="wet_legal",
                    is_legal_break=True,
                    is_completed_frame=True,
                    eight_ball_on_break_respotted=False,
                    frame_end_type="concession",
                    rack_and_dish=False,
                    reverse_dish=False,
                    reverse_dish_player="",
                    balls_remaining_at_visit_start="",
                    had_ball_in_hand_on_reverse_dish="",
                )

            end_t = rack_shots[-1]["t_strike"] + 2.0
            n_visits = len({s["visit_number"] for s in rack_shots})
            yt_break = round(offset_sec + base_t, 3)

            racks_rows.append(
                {
                    "match_id": mid,
                    "cohort": cohort,
                    "rack_number": r_idx,
                    "slice_start_offset_sec": offset_sec,
                    "break_t_sec": round(base_t, 3),
                    "end_t_sec": round(end_t, 3),
                    "breaker": breaker,
                    **rack_meta,
                    "total_shots": len(rack_shots),
                    "total_visits": n_visits,
                    "shot_clock_regime": clock_regime,
                    "break_format_observed": "alternating",
                    "youtube_t_sec": yt_break,
                    "youtube_url": golden.build_youtube_timestamp_url(yt_id, yt_break),
                    "notes": "synthetic test fixture",
                }
            )
            shots_rows.extend(rack_shots)

    return (
        pd.DataFrame(racks_rows, columns=golden.GOLDEN_RACK_COLUMNS),
        pd.DataFrame(shots_rows, columns=golden.GOLDEN_SHOT_COLUMNS),
    )


def test_committed_golden_templates_are_empty_and_honestly_fail_gate() -> None:
    """Header-only templates in data/golden/ must never contain fabricated rows."""
    racks_df = golden.load_golden_racks(GOLDEN_RACKS_TEMPLATE)
    shots_df = golden.load_golden_shots(GOLDEN_SHOTS_TEMPLATE)
    assert list(racks_df.columns) == golden.GOLDEN_RACK_COLUMNS
    assert list(shots_df.columns) == golden.GOLDEN_SHOT_COLUMNS
    assert len(racks_df) == 0
    assert len(shots_df) == 0

    res = golden.evaluate_gate_2_0(
        racks_path=GOLDEN_RACKS_TEMPLATE,
        shots_path=GOLDEN_SHOTS_TEMPLATE,
        matches_config_path=MATCHES_YAML_PATH,
    )
    assert res["gate_passed"] is False
    assert res["status"] == "FAIL"
    assert res["calibration"]["passed"] is True
    assert res["config_rules"]["passed"] is False
    assert res["golden_bench"]["passed"] is False
    assert res["golden_bench"]["summary"]["logged_racks_total"] == 0
    assert res["golden_bench"]["summary"]["required_racks_total"] == 10
    report = golden.format_gate_2_0_report(res)
    assert "0/10" in report


def test_valid_synthetic_ten_rack_bench_passes_gate_2_0() -> None:
    """Valid 10-rack synthetic bench + verified rules passes Gate 2.0 cleanly."""
    with MATCHES_YAML_PATH.open("r", encoding="utf-8") as fh:
        verified_cfg = copy.deepcopy(yaml.safe_load(fh))

    # Simulate Notebook 05 confirming UK clock regime & Moroccan break format
    for mid, mcfg in verified_cfg["matches"].items():
        if mcfg["cohort"] == "europe_uk":
            mcfg["shot_clock_status"] = "verified_30s"
            mcfg["shot_clock_regime"] = "uk_up_30s"
        else:
            mcfg["break_format"] = "alternating"

    racks_df, shots_df = _build_synthetic_ten_rack_bench(verified_cfg)
    assert len(racks_df) == 10
    assert len(shots_df) >= 100

    res = golden.evaluate_gate_2_0(
        racks_df=racks_df,
        shots_df=shots_df,
        matches_cfg=verified_cfg,
    )
    assert res["gate_passed"] is True, f"Unexpected Gate 2.0 failure: {res['pending_actions']}"
    assert res["status"] == "PASS"
    assert res["golden_bench"]["summary"]["soft_safeties_count"] == 2


def test_golden_validator_catches_rule_and_parity_violations() -> None:
    """Adversarial mutations must fail with exact diagnostic error messages."""
    with MATCHES_YAML_PATH.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    base_racks, base_shots = _build_synthetic_ten_rack_bench(cfg)

    # 1. Visit-Parity violation: assign Visit 2 in R2 to same player as Visit 1
    s_parity = base_shots.copy()
    mask_v2 = (s_parity["match_id"] == "uk_up_masters_2026_final") & (
        s_parity["rack_number"] == 2
    ) & (s_parity["visit_number"] == 2)
    r2_breaker = base_racks.loc[
        (base_racks["match_id"] == "uk_up_masters_2026_final") & (base_racks["rack_number"] == 2),
        "breaker",
    ].iloc[0]
    s_parity.loc[mask_v2, "player"] = r2_breaker
    res_parity = golden.validate_golden_bench(base_racks, s_parity, matches_cfg=cfg)
    assert not res_parity["passed"]
    assert any("Visit-Parity" in e for e in res_parity["errors"])

    # 2. Monotonic ball count overflow (> 7 own balls potted in one rack)
    s_balls = base_shots.copy()
    idx_first = s_balls.index[
        (s_balls["match_id"] == "uk_up_masters_2026_final") & (s_balls["rack_number"] == 1)
    ][0]
    s_balls.loc[idx_first, "own_balls_potted"] = 5
    res_balls = golden.validate_golden_bench(base_racks, s_balls, matches_cfg=cfg)
    assert not res_balls["passed"]
    assert any("exceeds 7 balls" in e for e in res_balls["errors"])

    # 3. Non-consecutive rack numbers (1, 2, 3, 4, 6)
    r_nonconsec = base_racks.copy()
    s_nonconsec = base_shots.copy()
    r_nonconsec.loc[
        (r_nonconsec["match_id"] == "ma_weq3_final") & (r_nonconsec["rack_number"] == 5),
        "rack_number",
    ] = 6
    s_nonconsec.loc[
        (s_nonconsec["match_id"] == "ma_weq3_final") & (s_nonconsec["rack_number"] == 5),
        "rack_number",
    ] = 6
    res_nc = golden.validate_golden_bench(r_nonconsec, s_nonconsec, matches_cfg=cfg)
    assert not res_nc["passed"]
    assert any("not consecutive" in e for e in res_nc["errors"])

    # 4. YouTube ?t= back-mapping offset mismatch
    s_yt = base_shots.copy()
    s_yt.loc[0, "youtube_t_sec"] = float(s_yt.loc[0, "youtube_t_sec"]) + 25.0
    res_yt = golden.validate_golden_bench(base_racks, s_yt, matches_cfg=cfg)
    assert not res_yt["passed"]
    assert any("youtube_t_sec" in e for e in res_yt["errors"])

    # 5. Soft containing safety tagged with non-safety category
    s_soft = base_shots.copy()
    mask_miss = s_soft["tactical_category_truth"] == "unforced_pot_miss"
    s_soft.loc[mask_miss, "is_soft_containing_safety"] = True
    res_soft = golden.validate_golden_bench(base_racks, s_soft, matches_cfg=cfg)
    assert not res_soft["passed"]
    assert any("is_soft_containing_safety" in e for e in res_soft["errors"])
