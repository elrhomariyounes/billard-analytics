"""Phase 2 metric-true 320x640 (1:2) table calibration and 3D sphere parallax correction.

Preserves Phase 1's ``640x320`` ``MainCamGate`` homography untouched in
``kinematics.py`` while providing Phase 2's geometry-accurate coordinate system:

- Isotropic ``1:2`` metric playing surface: ``320x640 px`` representing the
  ``990.0 mm x 1980.0 mm`` International 7ft inner-cushion rectangle
  (``3.09375 mm/px`` in both X and Y; pool ball radius ``R = 25.4 mm ≈ 8.21 px``).
- Exact 6 canonical pocket mouth coordinates:
  ``((0, 0), (320, 0), (0, 320), (320, 320), (0, 640), (320, 640))``.
- Single-rectangle 3D pinhole decomposition ``H = lambda * K [r1 r2 t]`` from
  ``table_corners_px`` and ``frame_size_px`` to construct the elevated
  ball-center plane homography ``H_{z=R}`` mapping 2D detected ball centers in
  native image pixels directly to true cloth contact footpoints ``(X, Y)``.
- Padded native table crop box (default ``+30 px``) so balls frozen to the far
  top cushion are never clipped prior to Colab YOLO detection.
- Side-by-side diagnostic overlay renderer for Gate 2.0 visual verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure-matrix math works without cv2
    cv2 = None  # type: ignore[assignment]


METRIC_CANONICAL_WIDTH: int = 320
METRIC_CANONICAL_HEIGHT: int = 640
METRIC_CANONICAL_SIZE: tuple[int, int] = (
    METRIC_CANONICAL_WIDTH,
    METRIC_CANONICAL_HEIGHT,
)

PHYSICAL_TABLE_WIDTH_MM: float = 990.0
PHYSICAL_TABLE_LENGTH_MM: float = 1980.0
PHYSICAL_TABLE_MM: tuple[float, float] = (
    PHYSICAL_TABLE_WIDTH_MM,
    PHYSICAL_TABLE_LENGTH_MM,
)
BALL_RADIUS_MM: float = 25.4
DEFAULT_NATIVE_CROP_PAD_PX: int = 30
GATE_2_0_POCKET_TOL_PX: float = 6.0

CANONICAL_POCKET_NAMES: tuple[str, ...] = ("TL", "TR", "ML", "MR", "BL", "BR")
CANONICAL_POCKETS_PX: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (320.0, 0.0),
    (0.0, 320.0),
    (320.0, 320.0),
    (0.0, 640.0),
    (320.0, 640.0),
)

__all__ = [
    "METRIC_CANONICAL_WIDTH",
    "METRIC_CANONICAL_HEIGHT",
    "METRIC_CANONICAL_SIZE",
    "PHYSICAL_TABLE_WIDTH_MM",
    "PHYSICAL_TABLE_LENGTH_MM",
    "PHYSICAL_TABLE_MM",
    "BALL_RADIUS_MM",
    "DEFAULT_NATIVE_CROP_PAD_PX",
    "GATE_2_0_POCKET_TOL_PX",
    "CANONICAL_POCKET_NAMES",
    "CANONICAL_POCKETS_PX",
    "PaddedCropBox",
    "TableCalibration",
    "apply_homography",
    "compute_metric_cloth_homography",
    "compute_padded_table_crop",
    "crop_px_to_full_px",
    "full_px_to_crop_px",
    "calibrate_table_geometry",
    "calibrate_from_match_config",
    "metric_to_image_cloth_px",
    "metric_to_image_ball_center_px",
    "image_cloth_to_metric_px",
    "image_ball_center_to_metric_px",
    "image_ball_center_to_footpoint_px",
    "crop_ball_center_to_metric",
    "verify_calibration_geometry",
    "render_calibration_diagnostic",
    "save_calibration_diagnostic",
]


def _require_cv2() -> Any:
    if cv2 is None:
        raise ImportError(
            "opencv-python-headless (cv2) is required for image warping and diagnostic rendering."
        )
    return cv2


def _validate_corners_px(corners_px: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    pts = np.asarray(corners_px, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(
            f"corners_px must have shape (4, 2) ordered [TL, TR, BR, BL], got {pts.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError("corners_px must contain only finite numeric coordinates.")

    for i in range(4):
        for j in range(i + 1, 4):
            if float(np.linalg.norm(pts[i] - pts[j])) < 1.0:
                raise ValueError(
                    f"corners_px contains duplicate or near-coincident points at indices {i} and {j}."
                )

    x = pts[:, 0]
    y = pts[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if abs(signed_area) < 100.0:
        raise ValueError(
            f"corners_px polygon area is too small/degenerate ({abs(signed_area):.2f} px^2)."
        )

    cross_signs: list[float] = []
    for i in range(4):
        e1 = pts[(i + 1) % 4] - pts[i]
        e2 = pts[(i + 2) % 4] - pts[(i + 1) % 4]
        cross_signs.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
    if not (all(c > 0.0 for c in cross_signs) or all(c < 0.0 for c in cross_signs)):
        raise ValueError(
            "corners_px must form a strictly convex quadrilateral ordered [TL, TR, BR, BL]."
        )
    return pts


def _solve_homography_4pt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Solve exact 4-point planar homography in float64 via direct linear transform."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("4-point homography requires (4, 2) source and destination arrays.")

    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        x, y = src[i, 0], src[i, 1]
        u, v = dst[i, 0], dst[i, 1]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b[2 * i] = u
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b[2 * i + 1] = v

    try:
        h = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Homography linear system is singular.") from exc

    H = np.array(
        [
            [h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], 1.0],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-14:
        raise ValueError("Computed homography matrix is singular or non-finite.")
    return H


def apply_homography(
    H: np.ndarray,
    points: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Apply a 3x3 homography to a single ``(2,)`` point or ``(N, 2)`` array."""
    H_mat = np.asarray(H, dtype=np.float64)
    if H_mat.shape != (3, 3):
        raise ValueError(f"H must have shape (3, 3), got {H_mat.shape}")

    arr = np.asarray(points, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        if arr.shape != (2,):
            raise ValueError(f"Single point must have shape (2,), got {arr.shape}")
        pts = arr.reshape(1, 2)
    elif arr.ndim == 2 and arr.shape[1] == 2:
        pts = arr
    else:
        raise ValueError(f"points must have shape (2,) or (N, 2), got {arr.shape}")

    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.hstack([pts, ones]) @ H_mat.T
    w = hom[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("Homography projection encountered a point at infinity (w ≈ 0).")
    out = hom[:, :2] / w
    return out[0] if single else out


def compute_metric_cloth_homography(
    corners_px: Sequence[Sequence[float]] | np.ndarray,
    metric_size: tuple[int, int] = METRIC_CANONICAL_SIZE,
) -> np.ndarray:
    """Compute metric cloth homography ``H_{z=0}`` mapping ``[TL, TR, BR, BL]``
    to ``(0, 0), (W, 0), (W, H), (0, H)`` (default ``320x640``)."""
    pts = _validate_corners_px(corners_px)
    w, h = int(metric_size[0]), int(metric_size[1])
    if w < 32 or h < 32:
        raise ValueError(f"metric_size dimensions must be >= 32, got {(w, h)}")
    dst = np.array(
        [
            [0.0, 0.0],
            [float(w), 0.0],
            [float(w), float(h)],
            [0.0, float(h)],
        ],
        dtype=np.float64,
    )
    return _solve_homography_4pt(pts, dst)


@dataclass(frozen=True)
class PaddedCropBox:
    """Clamped native-frame bounding box around ``table_corners_px`` with safety margin."""

    x: int
    y: int
    w: int
    h: int
    frame_w: int
    frame_h: int
    pad_px: int = DEFAULT_NATIVE_CROP_PAD_PX

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    def as_dict(self) -> dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "frame_w": self.frame_w,
            "frame_h": self.frame_h,
            "pad_px": self.pad_px,
        }

    def contains_point(self, u: float, v: float) -> bool:
        return (self.x <= float(u) <= self.x2) and (self.y <= float(v) <= self.y2)

    def slice_frame(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y : self.y2, self.x : self.x2]


def compute_padded_table_crop(
    frame_size_px: tuple[int, int],
    corners_px: Sequence[Sequence[float]] | np.ndarray,
    pad_px: int = DEFAULT_NATIVE_CROP_PAD_PX,
) -> PaddedCropBox:
    """Return a clamped ``(x, y, w, h)`` padded bounding box around ``corners_px``.

    The default ``pad_px = 30`` ensures 3D balls frozen to the far top cushion
    (extending above ``TL -> TR`` in oblique views) are never clipped before
    Colab YOLO inference.
    """
    frame_w, frame_h = int(frame_size_px[0]), int(frame_size_px[1])
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError(f"frame_size_px must be positive, got {(frame_w, frame_h)}")
    if int(pad_px) < 0:
        raise ValueError(f"pad_px must be >= 0, got {pad_px}")

    pts = _validate_corners_px(corners_px)
    pad = int(pad_px)
    x0 = max(0, int(math.floor(float(np.min(pts[:, 0])))) - pad)
    y0 = max(0, int(math.floor(float(np.min(pts[:, 1])))) - pad)
    x1 = min(frame_w, int(math.ceil(float(np.max(pts[:, 0])))) + pad)
    y1 = min(frame_h, int(math.ceil(float(np.max(pts[:, 1])))) + pad)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"table_corners_px falls outside frame_size_px={(frame_w, frame_h)}"
        )
    return PaddedCropBox(
        x=x0,
        y=y0,
        w=x1 - x0,
        h=y1 - y0,
        frame_w=frame_w,
        frame_h=frame_h,
        pad_px=pad,
    )


def crop_px_to_full_px(
    points_crop_px: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    crop_box: PaddedCropBox | tuple[int, int, int, int],
) -> np.ndarray:
    """Convert native-crop pixel coordinates ``(u_crop, v_crop)`` to full-frame pixels."""
    ox, oy = (
        (float(crop_box.x), float(crop_box.y))
        if isinstance(crop_box, PaddedCropBox)
        else (float(crop_box[0]), float(crop_box[1]))
    )
    arr = np.asarray(points_crop_px, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (2,):
            raise ValueError(f"Expected shape (2,), got {arr.shape}")
        return np.array([arr[0] + ox, arr[1] + oy], dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 2:
        if arr.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        return arr + np.array([[ox, oy]], dtype=np.float64)
    raise ValueError(f"Expected shape (2,) or (N, 2), got {arr.shape}")


def full_px_to_crop_px(
    points_full_px: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    crop_box: PaddedCropBox | tuple[int, int, int, int],
) -> np.ndarray:
    """Convert full-frame pixel coordinates ``(u, v)`` to native-crop pixel coordinates."""
    ox, oy = (
        (float(crop_box.x), float(crop_box.y))
        if isinstance(crop_box, PaddedCropBox)
        else (float(crop_box[0]), float(crop_box[1]))
    )
    arr = np.asarray(points_full_px, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (2,):
            raise ValueError(f"Expected shape (2,), got {arr.shape}")
        return np.array([arr[0] - ox, arr[1] - oy], dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 2:
        if arr.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        return arr - np.array([[ox, oy]], dtype=np.float64)
    raise ValueError(f"Expected shape (2,) or (N, 2), got {arr.shape}")


@dataclass(frozen=True)
class TableCalibration:
    """Complete Phase 2 metric 320x640 calibration and 3D sphere-parallax model."""

    corners_px: np.ndarray
    frame_size_px: tuple[int, int]
    metric_size: tuple[int, int]
    physical_table_mm: tuple[float, float]
    ball_radius_mm: float
    native_crop_pad_px: int
    mm_per_px_x: float
    mm_per_px_y: float
    ball_radius_px: float
    H_img_to_metric_z0: np.ndarray
    H_metric_to_img_z0: np.ndarray
    H_img_to_metric_zR: np.ndarray
    H_metric_to_img_zR: np.ndarray
    H_img_ball_center_to_footpoint: np.ndarray
    K: np.ndarray | None
    R_cam: np.ndarray | None
    t_cam_mm: np.ndarray | None
    up_normal_cam: np.ndarray | None
    focal_length_px: float | None
    camera_height_mm: float | None
    elevation_deg: float
    calibration_mode: str
    crop_box: PaddedCropBox

    def canonical_pockets_metric_px(self) -> np.ndarray:
        """Return the 6 canonical pocket coordinates ``(6, 2)`` in metric pixels."""
        w, h = float(self.metric_size[0]), float(self.metric_size[1])
        return np.array(
            [
                [0.0, 0.0],
                [w, 0.0],
                [0.0, 0.5 * h],
                [w, 0.5 * h],
                [0.0, h],
                [w, h],
            ],
            dtype=np.float64,
        )

    def pockets_image_px(self) -> np.ndarray:
        """Return back-projected 6 pocket mouth coordinates ``(6, 2)`` in native image px."""
        return apply_homography(self.H_metric_to_img_z0, self.canonical_pockets_metric_px())

    def image_cloth_to_metric_px(
        self, points_img: Sequence[float] | Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Map cloth-plane (``z = 0``) image points to metric ``320x640`` coordinates."""
        return apply_homography(self.H_img_to_metric_z0, points_img)

    def image_ball_center_to_metric_px(
        self, points_img: Sequence[float] | Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Map 2D detected ball centers (``z = R``) in image px to true metric footpoints."""
        return apply_homography(self.H_img_to_metric_zR, points_img)

    def metric_to_image_cloth_px(
        self, points_metric: Sequence[float] | Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Map metric cloth footpoints ``(X, Y)`` to native image cloth pixels (``z = 0``)."""
        return apply_homography(self.H_metric_to_img_z0, points_metric)

    def metric_to_image_ball_center_px(
        self, points_metric: Sequence[float] | Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Map metric cloth footpoints ``(X, Y)`` to native image 3D ball centers (``z = R``)."""
        return apply_homography(self.H_metric_to_img_zR, points_metric)

    def image_ball_center_to_footpoint_px(
        self, points_img: Sequence[float] | Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Shift native image 2D ball centers (``z = R``) to native image cloth footpoints (``z = 0``)."""
        return apply_homography(self.H_img_ball_center_to_footpoint, points_img)

    def crop_px_to_full_px(
        self, points_crop: Sequence[float] | Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        return crop_px_to_full_px(points_crop, self.crop_box)

    def full_px_to_crop_px(
        self, points_full: Sequence[float] | Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        return full_px_to_crop_px(points_full, self.crop_box)

    def crop_ball_center_to_metric(
        self, points_crop: Sequence[float] | Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Convert padded-crop ball centers directly to parallax-corrected metric ``320x640``."""
        full_pts = self.crop_px_to_full_px(points_crop)
        return self.image_ball_center_to_metric_px(full_pts)

    def warp_metric_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Warp a native BGR frame into the metric-true ``320x640`` (1:2) cloth view."""
        cv = _require_cv2()
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim not in (2, 3):
            raise ValueError("frame_bgr must be a non-empty 2D or 3D image array.")
        w, h = self.metric_size
        return cv.warpPerspective(
            frame_bgr,
            self.H_img_to_metric_z0,
            (w, h),
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "calibration_mode": self.calibration_mode,
            "frame_size_px": list(self.frame_size_px),
            "metric_size": list(self.metric_size),
            "physical_table_mm": list(self.physical_table_mm),
            "ball_radius_mm": self.ball_radius_mm,
            "mm_per_px_x": round(self.mm_per_px_x, 5),
            "mm_per_px_y": round(self.mm_per_px_y, 5),
            "ball_radius_px": round(self.ball_radius_px, 4),
            "focal_length_px": (
                round(self.focal_length_px, 2) if self.focal_length_px is not None else None
            ),
            "camera_height_mm": (
                round(self.camera_height_mm, 1) if self.camera_height_mm is not None else None
            ),
            "elevation_deg": round(self.elevation_deg, 2),
            "crop_box": self.crop_box.as_dict(),
        }


def _decompose_pinhole_rectangle(
    H_world_to_img: np.ndarray,
    frame_size_px: tuple[int, int],
    physical_table_mm: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float] | None:
    """Recover square-pixel pinhole ``K``, orthonormal ``R_cam``, ``t_cam_mm``,
    and upward cloth normal ``up_normal_cam`` from a single physical rectangle.

    Returns ``(K, R_cam, t_cam_mm, up_normal_cam, scale_lambda, f_px, h_cam_mm, elev_deg)``
    or ``None`` if the quad is non-perspective / degenerate for pinhole recovery.
    """
    frame_w, frame_h = float(frame_size_px[0]), float(frame_size_px[1])
    table_w_mm, table_l_mm = float(physical_table_mm[0]), float(physical_table_mm[1])
    cx, cy = frame_w / 2.0, frame_h / 2.0

    Tc = np.array(
        [
            [1.0, 0.0, -cx],
            [0.0, 1.0, -cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    Ht = Tc @ H_world_to_img
    h11, h21, h31 = float(Ht[0, 0]), float(Ht[1, 0]), float(Ht[2, 0])
    h12, h22, h32 = float(Ht[0, 1]), float(Ht[1, 1]), float(Ht[2, 1])

    # Orthonormality constraints on K^{-1} h1 and K^{-1} h2 in u = 1 / f^2:
    # (1) orthogonality: c1 * u + d1 = 0
    # (2) equal norm:    c2 * u + d2 = 0
    c1 = h11 * h12 + h21 * h22
    d1 = h31 * h32
    c2 = (h11 * h11 + h21 * h21) - (h12 * h12 + h22 * h22)
    d2 = (h31 * h31) - (h32 * h32)

    denom = c1 * c1 + c2 * c2
    if denom < 1e-18:
        return None
    u = -(c1 * d1 + c2 * d2) / denom
    if not math.isfinite(u) or u <= 0.0:
        return None

    f_px = 1.0 / math.sqrt(u)
    max_dim = max(frame_w, frame_h)
    if not (0.25 * max_dim <= f_px <= 20.0 * max_dim):
        return None

    K = np.array(
        [
            [f_px, 0.0, cx],
            [0.0, f_px, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    K_inv = np.array(
        [
            [1.0 / f_px, 0.0, -cx / f_px],
            [0.0, 1.0 / f_px, -cy / f_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    M = K_inv @ H_world_to_img
    # Ensure the table center lies strictly in front of the camera (z_c > 0).
    p_center_raw = 0.5 * table_w_mm * M[:, 0] + 0.5 * table_l_mm * M[:, 1] + M[:, 2]
    sign = -1.0 if p_center_raw[2] < 0.0 else 1.0
    M = sign * M

    n1 = float(np.linalg.norm(M[:, 0]))
    n2 = float(np.linalg.norm(M[:, 1]))
    if n1 < 1e-12 or n2 < 1e-12:
        return None
    lam = 0.5 * (n1 + n2)

    r1_hat = M[:, 0] / lam
    r2_hat = M[:, 1] / lam
    t_cam_mm = M[:, 2] / lam
    r3_hat = np.cross(r1_hat, r2_hat)

    # Closest proper orthonormal rotation matrix via SVD.
    U, _, Vt = np.linalg.svd(np.column_stack([r1_hat, r2_hat, r3_hat]))
    det_sign = 1.0 if float(np.linalg.det(U @ Vt)) >= 0.0 else -1.0
    R_cam = U @ np.diag([1.0, 1.0, det_sign]) @ Vt

    # Pick cloth normal pointing UP toward the camera side of the plane so
    # camera height above cloth h_cam = -dot(n_up, t_cam) > 0.
    r3 = R_cam[:, 2]
    if -float(np.dot(r3, t_cam_mm)) >= 0.0:
        up_normal_cam = r3.copy()
    else:
        up_normal_cam = -r3.copy()

    h_cam_mm = -float(np.dot(up_normal_cam, t_cam_mm))
    p_center_cam = (
        0.5 * table_w_mm * R_cam[:, 0]
        + 0.5 * table_l_mm * R_cam[:, 1]
        + t_cam_mm
    )
    center_dist = float(np.linalg.norm(p_center_cam))
    if center_dist < 1e-6 or h_cam_mm <= 0.0:
        return None

    sin_elev = float(np.clip(h_cam_mm / center_dist, 0.0, 1.0))
    elev_deg = math.degrees(math.asin(sin_elev))
    # signed scale maps signed H_world_to_img = sign * H_world_to_img_orig
    signed_lambda = sign * lam
    return (K, R_cam, t_cam_mm, up_normal_cam, signed_lambda, f_px, h_cam_mm, elev_deg)


def calibrate_table_geometry(
    corners_px: Sequence[Sequence[float]] | np.ndarray,
    frame_size_px: tuple[int, int],
    *,
    metric_size: tuple[int, int] = METRIC_CANONICAL_SIZE,
    physical_table_mm: tuple[float, float] = PHYSICAL_TABLE_MM,
    ball_radius_mm: float = BALL_RADIUS_MM,
    native_crop_pad_px: int = DEFAULT_NATIVE_CROP_PAD_PX,
) -> TableCalibration:
    """Build complete metric ``320x640`` cloth homography, 3D sphere-parallax
    homography ``H_{z=R}``, and padded native table crop box.

    Parameters
    ----------
    corners_px:
        4 inner cushion corners ordered ``[TL, TR, BR, BL]`` in native pixels.
    frame_size_px:
        Source video resolution ``(width, height)`` in pixels.
    metric_size:
        Canonical metric output ``(width, height)``, default ``(320, 640)``.
    physical_table_mm:
        Physical inner-cushion dimensions ``(short_rail_mm, long_rail_mm)``,
        default ``(990.0, 1980.0)``.
    ball_radius_mm:
        Pool ball radius in mm, default ``25.4``.
    native_crop_pad_px:
        Pixel safety margin around ``corners_px`` for YOLO cropping, default ``30``.
    """
    pts = _validate_corners_px(corners_px)
    frame_w, frame_h = int(frame_size_px[0]), int(frame_size_px[1])
    metric_w, metric_h = int(metric_size[0]), int(metric_size[1])
    table_w_mm, table_l_mm = float(physical_table_mm[0]), float(physical_table_mm[1])
    r_mm = float(ball_radius_mm)

    if table_w_mm <= 0.0 or table_l_mm <= 0.0:
        raise ValueError(f"physical_table_mm must be positive, got {physical_table_mm}")
    if r_mm < 0.0:
        raise ValueError(f"ball_radius_mm must be >= 0, got {ball_radius_mm}")

    mm_per_px_x = table_w_mm / float(metric_w)
    mm_per_px_y = table_l_mm / float(metric_h)
    ball_radius_px = r_mm / (0.5 * (mm_per_px_x + mm_per_px_y))

    H_img_to_metric_z0 = compute_metric_cloth_homography(pts, (metric_w, metric_h))
    H_metric_to_img_z0 = np.linalg.inv(H_img_to_metric_z0)
    H_metric_to_img_z0 /= H_metric_to_img_z0[2, 2]

    # Scale matrix mapping metric px (X_px, Y_px) -> world mm (X_mm, Y_mm)
    S_metric_to_world = np.diag([mm_per_px_x, mm_per_px_y, 1.0])
    S_world_to_metric = np.diag([1.0 / mm_per_px_x, 1.0 / mm_per_px_y, 1.0])

    world_corners = np.array(
        [
            [0.0, 0.0],
            [table_w_mm, 0.0],
            [table_w_mm, table_l_mm],
            [0.0, table_l_mm],
        ],
        dtype=np.float64,
    )
    H_world_to_img_z0 = _solve_homography_4pt(world_corners, pts)
    crop_box = compute_padded_table_crop((frame_w, frame_h), pts, pad_px=native_crop_pad_px)

    decomp = _decompose_pinhole_rectangle(
        H_world_to_img_z0, (frame_w, frame_h), (table_w_mm, table_l_mm)
    )

    if decomp is not None:
        (
            K,
            R_cam,
            t_cam_mm,
            up_normal_cam,
            signed_lambda,
            f_px,
            h_cam_mm,
            elev_deg,
        ) = decomp
        # Elevated ball-center plane homography:
        # In exact pinhole geometry: H_{z=R} = lambda * K [r1, r2, t + R * n_up]
        # Writing H_{z=R} = sign * H_exact + [0, 0, |lambda| * R * K @ n_up]
        # is identically equal to K[r1, r2, t + R*n_up] on true pinhole cameras
        # while maintaining 0.0 px cloth-corner drift on integer-rounded real ROIs.
        sign = 1.0 if signed_lambda >= 0.0 else -1.0
        lam_mag = abs(signed_lambda)
        H_world_signed = sign * H_world_to_img_z0
        delta_col3 = lam_mag * r_mm * (K @ up_normal_cam)
        H_world_to_img_zR = H_world_signed.copy()
        H_world_to_img_zR[:, 2] += delta_col3

        H_metric_to_img_zR = H_world_to_img_zR @ S_metric_to_world
        H_metric_to_img_zR /= H_metric_to_img_zR[2, 2]
        H_img_to_metric_zR = np.linalg.inv(H_metric_to_img_zR)
        H_img_to_metric_zR /= H_img_to_metric_zR[2, 2]

        calibration_mode = "pinhole_3d"
    else:
        # Deterministic foreshortening fallback for non-perspective / orthographic quads.
        K = None
        R_cam = None
        t_cam_mm = None
        up_normal_cam = None
        f_px = None
        h_cam_mm = None

        w_far = float(np.linalg.norm(pts[1] - pts[0]))
        w_near = float(np.linalg.norm(pts[2] - pts[3]))
        mid_far = 0.5 * (pts[0] + pts[1])
        mid_near = 0.5 * (pts[2] + pts[3])
        h_app = float(np.linalg.norm(mid_near - mid_far))

        if abs(w_near - w_far) / max(w_near, w_far, 1.0) <= 0.01:
            # Pure top-down / orthographic quad: zero sphere parallax.
            elev_deg = 90.0
            H_metric_to_img_zR = H_metric_to_img_z0.copy()
            H_img_to_metric_zR = H_img_to_metric_z0.copy()
            calibration_mode = "orthographic_fallback"
        else:
            sx = (0.5 * (w_far + w_near)) / table_w_mm
            sy = h_app / table_l_mm
            sin_elev = float(np.clip(sy / max(sx, 1e-9), 0.15, 1.0))
            elev_rad = math.asin(sin_elev)
            elev_deg = math.degrees(elev_rad)
            cot_elev = math.cos(elev_rad) / max(sin_elev, 1e-6)
            # In an oblique end-on view, a ball center at height R projects backward
            # (smaller metric Y, toward the far short rail) by delta_Y = R * cot(elev).
            delta_y_px = (r_mm * cot_elev) / mm_per_px_y
            shift_metric = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, -delta_y_px],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            H_metric_to_img_zR = H_metric_to_img_z0 @ shift_metric
            H_metric_to_img_zR /= H_metric_to_img_zR[2, 2]
            H_img_to_metric_zR = np.linalg.inv(H_metric_to_img_zR)
            H_img_to_metric_zR /= H_img_to_metric_zR[2, 2]
            calibration_mode = "foreshortening_fallback"

    H_img_ball_center_to_footpoint = H_metric_to_img_z0 @ H_img_to_metric_zR
    H_img_ball_center_to_footpoint /= H_img_ball_center_to_footpoint[2, 2]

    return TableCalibration(
        corners_px=pts,
        frame_size_px=(frame_w, frame_h),
        metric_size=(metric_w, metric_h),
        physical_table_mm=(table_w_mm, table_l_mm),
        ball_radius_mm=r_mm,
        native_crop_pad_px=int(native_crop_pad_px),
        mm_per_px_x=mm_per_px_x,
        mm_per_px_y=mm_per_px_y,
        ball_radius_px=ball_radius_px,
        H_img_to_metric_z0=H_img_to_metric_z0,
        H_metric_to_img_z0=H_metric_to_img_z0,
        H_img_to_metric_zR=H_img_to_metric_zR,
        H_metric_to_img_zR=H_metric_to_img_zR,
        H_img_ball_center_to_footpoint=H_img_ball_center_to_footpoint,
        K=K,
        R_cam=R_cam,
        t_cam_mm=t_cam_mm,
        up_normal_cam=up_normal_cam,
        focal_length_px=f_px,
        camera_height_mm=h_cam_mm,
        elevation_deg=elev_deg,
        calibration_mode=calibration_mode,
        crop_box=crop_box,
    )


def calibrate_from_match_config(
    match_cfg: Mapping[str, Any],
    geometry_defaults: Mapping[str, Any] | None = None,
) -> TableCalibration:
    """Build a :class:`TableCalibration` directly from a ``config/matches.yaml`` match entry."""
    defaults = geometry_defaults or {}
    roi = match_cfg.get("roi") or {}
    corners_px = roi.get("table_corners_px")
    if corners_px is None:
        raise ValueError("Match config is missing roi.table_corners_px")

    frame_size = match_cfg.get("frame_size_px")
    if frame_size is None:
        # Safe cohort fallback if caller passes an older config dict.
        cohort = str(match_cfg.get("cohort", "")).lower()
        frame_size = (854, 480) if cohort == "morocco" else (1280, 720)

    metric_size_raw = defaults.get("metric_canonical_size", METRIC_CANONICAL_SIZE)
    phys_raw = defaults.get("physical_table_mm", PHYSICAL_TABLE_MM)
    ball_r = float(defaults.get("ball_radius_mm", BALL_RADIUS_MM))
    pad_px = int(defaults.get("native_crop_pad_px", DEFAULT_NATIVE_CROP_PAD_PX))

    return calibrate_table_geometry(
        corners_px=corners_px,
        frame_size_px=(int(frame_size[0]), int(frame_size[1])),
        metric_size=(int(metric_size_raw[0]), int(metric_size_raw[1])),
        physical_table_mm=(float(phys_raw[0]), float(phys_raw[1])),
        ball_radius_mm=ball_r,
        native_crop_pad_px=pad_px,
    )


# ---------------------------------------------------------------------------
# Functional coordinate projection helpers
# ---------------------------------------------------------------------------


def metric_to_image_cloth_px(
    calib: TableCalibration,
    points_metric: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Map metric cloth footpoints ``(X, Y)`` to native image cloth pixels (``z = 0``)."""
    return calib.metric_to_image_cloth_px(points_metric)


def metric_to_image_ball_center_px(
    calib: TableCalibration,
    points_metric: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Map metric cloth footpoints ``(X, Y)`` to native image 2D ball centers (``z = R``)."""
    return calib.metric_to_image_ball_center_px(points_metric)


def image_cloth_to_metric_px(
    calib: TableCalibration,
    points_img: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Map native image cloth pixels (``z = 0``) to metric ``320x640`` coordinates."""
    return calib.image_cloth_to_metric_px(points_img)


def image_ball_center_to_metric_px(
    calib: TableCalibration,
    points_img: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Map native image 2D ball centers (``z = R``) directly to metric cloth footpoints."""
    return calib.image_ball_center_to_metric_px(points_img)


def image_ball_center_to_footpoint_px(
    calib: TableCalibration,
    points_img: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Map native image 2D ball centers (``z = R``) to native image cloth footpoints (``z = 0``)."""
    return calib.image_ball_center_to_footpoint_px(points_img)


def crop_ball_center_to_metric(
    calib: TableCalibration,
    points_crop_px: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Map padded-crop 2D ball centers directly to parallax-corrected metric ``320x640``."""
    return calib.crop_ball_center_to_metric(points_crop_px)


# ---------------------------------------------------------------------------
# Fast matrix-only Gate 2.0 geometric verification
# ---------------------------------------------------------------------------


def verify_calibration_geometry(
    calib: TableCalibration,
    *,
    pocket_tol_px: float = GATE_2_0_POCKET_TOL_PX,
) -> dict[str, Any]:
    """Run fast (< 1 ms) matrix-only Gate 2.0 geometric consistency checks."""
    checks: dict[str, bool] = {}
    errors: list[str] = []

    # 1. Exact 1:2 metric proportion & isotropic mm/px scale
    scale_diff = abs(calib.mm_per_px_x - calib.mm_per_px_y)
    isotropic_ok = (
        calib.metric_size == METRIC_CANONICAL_SIZE
        and scale_diff <= 1e-6
    )
    checks["isotropic_320x640"] = isotropic_ok
    if not isotropic_ok:
        errors.append(
            f"Non-isotropic metric scale: size={calib.metric_size}, "
            f"mm/px=({calib.mm_per_px_x:.5f}, {calib.mm_per_px_y:.5f})"
        )

    # 2. All 6 canonical pockets round-trip within pocket_tol_px (<= 6.0 px)
    canonical_pockets = calib.canonical_pockets_metric_px()
    pockets_img = calib.pockets_image_px()
    pockets_rt = calib.image_cloth_to_metric_px(pockets_img)
    pocket_errs = np.linalg.norm(pockets_rt - canonical_pockets, axis=1)
    max_pocket_err = float(np.max(pocket_errs))
    pockets_in_frame = bool(
        np.all(pockets_img[:, 0] >= 0.0)
        and np.all(pockets_img[:, 0] <= float(calib.frame_size_px[0]))
        and np.all(pockets_img[:, 1] >= 0.0)
        and np.all(pockets_img[:, 1] <= float(calib.frame_size_px[1]))
    )
    pockets_ok = (max_pocket_err <= float(pocket_tol_px)) and pockets_in_frame
    checks["six_pockets_within_tol"] = pockets_ok
    if not pockets_ok:
        errors.append(
            f"Pocket verification failed: max_rt_err={max_pocket_err:.3f}px, "
            f"in_frame={pockets_in_frame}"
        )

    # 3. Top-cushion-frozen balls (y_metric = ball_radius_px) stay inside
    #    padded native crop box and recover inside [0, 320] x [0, 640] via H_{z=R}.
    r_px = calib.ball_radius_px
    top_balls_metric = np.array(
        [
            [r_px, r_px],
            [0.5 * calib.metric_size[0], r_px],
            [calib.metric_size[0] - r_px, r_px],
        ],
        dtype=np.float64,
    )
    top_balls_img = calib.metric_to_image_ball_center_px(top_balls_metric)
    top_balls_recovered = calib.image_ball_center_to_metric_px(top_balls_img)
    top_balls_naive = calib.image_cloth_to_metric_px(top_balls_img)

    top_recovery_err = float(
        np.max(np.linalg.norm(top_balls_recovered - top_balls_metric, axis=1))
    )
    top_in_crop = all(
        calib.crop_box.contains_point(float(u), float(v)) for u, v in top_balls_img
    )
    top_in_table = bool(
        np.all(top_balls_recovered[:, 0] >= 0.0)
        and np.all(top_balls_recovered[:, 0] <= float(calib.metric_size[0]))
        and np.all(top_balls_recovered[:, 1] >= 0.0)
        and np.all(top_balls_recovered[:, 1] <= float(calib.metric_size[1]))
    )
    top_ok = top_in_crop and top_in_table and (top_recovery_err < 0.5)
    checks["top_cushion_parallax_and_crop"] = top_ok
    if not top_ok:
        errors.append(
            f"Top-cushion check failed: in_crop={top_in_crop}, "
            f"in_table={top_in_table}, recovery_err={top_recovery_err:.4f}px"
        )

    # 4. Physically plausible elevation angle
    elev_ok = 5.0 <= calib.elevation_deg <= 90.0
    checks["plausible_elevation"] = elev_ok
    if not elev_ok:
        errors.append(f"Implausible camera elevation_deg={calib.elevation_deg:.2f}")

    # Measure mid-far parallax shift magnitude (naive y vs true y)
    naive_top_min_y = float(np.min(top_balls_naive[:, 1]))
    parallax_shift_top_px = float(np.mean(top_balls_metric[:, 1] - top_balls_naive[:, 1]))

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "errors": errors,
        "calibration_mode": calib.calibration_mode,
        "focal_length_px": calib.focal_length_px,
        "elevation_deg": round(calib.elevation_deg, 2),
        "max_pocket_roundtrip_err_px": round(max_pocket_err, 6),
        "top_cushion_recovery_err_px": round(top_recovery_err, 6),
        "naive_z0_top_cushion_min_y_px": round(naive_top_min_y, 2),
        "parallax_shift_top_metric_px": round(parallax_shift_top_px, 2),
        "crop_box": calib.crop_box.as_dict(),
    }


# ---------------------------------------------------------------------------
# Side-by-side Gate 2.0 Diagnostic Overlay Renderer
# ---------------------------------------------------------------------------


def render_calibration_diagnostic(
    frame_bgr: np.ndarray,
    calib: TableCalibration,
    *,
    match_id: str = "",
    pocket_tol_px: float = GATE_2_0_POCKET_TOL_PX,
    sample_grid_metric: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    """Render a side-by-side BGR diagnostic image for Gate 2.0 visual verification.

    Left panel:
      Native frame showing ``table_corners_px`` polygon, ``+pad_px`` YOLO crop
      box, back-projected 6 pocket mouths, and 3D parallax shift vectors
      (magenta circle = elevated ball center at ``z = R``, green dot = cloth
      contact footpoint at ``z = 0``, white arrow connecting them).
    Right panel:
      Metric-warped ``320x640`` (1:2) top-down cloth view with a dark margin so
      all 6 canonical pockets, ``6 px`` Gate 2.0 tolerance rings, and isotropic
      ball-radius (``R ≈ 8.21 px``) reference circles are clearly visible.
    """
    cv = _require_cv2()
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must be a non-empty (H, W, 3) BGR image.")

    # --- Left Panel: Native frame annotations ---
    native_vis = frame_bgr.copy()
    frame_h, frame_w = native_vis.shape[:2]

    # Padded native YOLO crop box (yellow)
    cb = calib.crop_box
    cv.rectangle(
        native_vis,
        (cb.x, cb.y),
        (max(cb.x, cb.x2 - 1), max(cb.y, cb.y2 - 1)),
        (0, 220, 255),
        2,
    )
    cv.putText(
        native_vis,
        f"YOLO crop +{cb.pad_px}px ({cb.w}x{cb.h})",
        (cb.x + 4, max(18, cb.y - 6)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 220, 255),
        1,
        cv.LINE_AA,
    )

    # Inner cushion quadrilateral (cyan)
    poly = np.round(calib.corners_px).astype(np.int32).reshape(-1, 1, 2)
    cv.polylines(native_vis, [poly], isClosed=True, color=(255, 220, 0), thickness=2)

    # Back-projected 6 pocket mouths (green rings + labels)
    pockets_img = calib.pockets_image_px()
    for name, (pu, pv) in zip(CANONICAL_POCKET_NAMES, pockets_img):
        center = (int(round(pu)), int(round(pv)))
        cv.circle(native_vis, center, 7, (60, 255, 90), 2, cv.LINE_AA)
        cv.circle(native_vis, center, 2, (60, 255, 90), -1, cv.LINE_AA)
        cv.putText(
            native_vis,
            name,
            (center[0] + 8, max(14, center[1] - 4)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (60, 255, 90),
            1,
            cv.LINE_AA,
        )

    # Sample parallax shift vectors (ball center z=R -> cloth footpoint z=0)
    if sample_grid_metric is None:
        r_px = calib.ball_radius_px
        w_m, h_m = float(calib.metric_size[0]), float(calib.metric_size[1])
        sample_pts_metric = np.array(
            [
                [0.25 * w_m, r_px],
                [0.50 * w_m, r_px],
                [0.75 * w_m, r_px],
                [0.25 * w_m, 0.30 * h_m],
                [0.50 * w_m, 0.50 * h_m],
                [0.75 * w_m, 0.30 * h_m],
                [0.25 * w_m, 0.75 * h_m],
                [0.50 * w_m, h_m - r_px],
                [0.75 * w_m, 0.75 * h_m],
            ],
            dtype=np.float64,
        )
    else:
        sample_pts_metric = np.asarray(sample_grid_metric, dtype=np.float64)

    foot_img = calib.metric_to_image_cloth_px(sample_pts_metric)
    ball_img = calib.metric_to_image_ball_center_px(sample_pts_metric)
    for (fu, fv), (bu, bv) in zip(foot_img, ball_img):
        p_foot = (int(round(fu)), int(round(fv)))
        p_ball = (int(round(bu)), int(round(bv)))
        cv.arrowedLine(
            native_vis,
            p_ball,
            p_foot,
            (255, 255, 255),
            1,
            cv.LINE_AA,
            tipLength=0.35,
        )
        cv.circle(native_vis, p_ball, 4, (255, 0, 255), 1, cv.LINE_AA)
        cv.circle(native_vis, p_foot, 2, (0, 255, 140), -1, cv.LINE_AA)

    # --- Right Panel: Metric 320x640 top-down warp with border margin ---
    warped = calib.warp_metric_frame(frame_bgr)
    margin = 28
    w_m_int, h_m_int = calib.metric_size
    right_panel = np.full(
        (h_m_int + 2 * margin, w_m_int + 2 * margin, 3),
        (22, 26, 32),
        dtype=np.uint8,
    )
    right_panel[margin : margin + h_m_int, margin : margin + w_m_int] = warped

    # Playing surface inner boundary
    cv.rectangle(
        right_panel,
        (margin, margin),
        (margin + w_m_int, margin + h_m_int),
        (255, 220, 0),
        1,
    )

    # 6 canonical pockets + Gate 2.0 tolerance rings (6 px)
    tol_r = max(1, int(round(float(pocket_tol_px))))
    for name, (px_m, py_m) in zip(CANONICAL_POCKET_NAMES, calib.canonical_pockets_metric_px()):
        cx_p = margin + int(round(px_m))
        cy_p = margin + int(round(py_m))
        cv.circle(right_panel, (cx_p, cy_p), tol_r, (60, 255, 90), 1, cv.LINE_AA)
        cv.circle(right_panel, (cx_p, cy_p), 2, (60, 255, 90), -1, cv.LINE_AA)
        tx = cx_p - 22 if px_m > 0 else cx_p + 8
        ty = cy_p + 14 if py_m == 0 else cy_p - 6
        cv.putText(
            right_panel,
            name,
            (tx, ty),
            cv.FONT_HERSHEY_SIMPLEX,
            0.38,
            (60, 255, 90),
            1,
            cv.LINE_AA,
        )

    # Isotropic ball-radius (R ≈ 8.2 px) reference circles (top-frozen, center, bottom-frozen)
    r_int = max(2, int(round(calib.ball_radius_px)))
    ref_balls_metric = [
        (0.5 * w_m_int, calib.ball_radius_px),
        (0.5 * w_m_int, 0.5 * h_m_int),
        (0.5 * w_m_int, h_m_int - calib.ball_radius_px),
    ]
    for bx, by in ref_balls_metric:
        cv.circle(
            right_panel,
            (margin + int(round(bx)), margin + int(round(by))),
            r_int,
            (255, 110, 255),
            1,
            cv.LINE_AA,
        )

    # Resize left panel to match right panel height while preserving aspect ratio
    target_h = right_panel.shape[0]
    scale = float(target_h) / float(max(1, frame_h))
    left_w = max(64, int(round(frame_w * scale)))
    left_panel = cv.resize(native_vis, (left_w, target_h), interpolation=cv.INTER_AREA)

    # Top header banner across combined canvas
    header_h = 44
    divider_w = 4
    total_w = left_w + divider_w + right_panel.shape[1]
    canvas = np.full((header_h + target_h, total_w, 3), (15, 20, 26), dtype=np.uint8)
    canvas[header_h:, :left_w] = left_panel
    canvas[header_h:, left_w : left_w + divider_w] = (50, 62, 78)
    canvas[header_h:, left_w + divider_w :] = right_panel

    f_txt = f"f={calib.focal_length_px:.0f}px" if calib.focal_length_px is not None else "f=fallback"
    title = (
        f"{match_id or 'table'} | mode={calib.calibration_mode} | {f_txt} | "
        f"elev={calib.elevation_deg:.1f}deg | {calib.mm_per_px_x:.2f} mm/px | R={calib.ball_radius_px:.2f}px"
    )
    cv.putText(
        canvas,
        title,
        (12, 28),
        cv.FONT_HERSHEY_SIMPLEX,
        0.56,
        (230, 237, 243),
        1,
        cv.LINE_AA,
    )
    cv.putText(
        canvas,
        "Metric 320x640 (1:2) | 6px tol",
        (left_w + divider_w + 14, 28),
        cv.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 230, 160),
        1,
        cv.LINE_AA,
    )
    return canvas


def save_calibration_diagnostic(
    frame_bgr: np.ndarray,
    calib: TableCalibration,
    output_path: str | Path,
    *,
    match_id: str = "",
    pocket_tol_px: float = GATE_2_0_POCKET_TOL_PX,
) -> Path:
    """Render and write a Gate 2.0 calibration diagnostic PNG to ``output_path``."""
    cv = _require_cv2()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = render_calibration_diagnostic(
        frame_bgr,
        calib,
        match_id=match_id,
        pocket_tol_px=pocket_tol_px,
    )
    ok = cv.imwrite(str(out), img)
    if not ok:
        raise RuntimeError(f"Failed to write calibration diagnostic image to {out}")
    return out
