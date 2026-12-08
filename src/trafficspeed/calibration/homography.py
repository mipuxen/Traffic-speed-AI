"""Image-to-road-plane homography.

[X, Y, 1]^T ~ H [u, v, 1]^T maps undistorted image pixels (u, v) to metric
road-plane coordinates (X, Y) in meters. Valid only for a flat road region.

Estimation uses the normalized Direct Linear Transform (Hartley & Zisserman,
Multiple View Geometry, Alg. 4.2): translate each point set to its centroid and
scale it to mean distance sqrt(2) before solving with SVD, then denormalize.
"""

from __future__ import annotations

import numpy as np


class CalibrationError(ValueError):
    """Raised when correspondences cannot give a trustworthy homography."""


def _as_points(points, name: str) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CalibrationError(f"{name} must have shape (N, 2)")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError(f"{name} contains non-finite values")
    return arr


def _normalizer(points: np.ndarray) -> np.ndarray:
    centroid = points.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(points - centroid, axis=1))
    if mean_dist <= 0:
        raise CalibrationError("points are all identical")
    s = np.sqrt(2.0) / mean_dist
    return np.array([[s, 0, -s * centroid[0]], [0, s, -s * centroid[1]], [0, 0, 1]])


def _triangle_area(a, b, c) -> float:
    return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def check_general_position(points: np.ndarray, rel_tol: float = 1e-3) -> None:
    """Reject sets that are (nearly) collinear.

    For exactly four points no three may be collinear. For more points the set
    as a whole must span 2D (smallest singular value of centred points is not tiny).
    Areas are compared with the squared spread of the set, so the test is scale-free.
    """
    n = len(points)
    spread = np.ptp(points, axis=0).max()
    if spread <= 0:
        raise CalibrationError("points are all identical")
    if n == 4:
        for i in range(4):
            tri = [points[j] for j in range(4) if j != i]
            if _triangle_area(*tri) < rel_tol * spread * spread:
                raise CalibrationError("three of the four points are (nearly) collinear")
    centred = points - points.mean(axis=0)
    sv = np.linalg.svd(centred, compute_uv=False)
    if sv[-1] < rel_tol * sv[0]:
        raise CalibrationError("points are (nearly) collinear")


def estimate_homography(image_points, world_points) -> np.ndarray:
    """Estimate H (3x3, unit Frobenius norm, w > 0 at the inputs) from >= 4 correspondences."""
    img = _as_points(image_points, "image_points")
    wld = _as_points(world_points, "world_points")
    if len(img) != len(wld):
        raise CalibrationError("image_points and world_points differ in length")
    if len(img) < 4:
        raise CalibrationError("at least 4 correspondences are required")
    check_general_position(img)
    check_general_position(wld)

    t_img, t_wld = _normalizer(img), _normalizer(wld)
    img_h = np.c_[img, np.ones(len(img))] @ t_img.T
    wld_h = np.c_[wld, np.ones(len(wld))] @ t_wld.T

    rows = []
    for (u, v, _), (x, y, _) in zip(img_h, wld_h):
        rows.append([-u, -v, -1, 0, 0, 0, x * u, x * v, x])
        rows.append([0, 0, 0, -u, -v, -1, y * u, y * v, y])
    _, sv, vt = np.linalg.svd(np.asarray(rows))
    h_norm = vt[-1].reshape(3, 3)
    h = np.linalg.inv(t_wld) @ h_norm @ t_img
    return normalize_homography(h, img)


def homogeneous_w(h: np.ndarray, points) -> np.ndarray:
    """Third homogeneous coordinate of H [u, v, 1]^T for each point."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h = np.asarray(h, dtype=np.float64)
    return pts @ h[2, :2] + h[2, 2]


def normalize_homography(h: np.ndarray, image_points) -> np.ndarray:
    """Scale H to unit Frobenius norm with w > 0 over ``image_points``.

    Dividing by H[2,2] would reject valid homographies whose H[2,2] is zero
    (the image origin lies on the vanishing line). The sign is fixed so that
    the observed points are in front of the vanishing line; if they straddle
    it, no single plane mapping is valid for them.
    """
    h = np.asarray(h, dtype=np.float64)
    norm = np.linalg.norm(h)
    if not np.all(np.isfinite(h)) or norm == 0.0:
        raise CalibrationError("singular homography")
    h = h / norm
    w = homogeneous_w(h, image_points)
    if np.all(w < 0):
        h, w = -h, -w
    scale = np.abs(h[:2, :]).max()
    if not np.all(w > 1e-12 * max(scale, 1.0)):
        raise CalibrationError("points lie on or across the vanishing line of the homography")
    if abs(np.linalg.det(h)) < 1e-15:
        raise CalibrationError("singular homography")
    return h


def apply_homography(h: np.ndarray, points, min_w: float = 1e-9) -> np.ndarray:
    """Map (N, 2) points through H. Rows whose homogeneous w is ~0 become NaN."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.c_[pts, np.ones(len(pts))] @ np.asarray(h, dtype=np.float64).T
    w = hom[:, 2:3]
    out = np.full((len(pts), 2), np.nan)
    ok = np.abs(w[:, 0]) > min_w
    out[ok] = hom[ok, :2] / w[ok]
    return out


def metric_errors(h: np.ndarray, image_points, world_points) -> np.ndarray:
    """Euclidean road-plane error in meters for each correspondence."""
    predicted = apply_homography(h, image_points)
    return np.linalg.norm(predicted - np.asarray(world_points, dtype=np.float64), axis=1)


def pixel_errors(h: np.ndarray, image_points, world_points) -> np.ndarray:
    """Reprojection error in pixels (world -> image through H^-1)."""
    predicted = apply_homography(np.linalg.inv(h), world_points)
    return np.linalg.norm(predicted - np.asarray(image_points, dtype=np.float64), axis=1)
