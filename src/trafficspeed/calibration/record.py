"""Versioned calibration record: fit, validate, store, and apply.

A record is only valid for the exact camera setup it was made for: same
resolution, pose, zoom, crop and stabilisation. Any change means a new
calibration and a new version string. Records hold no location metadata.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .geometry import point_in_polygon
from .homography import (
    CalibrationError,
    apply_homography,
    estimate_homography,
    homogeneous_w,
    metric_errors,
    pixel_errors,
)


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole camera matrix and OpenCV distortion coefficients for one resolution."""

    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...] = ()  # k1, k2, p1, p2[, k3, ...]

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    def undistort(self, points) -> np.ndarray:
        """Undistort pixel points, returning pixels in the same camera matrix."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        if not any(self.dist):
            return pts.reshape(-1, 2)
        import cv2

        k = self.matrix()
        return cv2.undistortPoints(pts, k, np.asarray(self.dist, dtype=np.float64), P=k).reshape(-1, 2)


@dataclass(frozen=True)
class DistanceCheck:
    """Two image points whose real separation was measured independently."""

    image_a: tuple[float, float]
    image_b: tuple[float, float]
    measured_m: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.measured_m) and self.measured_m > 0):
            raise CalibrationError(f"measured_m must be finite and positive, got {self.measured_m}")


@dataclass(frozen=True)
class ValidationReport:
    n_fit: int
    n_control: int
    fit_rms_m: float
    fit_rms_px: float
    control_mean_m: float | None
    control_max_m: float | None
    distance_abs_errors_m: tuple[float, ...]
    distance_rel_errors: tuple[float, ...]

    def passes(self, max_control_error_m: float, max_distance_rel_error: float) -> bool:
        """True only with independent evidence and every error finite and within threshold.

        Comparisons are written so that NaN or a missing value fails.
        """
        if self.n_control == 0 and not self.distance_rel_errors:
            return False  # never valid without independent evidence
        if self.n_control > 0:
            if self.control_max_m is None or not (self.control_max_m <= max_control_error_m):
                return False
        if not all(math.isfinite(e) for e in self.distance_abs_errors_m):
            return False
        return all(e <= max_distance_rel_error for e in self.distance_rel_errors)


@dataclass(frozen=True)
class CalibrationRecord:
    version: str
    image_size: tuple[int, int]  # (width, height)
    homography: tuple[tuple[float, ...], ...]
    roi: tuple[tuple[float, float], ...]  # validated image region; outside it -> no metric output
    report: ValidationReport
    intrinsics: Intrinsics | None = None
    notes: dict = field(default_factory=dict)

    @property
    def h(self) -> np.ndarray:
        return np.asarray(self.homography, dtype=np.float64)

    def check_frame(self, width: int, height: int) -> None:
        if (width, height) != tuple(self.image_size):
            raise CalibrationError(
                f"frame size {width}x{height} differs from calibration {self.image_size[0]}x{self.image_size[1]}"
            )

    def image_to_world(self, points) -> np.ndarray:
        """Map distorted pixel points to road meters. Points outside the ROI become NaN."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        inside = np.array([point_in_polygon((float(x), float(y)), self.roi) for x, y in pts], dtype=bool)
        undist = self.intrinsics.undistort(pts) if self.intrinsics else pts
        world = apply_homography(self.h, undist)
        world[~inside | (homogeneous_w(self.h, undist) <= 0)] = np.nan  # outside ROI or beyond the horizon
        return world

    def require_validated(self, max_control_error_m: float = 0.3, max_distance_rel_error: float = 0.02) -> None:
        """Raise CalibrationError unless the stored validation report passes the thresholds."""
        if not self.report.passes(max_control_error_m, max_distance_rel_error):
            raise CalibrationError(
                f"calibration {self.version!r} did not pass validation "
                f"(control <= {max_control_error_m} m, distance <= {max_distance_rel_error:.0%})"
            )

    def to_json(self) -> str:
        data = asdict(self)
        return json.dumps(data, indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @staticmethod
    def from_dict(data: dict) -> "CalibrationRecord":
        intr = data.get("intrinsics")
        return CalibrationRecord(
            version=str(data["version"]),
            image_size=tuple(int(v) for v in data["image_size"]),
            homography=tuple(tuple(float(v) for v in row) for row in data["homography"]),
            roi=tuple((float(x), float(y)) for x, y in data["roi"]),
            report=ValidationReport(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in data["report"].items()}
            ),
            intrinsics=Intrinsics(**{**intr, "dist": tuple(intr.get("dist", ()))}) if intr else None,
            notes=dict(data.get("notes", {})),
        )

    @staticmethod
    def load(path: str | Path) -> "CalibrationRecord":
        return CalibrationRecord.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else math.nan


def fit_calibration(
    version: str,
    image_size: tuple[int, int],
    fit_image,
    fit_world,
    roi,
    control_image=(),
    control_world=(),
    distance_checks: tuple[DistanceCheck, ...] = (),
    intrinsics: Intrinsics | None = None,
    notes: dict | None = None,
) -> CalibrationRecord:
    """Fit H on one point set and validate it on independent control points and distances."""
    if not version:
        raise CalibrationError("version is required")
    if len(roi) < 3:
        raise CalibrationError("roi needs at least 3 vertices")
    fit_img = np.asarray(fit_image, dtype=np.float64).reshape(-1, 2)
    if intrinsics:
        fit_img = intrinsics.undistort(fit_img)
    h = estimate_homography(fit_img, fit_world)
    roi_img = np.asarray(roi, dtype=np.float64).reshape(-1, 2)
    if intrinsics:
        roi_img = intrinsics.undistort(roi_img)
    if not np.all(homogeneous_w(h, roi_img) > 0):
        raise CalibrationError("roi reaches the horizon (vanishing line) of the road plane")

    ctrl_img = np.asarray(control_image, dtype=np.float64).reshape(-1, 2)
    if intrinsics and len(ctrl_img):
        ctrl_img = intrinsics.undistort(ctrl_img)
    ctrl_err = metric_errors(h, ctrl_img, control_world) if len(ctrl_img) else np.array([])

    abs_errs, rel_errs = [], []
    for check in distance_checks:
        pts = np.array([check.image_a, check.image_b], dtype=np.float64)
        if intrinsics:
            pts = intrinsics.undistort(pts)
        a, b = apply_homography(h, pts)
        est = float(np.linalg.norm(a - b))
        abs_errs.append(abs(est - check.measured_m))
        rel_errs.append(abs(est - check.measured_m) / check.measured_m)

    report = ValidationReport(
        n_fit=len(fit_img),
        n_control=len(ctrl_img),
        fit_rms_m=_rms(metric_errors(h, fit_img, fit_world)),
        fit_rms_px=_rms(pixel_errors(h, fit_img, fit_world)),
        control_mean_m=float(ctrl_err.mean()) if len(ctrl_err) else None,
        control_max_m=float(ctrl_err.max()) if len(ctrl_err) else None,
        distance_abs_errors_m=tuple(abs_errs),
        distance_rel_errors=tuple(rel_errs),
    )
    return CalibrationRecord(
        version=version,
        image_size=(int(image_size[0]), int(image_size[1])),
        homography=tuple(tuple(float(v) for v in row) for row in h),
        roi=tuple((float(x), float(y)) for x, y in roi),
        report=report,
        intrinsics=intrinsics,
        notes=dict(notes or {}),
    )
