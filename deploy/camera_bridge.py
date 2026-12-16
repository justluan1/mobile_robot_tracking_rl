"""30 Hz Overhead Camera Calibration, Arena Homography & 6D Adaptive Kalman Filter (AKF) bridge.

Produces telemetry directly compatible with OnnxTrackingController.step_from_akf_telemetry():
  (x_cm, y_cm, phi_deg, vx_cms, vy_cms, w_rads, cam_stale)
in standard math coordinates (center (0, 0), +X right, +Y up, phi_deg CCW from +X).
"""

import json
import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


class LensUndistort:
    """Optional lens undistortion via OpenCV camera_matrix.npz or quick radial k1/k2 JSON."""

    def __init__(self, width: int = 1280, height: int = 720, calib_dir: Optional[Path] = None) -> None:
        self.w = int(width)
        self.h = int(height)
        self.k1 = 0.0
        self.k2 = 0.0
        self.enabled = False
        self.K: Optional[np.ndarray] = None
        self.D: Optional[np.ndarray] = None
        self.map1: Optional[np.ndarray] = None
        self.map2: Optional[np.ndarray] = None
        self.mode = "none"
        if calib_dir is not None:
            self.load(Path(calib_dir))

    def load(self, calib_dir: Path) -> None:
        mat_path = calib_dir / "camera_matrix.npz"
        if mat_path.exists():
            try:
                data = np.load(str(mat_path))
                self.K, self.D = data["camera_matrix"], data["dist_coeffs"]
                self.mode = "matrix"
                self._compute_maps()
                self.enabled = True
                return
            except Exception:
                pass
        cfg_path = calib_dir / "lens_config.json"
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.k1 = float(cfg.get("k1", 0.0))
                self.k2 = float(cfg.get("k2", 0.0))
                self.enabled = bool(cfg.get("enabled", False))
                self.mode = "quick"
                if abs(self.k1) > 1e-4:
                    self._compute_quick_maps()
            except Exception:
                pass

    def _compute_maps(self) -> None:
        assert self.K is not None and self.D is not None
        new_k, _ = cv2.getOptimalNewCameraMatrix(self.K, self.D, (self.w, self.h), 0, (self.w, self.h))
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.D, None, new_k, (self.w, self.h), cv2.CV_16SC2
        )

    def _compute_quick_maps(self) -> None:
        cx, cy = self.w / 2.0, self.h / 2.0
        f = float(max(self.w, self.h))
        k_mat = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        d_vec = np.array([self.k1, self.k2, 0.0, 0.0, 0.0], dtype=np.float64)
        new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, d_vec, (self.w, self.h), 0, (self.w, self.h))
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            k_mat, d_vec, None, new_k, (self.w, self.h), cv2.CV_16SC2
        )

    def apply(self, frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if not self.enabled or self.map1 is None or self.map2 is None or frame is None:
            return frame
        if (frame.shape[1], frame.shape[0]) != (self.w, self.h):
            self.w, self.h = frame.shape[1], frame.shape[0]
            if self.mode == "matrix" and self.K is not None:
                self._compute_maps()
            elif self.mode == "quick":
                self._compute_quick_maps()
        return cv2.remap(frame, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)


class ArenaHomography:
    """Perspective transform from image pixels to 1.0 x 1.0 m arena coordinates ([-50, +50] cm)."""

    def __init__(self, corner_pixels_tl_tr_br_bl: np.ndarray, arena_size_cm: float = 100.0) -> None:
        src = np.asarray(corner_pixels_tl_tr_br_bl, dtype=np.float32).reshape(4, 2)
        half = 0.5 * float(arena_size_cm)
        # Map top-left -> (-half, +half), top-right -> (+half, +half), bottom-right -> (+half, -half), bottom-left -> (-half, -half)
        dst = np.array(
            [[-half, half], [half, half], [half, -half], [-half, -half]],
            dtype=np.float32,
        )
        self.H: np.ndarray = cv2.getPerspectiveTransform(src, dst)

    def pixel_to_arena_cm(self, px: float, py: float) -> Tuple[float, float]:
        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.H)[0, 0]
        return float(out[0]), float(out[1])

    def markers_to_pose_cm_deg(
        self, rear_px: Tuple[float, float], front_px: Tuple[float, float]
    ) -> Tuple[float, float, float]:
        """Convert (rear_marker, front_marker) image pixels into (x_cm, y_cm, phi_deg) in math frame."""
        xr, yr = self.pixel_to_arena_cm(rear_px[0], rear_px[1])
        xf, yf = self.pixel_to_arena_cm(front_px[0], front_px[1])
        xc = 0.5 * (xr + xf)
        yc = 0.5 * (yr + yf)
        phi_deg = math.degrees(math.atan2(yf - yr, xf - xr))
        return xc, yc, phi_deg


class AdaptiveKalman6D:
    """6D constant-velocity Kalman Filter (x_cm, y_cm, phi_deg, vx_cms, vy_cms, w_degs) with outlier rejection."""

    def __init__(self, dt: float = 1.0 / 30.0) -> None:
        self.dt = float(dt)
        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.a: Optional[float] = None
        self.vx = 0.0
        self.vy = 0.0
        self.w_deg = 0.0
        self.Px = np.diag([10.0, 10.0])
        self.Py = np.diag([10.0, 10.0])
        self.Pa = np.diag([10.0, 10.0])
        self.q_pos, self.q_vel, self.q_ang, self.q_w = 8.0, 45.0, 12.0, 50.0
        self.r_pos_base, self.r_ang_base = 0.45, 1.5
        self.outlier_count = 0

    def reset(self) -> None:
        self.x = self.y = self.a = None
        self.vx = self.vy = self.w_deg = 0.0
        self.Px = np.diag([10.0, 10.0])
        self.Py = np.diag([10.0, 10.0])
        self.Pa = np.diag([10.0, 10.0])
        self.outlier_count = 0

    @staticmethod
    def _kf_step(
        pos: float,
        vel: float,
        P: np.ndarray,
        meas: float,
        dt: float,
        q_p: float,
        q_v: float,
        r_eff: float,
        is_angle: bool = False,
    ) -> Tuple[float, float, np.ndarray]:
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = np.array([[q_p * dt, 0.0], [0.0, q_v * dt]], dtype=np.float64)
        state_pred = F @ np.array([pos, vel], dtype=np.float64)
        P_pred = F @ P @ F.T + Q
        innov = ((meas - state_pred[0] + 180.0) % 360.0) - 180.0 if is_angle else (meas - state_pred[0])
        K = P_pred[:, 0] / (P_pred[0, 0] + r_eff)
        state_new = state_pred + K * innov
        if is_angle:
            state_new[0] = ((state_new[0] + 180.0) % 360.0) - 180.0
        P_new = (np.eye(2) - np.outer(K, np.array([1.0, 0.0]))) @ P_pred
        return float(state_new[0]), float(state_new[1]), P_new

    def update(self, xm_cm: float, ym_cm: float, am_deg: float, quality: float = 1.0, dt: Optional[float] = None) -> None:
        q = float(np.clip(quality, 0.1, 1.0))
        r_pos, r_ang = self.r_pos_base / (q * q), self.r_ang_base / (q * q)
        step_dt = dt if (dt is not None and dt > 0.001) else self.dt
        am_wrap = ((float(am_deg) + 180.0) % 360.0) - 180.0

        if self.x is None or self.y is None or self.a is None:
            self.x, self.y, self.a = float(xm_cm), float(ym_cm), am_wrap
            self.vx = self.vy = self.w_deg = 0.0
            return

        v_speed = math.hypot(self.vx, self.vy)
        dp = math.hypot(xm_cm - self.x, ym_cm - self.y)
        if dp > max(3.5, v_speed * step_dt * 2.2 + 2.0):
            self.outlier_count += 1
            if self.outlier_count < 5:
                self.predict_only(step_dt)
                return
            self.outlier_count = 0
            self.x, self.y, self.a = float(xm_cm), float(ym_cm), am_wrap
            self.vx = self.vy = self.w_deg = 0.0
            return
        self.outlier_count = 0

        if v_speed < 1.0 and dp < 0.15:
            r_pos *= 4.0
        if abs(self.w_deg) < 2.0 and abs(((am_wrap - self.a + 180.0) % 360.0) - 180.0) < 0.8:
            r_ang *= 3.0

        self.x, self.vx, self.Px = self._kf_step(self.x, self.vx, self.Px, xm_cm, step_dt, self.q_pos, self.q_vel, r_pos)
        self.y, self.vy, self.Py = self._kf_step(self.y, self.vy, self.Py, ym_cm, step_dt, self.q_pos, self.q_vel, r_pos)
        self.a, self.w_deg, self.Pa = self._kf_step(
            self.a, self.w_deg, self.Pa, am_wrap, step_dt, self.q_ang, self.q_w, r_ang, is_angle=True
        )

    def predict_only(self, dt: Optional[float] = None) -> None:
        if self.x is None or self.y is None or self.a is None:
            return
        step_dt = dt if (dt is not None and dt > 0.001) else self.dt
        self.x += self.vx * step_dt
        self.y += self.vy * step_dt
        self.a = ((self.a + self.w_deg * step_dt + 180.0) % 360.0) - 180.0
        self.vx *= 0.98
        self.vy *= 0.98
        self.w_deg *= 0.98
        F_ = np.array([[1.0, step_dt], [0.0, 1.0]], dtype=np.float64)
        for attr, qp, qv in (("Px", self.q_pos, self.q_vel), ("Py", self.q_pos, self.q_vel), ("Pa", self.q_ang, self.q_w)):
            p_mat = F_ @ getattr(self, attr) @ F_.T + np.array([[qp * step_dt, 0.0], [0.0, qv * step_dt]])
            setattr(self, attr, np.clip(p_mat, -1e3, 1e3))

    def get_akf_telemetry(self) -> Tuple[float, float, float, float, float, float]:
        """Return (x_cm, y_cm, phi_deg, vx_cms, vy_cms, w_rads) for OnnxTrackingController."""
        if self.x is None or self.y is None or self.a is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        return (
            float(self.x),
            float(self.y),
            float(self.a),
            float(self.vx),
            float(self.vy),
            math.radians(float(self.w_deg)),
        )
