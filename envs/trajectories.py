"""Arc-length parameterized trajectory generator matching Mobile_Robot_1.

Training trajectories: circle, eight, rose3, butterfly.
Unseen Zero-Shot evaluation trajectories: rounded_rect, lissajous_2_3.
Includes Curvature-Aware Speed Modulation for tight corners (|kappa| > 8.0 m^-1).
"""

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

TRAJECTORY_TYPES = ("circle", "eight", "rose3", "butterfly")
UNSEEN_TRAJECTORY_TYPES = ("rounded_rect", "lissajous_2_3")
PROCEDURAL_TRAJECTORY_TYPES = (
    "fourier_blob",
    "random_polygon",
    "clothoid_spiral",
    "chicane_slalom",
    "star_petal",
    "open_point_to_point",
)
_TWO_PI = 2.0 * math.pi


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return ((angle + math.pi) % _TWO_PI) - math.pi


@dataclass
class TrajectorySpec:
    """Configuration for a closed periodic trajectory."""

    traj_type: str = "circle"
    scale_x: float = 0.28       # radius or semi-width (m)
    scale_y: float = 0.28       # semi-height (m)
    center_x: float = 0.0       # m
    center_y: float = 0.0       # m
    v_nom: float = 0.20         # nominal speed along curve (m/s)
    reverse: bool = False       # clockwise if True, CCW if False
    phase_offset: float = 0.0   # arc-length phase offset [0, 1)
    a_lat_max: float = 0.38     # lateral centripetal acceleration limit (m/s^2)
    closed: bool = True         # False for open point-to-point paths
    traj_seed: int = 0          # seed for procedural trajectory generation


class ProceduralTrajectoryGenerator:
    """Seeded 6-family procedural trajectory generator bounded in [-0.34, 0.34] m with R_min >= 0.075 m."""

    MAX_COORD_M: float = 0.34
    MIN_RADIUS_M: float = 0.075

    @classmethod
    def _enforce_bounds_and_curvature(
        cls, xr: np.ndarray, yr: np.ndarray, closed: bool, max_coord: float = 0.34, min_radius: float = 0.075
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resample, smooth curvature until R_min >= min_radius, and clamp coordinates to [-max_coord, max_coord]."""
        n = len(xr)
        max_k = (1.0 / min_radius) - 1.1  # ~12.23 m^-1 safety margin below 13.33 m^-1

        def _resample_uniform(px: np.ndarray, py: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
            if closed:
                dx_s = np.diff(px, append=px[0])
                dy_s = np.diff(py, append=py[0])
                cum = np.concatenate(([0.0], np.cumsum(np.hypot(dx_s, dy_s))))
                tot = float(max(cum[-1], 1e-4))
                sg = np.linspace(0.0, tot, n, endpoint=False)
                return np.interp(sg, cum, np.append(px, px[0])), np.interp(sg, cum, np.append(py, py[0])), tot / n
            dx_s = np.diff(px)
            dy_s = np.diff(py)
            cum = np.concatenate(([0.0], np.cumsum(np.hypot(dx_s, dy_s))))
            tot = float(max(cum[-1], 1e-4))
            sg = np.linspace(0.0, tot, n, endpoint=True)
            return np.interp(sg, cum, px), np.interp(sg, cum, py), tot / max(n - 1, 1)

        def _fit_box(px: np.ndarray, py: np.ndarray, expand_min: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
            ext = max(float(np.max(np.abs(px))), float(np.max(np.abs(py))))
            if ext > max_coord:
                s = max_coord / ext
                return px * s, py * s
            if expand_min > 0.0 and 1e-4 < ext < expand_min:
                s = expand_min / ext
                return px * s, py * s
            return px, py

        xr, yr = _fit_box(xr, yr)
        xr, yr, ds = _resample_uniform(xr, yr)

        k_win = 41
        k_pad = k_win // 2
        kern = np.ones(k_win, dtype=np.float64) / k_win

        for _ in range(80):
            if closed:
                dx = 0.5 * (np.roll(xr, -1) - np.roll(xr, 1))
                dy = 0.5 * (np.roll(yr, -1) - np.roll(yr, 1))
                th = np.arctan2(dy, dx)
                dth = (np.roll(th, -1) - np.roll(th, 1) + np.pi) % (2.0 * np.pi) - np.pi
                kap = np.abs(dth) / max(2.0 * ds, 1e-6)
                if float(np.max(kap)) <= max_k:
                    break
                xr = np.convolve(np.concatenate([xr[-k_pad:], xr, xr[:k_pad]]), kern, mode="valid")
                yr = np.convolve(np.concatenate([yr[-k_pad:], yr, yr[:k_pad]]), kern, mode="valid")
            else:
                dx = np.gradient(xr)
                dy = np.gradient(yr)
                th = np.arctan2(dy, dx)
                dth = np.unwrap(th)
                kap = np.abs(np.gradient(dth)) / max(ds, 1e-6)
                if float(np.max(kap)) <= max_k:
                    break
                xr = np.convolve(np.pad(xr, (k_pad, k_pad), mode="edge"), kern, mode="valid")
                yr = np.convolve(np.pad(yr, (k_pad, k_pad), mode="edge"), kern, mode="valid")
            xr, yr = _fit_box(xr, yr, expand_min=0.28 if closed else 0.0)
            xr, yr, ds = _resample_uniform(xr, yr)

        xr, yr = _fit_box(xr, yr)
        return xr, yr

    @classmethod
    def generate(cls, traj_type: str, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Generate (x, y, closed) for one of the 6 procedural trajectory families."""
        tt = traj_type.lower()
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)

        if tt == "fourier_blob":
            r0 = float(rng.uniform(0.22, 0.27))
            r = np.full(n, r0, dtype=np.float64)
            n_harm = int(rng.integers(3, 6))
            for k in range(2, n_harm + 1):
                amp = float(rng.uniform(0.015, 0.050)) / k
                ak = float(rng.uniform(-amp, amp))
                bk = float(rng.uniform(-amp, amp))
                r += ak * np.cos(k * t) + bk * np.sin(k * t)
            r = np.maximum(r, 0.11)
            xr, yr = r * np.cos(t), r * np.sin(t)
            xr, yr = cls._enforce_bounds_and_curvature(xr, yr, closed=True)
            return xr, yr, True

        if tt == "random_polygon":
            m_verts = int(rng.integers(3, 8))
            base_ang = np.linspace(0.0, 2.0 * np.pi, m_verts, endpoint=False) + float(rng.uniform(0.0, 2.0 * np.pi))
            jit = rng.uniform(-0.22 * (2.0 * np.pi / m_verts), 0.22 * (2.0 * np.pi / m_verts), size=m_verts)
            angs = np.sort(base_ang + jit)
            radii = rng.uniform(0.22, 0.34, size=m_verts)
            vx = radii * np.cos(angs)
            vy = radii * np.sin(angs)
            pts_x: list[np.ndarray] = []
            pts_y: list[np.ndarray] = []
            r_fillet = float(rng.uniform(0.08, 0.15))
            per_edge = max(12, n // m_verts)
            for i in range(m_verts):
                p_prev = np.array([vx[(i - 1) % m_verts], vy[(i - 1) % m_verts]])
                p_cur = np.array([vx[i], vy[i]])
                p_next = np.array([vx[(i + 1) % m_verts], vy[(i + 1) % m_verts]])
                e1 = p_prev - p_cur
                e2 = p_next - p_cur
                l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
                u1 = e1 / max(l1, 1e-6)
                u2 = e2 / max(l2, 1e-6)
                cos_ang = float(np.clip(np.dot(u1, u2), -0.95, 0.95))
                half_ang = 0.5 * math.acos(cos_ang)
                tan_d = r_fillet / max(math.tan(half_ang), 0.15)
                d_cut = min(tan_d, 0.42 * l1, 0.42 * l2)
                q1 = p_cur + d_cut * u1
                q2 = p_cur + d_cut * u2
                u_arc = np.linspace(0.0, 1.0, per_edge, endpoint=False)
                bx = ((1.0 - u_arc) ** 2) * q1[0] + 2.0 * (1.0 - u_arc) * u_arc * p_cur[0] + (u_arc ** 2) * q2[0]
                by = ((1.0 - u_arc) ** 2) * q1[1] + 2.0 * (1.0 - u_arc) * u_arc * p_cur[1] + (u_arc ** 2) * q2[1]
                pts_x.append(bx)
                pts_y.append(by)
            xr = np.concatenate(pts_x)[:n]
            yr = np.concatenate(pts_y)[:n]
            if len(xr) < n:
                xr = np.interp(np.linspace(0, 1, n, endpoint=False), np.linspace(0, 1, len(xr), endpoint=False), xr)
                yr = np.interp(np.linspace(0, 1, n, endpoint=False), np.linspace(0, 1, len(yr), endpoint=False), yr)
            xr, yr = cls._enforce_bounds_and_curvature(xr, yr, closed=True)
            return xr, yr, True

        if tt == "clothoid_spiral":
            rot = float(rng.uniform(0.0, 2.0 * np.pi))
            c1 = float(rng.uniform(0.25, 0.45))
            alpha = float(rng.uniform(0.22, 0.36))
            beta = float(rng.uniform(0.08, 0.18))
            phi = t + c1 * np.sin(t)
            r = 0.25 * (1.0 - alpha * np.cos(t) + beta * np.sin(2.0 * t))
            x0 = r * np.cos(phi)
            y0 = r * np.sin(phi)
            xr = x0 * math.cos(rot) - y0 * math.sin(rot)
            yr = x0 * math.sin(rot) + y0 * math.cos(rot)
            xr, yr = cls._enforce_bounds_and_curvature(xr, yr, closed=True)
            return xr, yr, True

        if tt == "chicane_slalom":
            n_bends = int(rng.integers(3, 6))
            amp = float(rng.uniform(0.075, 0.14))
            rot = float(rng.uniform(0.0, 2.0 * np.pi))
            half_n = n // 2
            x_fwd = np.linspace(-0.28, 0.28, half_n, endpoint=False)
            y_fwd = amp * np.sin(n_bends * np.pi * (x_fwd + 0.28) / 0.56)
            u_ret = np.linspace(0.0, np.pi, n - half_n, endpoint=False)
            x_ret = 0.28 * np.cos(u_ret)
            y_ret = -0.26 * np.sin(u_ret)
            x0 = np.concatenate([x_fwd, x_ret])
            y0 = np.concatenate([y_fwd, y_ret])
            xr = x0 * math.cos(rot) - y0 * math.sin(rot)
            yr = x0 * math.sin(rot) + y0 * math.cos(rot)
            xr, yr = cls._enforce_bounds_and_curvature(xr, yr, closed=True)
            return xr, yr, True

        if tt == "star_petal":
            n_petals = int(rng.integers(4, 8))
            depth = float(rng.uniform(0.18, 0.34))
            phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
            r = 0.25 * (1.0 + depth * np.cos(n_petals * t + phase0))
            xr, yr = r * np.cos(t), r * np.sin(t)
            xr, yr = cls._enforce_bounds_and_curvature(xr, yr, closed=True)
            return xr, yr, True

        if tt == "open_point_to_point":
            for _ in range(30):
                p0 = rng.uniform(-0.28, 0.28, size=2)
                p4 = rng.uniform(-0.28, 0.28, size=2)
                dist = float(np.linalg.norm(p4 - p0))
                if 0.45 <= dist <= 0.85:
                    break
            else:
                p0 = np.array([-0.26, -0.18])
                p4 = np.array([0.26, 0.20])
            chord_ang = math.atan2(float(p4[1] - p0[1]), float(p4[0] - p0[0]))
            th_a = chord_ang + float(rng.uniform(-1.2, 1.2))
            th_b = chord_ang + float(rng.uniform(-1.2, 1.2))
            d1 = float(rng.uniform(0.14, 0.24))
            d2 = float(rng.uniform(0.14, 0.24))
            p1 = np.clip(p0 + d1 * np.array([math.cos(th_a), math.sin(th_a)]), -0.33, 0.33)
            p3 = np.clip(p4 - d2 * np.array([math.cos(th_b), math.sin(th_b)]), -0.33, 0.33)
            p2 = np.clip(0.5 * (p0 + p4) + rng.uniform(-0.12, 0.12, size=2), -0.33, 0.33)
            u = np.linspace(0.0, 1.0, n, endpoint=True)
            omu = 1.0 - u
            pts = (
                (omu ** 4)[:, None] * p0
                + 4.0 * ((omu ** 3) * u)[:, None] * p1
                + 6.0 * ((omu ** 2) * (u ** 2))[:, None] * p2
                + 4.0 * (omu * (u ** 3))[:, None] * p3
                + (u ** 4)[:, None] * p4
            )
            xr, yr = cls._enforce_bounds_and_curvature(pts[:, 0], pts[:, 1], closed=False)
            return xr, yr, False

        raise ValueError(f"Unsupported procedural traj_type: {traj_type}")


class ReferenceTrajectory:
    """Arc-length resampled periodic trajectory with curvature-aware speed modulation."""

    def __init__(self, spec: TrajectorySpec, num_samples: int = 1200) -> None:
        self.spec = spec
        tt = spec.traj_type.lower()
        is_proc = tt in PROCEDURAL_TRAJECTORY_TYPES
        self.num_samples = 800 if (is_proc and num_samples == 1200) else int(num_samples)

        if is_proc:
            rng = np.random.default_rng(int(spec.traj_seed))
            raw_x, raw_y, closed_flag = ProceduralTrajectoryGenerator.generate(tt, self.num_samples, rng)
            self.closed = bool(spec.closed and closed_flag)
        else:
            raw_x, raw_y = self._sample_parametric(spec, self.num_samples)
            self.closed = bool(spec.closed)

        if spec.reverse:
            raw_x = raw_x[::-1]
            raw_y = raw_y[::-1]

        if self.closed:
            dx_seg = np.diff(raw_x, append=raw_x[0])
            dy_seg = np.diff(raw_y, append=raw_y[0])
            ds_seg = np.hypot(dx_seg, dy_seg)
            cum_s = np.concatenate(([0.0], np.cumsum(ds_seg)))
            self.total_length = float(max(cum_s[-1], 1e-4))
            s_grid = np.linspace(0.0, self.total_length, self.num_samples, endpoint=False)
            self.x = np.interp(s_grid, cum_s, np.append(raw_x, raw_x[0]))
            self.y = np.interp(s_grid, cum_s, np.append(raw_y, raw_y[0]))
            self.ds = self.total_length / self.num_samples

            dx = 0.5 * (np.roll(self.x, -1) - np.roll(self.x, 1))
            dy = 0.5 * (np.roll(self.y, -1) - np.roll(self.y, 1))
            self.theta = np.arctan2(dy, dx)
            dtheta = (np.roll(self.theta, -1) - np.roll(self.theta, 1) + np.pi) % (2.0 * np.pi) - np.pi
            self.kappa = dtheta / (2.0 * self.ds)
            dk_ds = np.abs((np.roll(self.kappa, -1) - np.roll(self.kappa, 1)) / (2.0 * self.ds))
        else:
            dx_seg = np.diff(raw_x)
            dy_seg = np.diff(raw_y)
            ds_seg = np.hypot(dx_seg, dy_seg)
            cum_s = np.concatenate(([0.0], np.cumsum(ds_seg)))
            self.total_length = float(max(cum_s[-1], 1e-4))
            s_grid = np.linspace(0.0, self.total_length, self.num_samples, endpoint=True)
            self.x = np.interp(s_grid, cum_s, raw_x)
            self.y = np.interp(s_grid, cum_s, raw_y)
            self.ds = self.total_length / max(self.num_samples - 1, 1)

            dx = np.gradient(self.x)
            dy = np.gradient(self.y)
            self.theta = np.arctan2(dy, dx)
            dtheta = np.gradient(np.unwrap(self.theta))
            self.kappa = dtheta / max(self.ds, 1e-6)
            dk_ds = np.abs(np.gradient(self.kappa) / max(self.ds, 1e-6))

        # Curvature-Aware Speed Modulation:
        #   - When |kappa| > 8.0 m^-1: v_lat = sqrt(a_lat_max / (|kappa| + eps))
        #   - Also enforce |w_ref| <= 2.1 rad/s and |dw/dt| <= 3.4 rad/s^2
        max_w_ref = 2.1
        max_w_dot = 3.4
        raw_v = np.full(self.num_samples, float(spec.v_nom), dtype=np.float64)
        abs_k = np.abs(self.kappa)

        v_lat = np.where(abs_k > 8.0, np.sqrt(spec.a_lat_max / (abs_k + 1e-4)), float(spec.v_nom))
        v_curv = np.where(abs_k > 1e-4, max_w_ref / np.maximum(abs_k, 1e-4), float(spec.v_nom))
        v_ang_acc = np.sqrt(max_w_dot / np.maximum(dk_ds, 1e-3))
        v_limit = np.maximum(0.05, np.minimum(v_lat, np.minimum(v_curv, v_ang_acc)))
        v_cap = np.minimum(raw_v, v_limit)

        kernel = np.ones(25, dtype=np.float64) / 25.0
        for _ in range(3):
            if self.closed:
                v_pad = np.concatenate([v_cap[-12:], v_cap, v_cap[:12]])
            else:
                v_pad = np.pad(v_cap, (12, 12), mode="edge")
            v_cap = np.minimum(np.convolve(v_pad, kernel, mode="valid"), v_limit)

        if not self.closed:
            # Taper v_nom linearly down to 0.02 m/s over the final 18 cm to practice goal stopping
            dist_to_goal = np.maximum(0.0, self.total_length - s_grid)
            taper = np.clip(dist_to_goal / 0.18, 0.0, 1.0)
            v_goal = 0.02 + (v_cap - 0.02) * taper
            v_cap = np.minimum(v_cap, v_goal)

        self.v = v_cap
        self.w = np.clip(self.v * self.kappa, -2.15, 2.15)

        dt_seg = self.ds / np.maximum(self.v, 0.02)
        self.t_grid = np.concatenate(([0.0], np.cumsum(dt_seg[:-1])))
        self.dt_seg = dt_seg
        self.period = float(np.sum(dt_seg))
        self.abs_kappa = np.abs(self.kappa)

        if self.closed:
            dw = np.roll(self.w, -1) - np.roll(self.w, 1)
            dt_pair = np.roll(dt_seg, -1) + dt_seg
        else:
            dw = np.gradient(self.w)
            dt_pair = dt_seg
        self.w_dot = np.clip(dw / np.maximum(dt_pair, 1e-4), -12.0, 12.0)

    @staticmethod
    def _sample_parametric(spec: TrajectorySpec, n: int) -> Tuple[np.ndarray, np.ndarray]:
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        tt = spec.traj_type.lower()

        if tt == "circle":
            xr = spec.scale_x * np.cos(t)
            yr = spec.scale_y * np.sin(t)
        elif tt == "eight":
            xr = spec.scale_x * np.sin(t)
            yr = 0.55 * spec.scale_y * np.sin(2.0 * t)
        elif tt == "rose3":
            phi = np.linspace(0.0, np.pi, n, endpoint=False)
            r = spec.scale_x * np.cos(3.0 * phi)
            xr = r * np.cos(phi)
            yr = r * np.sin(phi)
        elif tt == "butterfly":
            r_curve = 2.2 + 0.35 * np.cos(t) - 0.50 * np.cos(2.0 * t) - 0.10 * np.cos(4.0 * t)
            x_raw = np.sin(t) * r_curve
            y_raw = np.cos(t) * r_curve
            xr = x_raw * (spec.scale_x / max(float(np.max(np.abs(x_raw))), 1e-6))
            yr = y_raw * (spec.scale_y / max(float(np.max(np.abs(y_raw))), 1e-6))
        elif tt == "rounded_rect":
            # Vectorized C1 rounded rectangle with corner radius rc <= 0.09 m
            hw = max(0.18, float(spec.scale_x))
            hh = max(0.14, 0.78 * float(spec.scale_y))
            rc = min(0.09, 0.42 * min(hw, hh))
            dx_s = 2.0 * (hw - rc)
            dy_s = 2.0 * (hh - rc)
            arc_c = 0.5 * math.pi * rc
            perim = 2.0 * dx_s + 2.0 * dy_s + 4.0 * arc_c
            s = np.linspace(0.0, perim, n, endpoint=False)
            c0 = dx_s
            c1 = c0 + arc_c
            c2 = c1 + dy_s
            c3 = c2 + arc_c
            c4 = c3 + dx_s
            c5 = c4 + arc_c
            c6 = c5 + dy_s
            a1 = -0.5 * math.pi + (s - c0) / rc
            a3 = (s - c2) / rc
            a5 = 0.5 * math.pi + (s - c4) / rc
            a7 = math.pi + (s - c6) / rc
            conds = [s < c0, s < c1, s < c2, s < c3, s < c4, s < c5, s < c6]
            xr = np.select(
                conds,
                [
                    -(hw - rc) + s,
                    (hw - rc) + rc * np.cos(a1),
                    np.full(n, hw),
                    (hw - rc) + rc * np.cos(a3),
                    (hw - rc) - (s - c3),
                    -(hw - rc) + rc * np.cos(a5),
                    np.full(n, -hw),
                ],
                default=-(hw - rc) + rc * np.cos(a7),
            )
            yr = np.select(
                conds,
                [
                    np.full(n, -hh),
                    -(hh - rc) + rc * np.sin(a1),
                    -(hh - rc) + (s - c1),
                    (hh - rc) + rc * np.sin(a3),
                    np.full(n, hh),
                    (hh - rc) + rc * np.sin(a5),
                    (hh - rc) - (s - c5),
                ],
                default=-(hh - rc) + rc * np.sin(a7),
            )
        elif tt == "lissajous_2_3":
            # Unseen test curve: 2:3 Lissajous knot
            xr = spec.scale_x * np.sin(2.0 * t)
            yr = 0.90 * spec.scale_y * np.sin(3.0 * t)
        else:
            raise ValueError(f"Unsupported traj_type: {spec.traj_type}")

        max_extent = max(float(np.max(np.abs(xr + spec.center_x))), float(np.max(np.abs(yr + spec.center_y))))
        if max_extent > 0.38:
            shrink = 0.38 / max_extent
            xr = xr * shrink
            yr = yr * shrink

        return xr + spec.center_x, yr + spec.center_y

    def _interp_state(self, t_sec: float) -> Tuple[int, int, float]:
        if self.closed:
            t_phase = (t_sec + self.spec.phase_offset * self.period) % self.period
        else:
            t_phase = min(max(float(t_sec), 0.0), self.period)
        i0 = int(np.searchsorted(self.t_grid, t_phase, side="right")) - 1
        if i0 < 0:
            i0 = 0
        elif i0 >= self.num_samples:
            i0 = self.num_samples - 1
        i1 = ((i0 + 1) % self.num_samples) if self.closed else min(i0 + 1, self.num_samples - 1)
        denom = float(self.dt_seg[i0])
        alpha = (t_phase - float(self.t_grid[i0])) / denom if denom > 1e-12 else 0.0
        if alpha < 0.0:
            alpha = 0.0
        elif alpha > 1.0:
            alpha = 1.0
        return i0, i1, alpha

    def query_curvature_window(self, t_points: np.ndarray, weights: np.ndarray) -> float:
        """Vectorized max weighted |kappa| over lookahead timestamps."""
        if self.closed:
            t_phases = (t_points + self.spec.phase_offset * self.period) % self.period
        else:
            t_phases = np.clip(t_points, 0.0, self.period)
        idx = np.searchsorted(self.t_grid, t_phases, side="right") - 1
        np.clip(idx, 0, self.num_samples - 1, out=idx)
        return float(np.max(weights * self.abs_kappa[idx]))

    def query(self, t_sec: float) -> Tuple[float, float, float, float, float]:
        """Return (x_ref, y_ref, theta_ref, v_ref, w_ref) at time t_sec."""
        i0, i1, alpha = self._interp_state(t_sec)
        x = float((1.0 - alpha) * self.x[i0] + alpha * self.x[i1])
        y = float((1.0 - alpha) * self.y[i0] + alpha * self.y[i1])
        dth = wrap_angle(float(self.theta[i1] - self.theta[i0]))
        th = wrap_angle(float(self.theta[i0]) + alpha * dth)
        v = float((1.0 - alpha) * self.v[i0] + alpha * self.v[i1])
        w = float((1.0 - alpha) * self.w[i0] + alpha * self.w[i1])
        return x, y, th, v, w

    def query_differential(self, t_sec: float) -> Tuple[float, float]:
        """Return (kappa_ref [1/m], w_dot_ref [rad/s^2]) at time t_sec."""
        i0, i1, alpha = self._interp_state(t_sec)
        return float((self.kappa[i0] * (1.0 - alpha)) + (self.kappa[i1] * alpha)), float((self.w_dot[i0] * (1.0 - alpha)) + (self.w_dot[i1] * alpha))

    def query_at_s(self, s_m: float) -> Tuple[float, float, float, float, float, float, float]:
        """Return (x_ref, y_ref, theta_ref, v_ref, w_ref, kappa_ref, t_sec_s) at arc-length s_m."""
        if self.closed:
            s_wrap = s_m % self.total_length
            idx_f = s_wrap / self.ds
            i0 = int(idx_f) % self.num_samples
            i1 = (i0 + 1) % self.num_samples
        else:
            s_wrap = min(max(float(s_m), 0.0), self.total_length)
            idx_f = s_wrap / self.ds
            i0 = min(int(idx_f), self.num_samples - 1)
            i1 = min(i0 + 1, self.num_samples - 1)
        alpha = idx_f - int(idx_f)

        x = float((1.0 - alpha) * self.x[i0] + alpha * self.x[i1])
        y = float((1.0 - alpha) * self.y[i0] + alpha * self.y[i1])
        dth = wrap_angle(float(self.theta[i1] - self.theta[i0]))
        th = wrap_angle(float(self.theta[i0]) + alpha * dth)
        v = float((1.0 - alpha) * self.v[i0] + alpha * self.v[i1])
        w = float((1.0 - alpha) * self.w[i0] + alpha * self.w[i1])
        kap = float((1.0 - alpha) * self.kappa[i0] + alpha * self.kappa[i1])

        t_phase = float((1.0 - alpha) * self.t_grid[i0] + alpha * self.t_grid[i1])
        if self.closed:
            t_clock = (t_phase - self.spec.phase_offset * self.period) % self.period
        else:
            t_clock = t_phase
        return x, y, th, v, w, kap, t_clock

    def project_spatial(
        self,
        x: float,
        y: float,
        t_hint: float | None = None,
        s_prev: float | None = None,
        allow_global_fallback: bool = True,
        s_window_back: float = 0.05,
        s_window_fwd: float = 0.18,
    ) -> Tuple[float, float, float, float, float, float, float, float]:
        """Windowed geometric projection s* = argmin_s ||p - p_ref(s)||.

        When s_prev is provided, searches strictly in [s_prev - s_window_back, s_prev + s_window_fwd]
        (wrapped around total_length when closed) to eliminate phase jumps across opposite arcs.
        Falls back to global search only when allow_global_fallback=True and distance > 0.25 m.
        Returns (s_star, t_star, x_ref, y_ref, theta_ref, v_ref, w_ref, kappa_ref).
        """
        n = self.num_samples
        if s_prev is not None:
            i_back = max(1, int(math.ceil(max(0.01, float(s_window_back)) / self.ds)))
            i_fwd = max(2, int(math.ceil(max(0.01, float(s_window_fwd)) / self.ds)))
            if self.closed:
                i_center = int(round((s_prev % self.total_length) / self.ds)) % n
                offsets = np.arange(-i_back, i_fwd + 1)
                idxs = (i_center + offsets) % n
            else:
                s_cl = min(max(float(s_prev), 0.0), self.total_length)
                i_center = min(max(int(round(s_cl / self.ds)), 0), n - 1)
                lo = max(0, i_center - i_back)
                hi = min(n - 1, i_center + i_fwd)
                idxs = np.arange(lo, hi + 1)
            dx = self.x[idxs] - x
            dy = self.y[idxs] - y
            d2 = dx * dx + dy * dy
            best_j = int(np.argmin(d2))
            if (not allow_global_fallback) or (float(d2[best_j]) <= 0.25 * 0.25):
                i_best = int(idxs[best_j])
            else:
                dx_g = self.x - x
                dy_g = self.y - y
                i_best = int(np.argmin(dx_g * dx_g + dy_g * dy_g))
        elif t_hint is not None:
            i_center, _, _ = self._interp_state(t_hint)
            offsets = np.arange(-140, 141)
            idxs = ((i_center + offsets) % n) if self.closed else np.clip(i_center + offsets, 0, n - 1)
            dx = self.x[idxs] - x
            dy = self.y[idxs] - y
            d2 = dx * dx + dy * dy
            best_j = int(np.argmin(d2))
            if float(d2[best_j]) <= 0.04:  # <= 20 cm from local curve window
                i_best = int(idxs[best_j])
            else:
                dx_g = self.x - x
                dy_g = self.y - y
                i_best = int(np.argmin(dx_g * dx_g + dy_g * dy_g))
        else:
            dx_g = self.x - x
            dy_g = self.y - y
            i_best = int(np.argmin(dx_g * dx_g + dy_g * dy_g))

        # Sub-grid continuous segment refinement around i_best
        i_prev = ((i_best - 1) % n) if self.closed else max(0, i_best - 1)
        i_next = ((i_best + 1) % n) if self.closed else min(n - 1, i_best + 1)
        best_s = i_best * self.ds
        best_d2 = (float(self.x[i_best]) - x) ** 2 + (float(self.y[i_best]) - y) ** 2

        segs = ((i_prev, i_best, (i_best - 1) * self.ds), (i_best, i_next, i_best * self.ds))
        for a_idx, b_idx, base_s in segs:
            if a_idx == b_idx:
                continue
            ax, ay = float(self.x[a_idx]), float(self.y[a_idx])
            vx_seg = float(self.x[b_idx]) - ax
            vy_seg = float(self.y[b_idx]) - ay
            seg2 = vx_seg * vx_seg + vy_seg * vy_seg
            if seg2 > 1e-12:
                u = ((x - ax) * vx_seg + (y - ay) * vy_seg) / seg2
                if u < 0.0:
                    u = 0.0
                elif u > 1.0:
                    u = 1.0
                px = ax + u * vx_seg
                py = ay + u * vy_seg
                d2_c = (px - x) ** 2 + (py - y) ** 2
                if d2_c < best_d2:
                    best_d2 = d2_c
                    cand_s = base_s + u * self.ds
                    best_s = (cand_s % self.total_length) if self.closed else min(max(cand_s, 0.0), self.total_length)

        xr, yr, thr, vr, wr, kap, t_star = self.query_at_s(best_s)
        return best_s, t_star, xr, yr, thr, vr, wr, kap

    def query_spatial_lookahead_body(
        self,
        s_star: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        ds_offsets: np.ndarray,
    ) -> np.ndarray:
        """Vectorized 3-point spatial lookahead in body frame: (dx_body, dy_body) scaled / 0.25."""
        if self.closed:
            s_pts = (s_star + ds_offsets) % self.total_length
            idx0 = (s_pts / self.ds).astype(np.int64) % self.num_samples
            idx1 = (idx0 + 1) % self.num_samples
        else:
            s_pts = np.clip(s_star + ds_offsets, 0.0, self.total_length)
            idx0 = np.clip((s_pts / self.ds).astype(np.int64), 0, self.num_samples - 1)
            idx1 = np.clip(idx0 + 1, 0, self.num_samples - 1)
        alpha = (s_pts / self.ds) - np.floor(s_pts / self.ds)

        lx = (1.0 - alpha) * self.x[idx0] + alpha * self.x[idx1] - x_obs
        ly = (1.0 - alpha) * self.y[idx0] + alpha * self.y[idx1] - y_obs
        c = math.cos(theta_obs)
        s = math.sin(theta_obs)
        out = np.empty(len(ds_offsets) * 2, dtype=np.float32)
        out[0::2] = (c * lx + s * ly) / 0.25
        out[1::2] = (-s * lx + c * ly) / 0.25
        return out

    def query_spatial_kappa_max(self, s_star: float, ds_offsets: np.ndarray) -> float:
        """Return max |kappa| across current s* and spatial lookahead offsets ds_offsets."""
        s_all = np.empty(len(ds_offsets) + 1, dtype=np.float64)
        if self.closed:
            s_all[0] = s_star % self.total_length
            s_all[1:] = (s_star + ds_offsets) % self.total_length
            idx = (s_all / self.ds).astype(np.int64) % self.num_samples
        else:
            s_all[0] = min(max(float(s_star), 0.0), self.total_length)
            s_all[1:] = np.clip(s_star + ds_offsets, 0.0, self.total_length)
            idx = np.clip((s_all / self.ds).astype(np.int64), 0, self.num_samples - 1)
        return float(np.max(self.abs_kappa[idx]))
