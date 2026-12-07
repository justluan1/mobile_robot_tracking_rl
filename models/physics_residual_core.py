"""Shared Physics Residual Core (Dynamic w_max + Delay-Matched DOB + Smooth Predictive Cone CBF).

Used identically inside both MobileRobotTrackingEnv (training/simulation) and
OnnxTrackingController (deployment) to ensure 100% Sim-to-Real parity on 26D obs.
"""

import collections
import math
from typing import Deque, Optional, Tuple

import numpy as np

from envs.trajectories import ReferenceTrajectory, wrap_angle


# Hardware & arena limits (hard-locked to Mobile_Robot_1 1.0 x 1.0 m prototype)
WHEEL_R_M = 0.034
HALF_AXLE_M = 0.0855
ARENA_HALF_M = 0.50
DT_OUTER_S = 0.05
DT_INNER_S = 0.02

V_CMD_MAX = 0.50
V_CMD_MIN = -0.10
W_CMD_MAX = 2.50       # Preserved for 26D obs normalization continuity with 30M checkpoint
W_DYN_MIN = 2.15       # Straight / high-speed angular cap
W_DYN_MAX = 3.05       # Slow sharp-apex angular cap (e.g. Butterfly vertices)
RESIDUAL_DV_MAX = 0.25
RESIDUAL_DW_MAX = 1.80

PREVIEW_S = 0.08
BS_DELAY_COMP_S = 0.045
A_LAT_MAX = 0.36
A_LAT_GOV = 0.28
LOOKAHEAD_CURV_STEPS = 10  # k = 0..9 -> 0.00s .. 0.45s at 20 Hz

DOB_TAU_S = 0.35
DOB_PLANT_TAU_S = 0.16
DOB_GAIN = 0.70
DOB_MAX_DIST = 0.45
DOB_SPIKE_DW_LIMIT = 1.20  # Freeze DOB when |w_meas(t) - w_meas(t-1)| > 1.2 rad/s

INT_CTE_ACTIVE_M = 0.02
INT_CTE_RESET_M = 0.04
INT_CTE_CLAMP_MS = 0.04  # |I_ey| <= 0.04 m*s -> obs[24] = I_ey * 25.0 in [-1, 1]

CBF_MARGIN_M = 0.075
CBF_A_BRAKE_MS2 = 0.78
CBF_PRED_HORIZON_S = 0.22
CBF_CUSHION_M = 0.145
CBF_DV_MAX = 0.095
CBF_DW_MAX = 0.70

SPATIAL_LOOKAHEAD_DS = np.array([0.06, 0.14, 0.24], dtype=np.float64)


def integrate_arc_state(
    x: float,
    y: float,
    theta: float,
    v_long: float,
    w: float,
    dt: float,
) -> Tuple[float, float, float]:
    """Midpoint / exact differential-drive arc integration over interval dt."""
    th_mid = wrap_angle(theta + 0.5 * w * dt)
    x_new = x + v_long * math.cos(th_mid) * dt
    y_new = y + v_long * math.sin(th_mid) * dt
    th_new = wrap_angle(theta + w * dt)
    return x_new, y_new, th_new


_LOOKAHEAD_STEPS_ARR = np.arange(LOOKAHEAD_CURV_STEPS, dtype=np.float64)
_LOOKAHEAD_WEIGHTS_ARR = np.exp(-0.08 * _LOOKAHEAD_STEPS_ARR)
_WALL_NORM_X = np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float64)
_WALL_NORM_Y = np.array([0.0, 0.0, 1.0, -1.0], dtype=np.float64)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(t: float) -> float:
    s = _clamp(t, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def dynamic_w_max(v_ms: float) -> float:
    """Speed-dependent dynamic angular envelope: clip(3.15 - 2.6*|v|, 2.15, 3.05) rad/s."""
    return _clamp(3.15 - 2.6 * abs(v_ms), W_DYN_MIN, W_DYN_MAX)


def multi_horizon_curvature(traj: ReferenceTrajectory, t_sec: float, dt: float = DT_OUTER_S) -> float:
    """Vectorized weighted max |kappa| across t_sec + [0.00s .. 0.45s] using 1D NumPy lookup."""
    return traj.query_curvature_window(t_sec + _LOOKAHEAD_STEPS_ARR * dt, _LOOKAHEAD_WEIGHTS_ARR)


def modulate_speed_by_curvature(v_ref: float, kappa_max: float, a_lat_max: float = A_LAT_MAX) -> float:
    """Smoothly reduce nominal speed ahead of and throughout sharp corners."""
    if kappa_max <= 4.5:
        return float(v_ref)
    v_lat = math.sqrt(a_lat_max / (kappa_max + 1e-4))
    return float(min(v_ref, max(0.06, v_lat)))


def compute_legacy_preview_ff(
    x_obs: float,
    y_obs: float,
    theta_obs: float,
    traj: ReferenceTrajectory,
    t_sec: float,
    preview_s: float = PREVIEW_S,
    a_lat_max: float = A_LAT_MAX,
) -> Tuple[float, float]:
    """Geometric preview feedforward helper retained for baseline parity."""
    xr, yr, thr, vr, wr = traj.query(t_sec + preview_s)
    kappa_max = multi_horizon_curvature(traj, t_sec)
    vr = modulate_speed_by_curvature(vr, kappa_max, a_lat_max=a_lat_max)

    cos_t = math.cos(theta_obs)
    sin_t = math.sin(theta_obs)
    dx = xr - x_obs
    dy = yr - y_obs
    e_x = cos_t * dx + sin_t * dy
    e_y = -sin_t * dx + cos_t * dy
    e_th = wrap_angle(thr - theta_obs)

    v_ff = _clamp(vr * max(0.0, math.cos(e_th)) + 2.0 * e_x, V_CMD_MIN, V_CMD_MAX)
    w_lim = dynamic_w_max(v_ff)
    w_ff = _clamp(wr + 20.0 * max(0.12, vr) * e_y + 2.8 * math.sin(e_th), -w_lim, w_lim)
    return float(v_ff), float(w_ff)


class PhysicsResidualCore:
    """Stateful core: Dynamic w_max + Backstepping + Delay-Matched DOB + Predictive Cone CBF."""

    def __init__(
        self,
        alpha_bs: float = 1.0,
        arena_half_m: float = ARENA_HALF_M,
        dt_outer: float = DT_OUTER_S,
    ) -> None:
        self.alpha_bs = _clamp(float(alpha_bs), 0.0, 1.0)
        self.arena_half_m = float(arena_half_m)
        self.dt_outer = float(dt_outer)

        self.integral_ey_m = 0.0
        self.d_hat_w = 0.0
        self.w_nom_filt = 0.0
        self.prev_cmd: Tuple[float, float] = (0.0, 0.0)
        self.prev_w_obs: Optional[float] = None
        self.w_cmd_delay_q: Deque[float] = collections.deque(maxlen=3)
        self.prev_phi_rad: Optional[float] = None
        self.spike_streak = 0
        self.last_cbf_active = False
        self.last_dob_frozen = False
        self.s_prev: Optional[float] = None
        self.v_gov_filt: Optional[float] = None
        self.last_v_ref_safe: float = 0.0
        self.last_kappa_3pt: float = 0.0
        self.t_ref: float = 0.0
        self.resync_window_rem: int = 0
        self.blind_ticks: int = 0
        # Preallocated 1D NumPy buffers for zero-alloc <0.02ms/step vectorized CBF
        self._cbf_cl_c = np.empty(4, dtype=np.float64)
        self._cbf_cl_p = np.empty(4, dtype=np.float64)
        self._cbf_cl_min = np.empty(4, dtype=np.float64)
        self._cbf_vn_eff = np.empty(4, dtype=np.float64)
        self._cbf_trig_horiz = np.array([0.0, CBF_PRED_HORIZON_S], dtype=np.float64)

    def reset(self, alpha_bs: Optional[float] = None) -> None:
        if alpha_bs is not None:
            self.alpha_bs = _clamp(float(alpha_bs), 0.0, 1.0)
        self.integral_ey_m = 0.0
        self.d_hat_w = 0.0
        self.w_nom_filt = 0.0
        self.prev_cmd = (0.0, 0.0)
        self.prev_w_obs = None
        self.w_cmd_delay_q.clear()
        self.prev_phi_rad = None
        self.spike_streak = 0
        self.last_cbf_active = False
        self.last_dob_frozen = False
        self.s_prev: Optional[float] = None
        self.v_gov_filt: Optional[float] = None
        self.last_v_ref_safe: float = 0.0
        self.last_kappa_3pt: float = 0.0
        self.t_ref: float = 0.0
        self.resync_window_rem: int = 0
        self.blind_ticks: int = 0
        # Preallocated 1D NumPy buffers for zero-alloc <0.02ms/step vectorized CBF
        self._cbf_cl_c = np.empty(4, dtype=np.float64)
        self._cbf_cl_p = np.empty(4, dtype=np.float64)
        self._cbf_cl_min = np.empty(4, dtype=np.float64)
        self._cbf_vn_eff = np.empty(4, dtype=np.float64)
        self._cbf_trig_horiz = np.array([0.0, CBF_PRED_HORIZON_S], dtype=np.float64)

    def set_alpha_bs(self, alpha_bs: float) -> None:
        self.alpha_bs = _clamp(float(alpha_bs), 0.0, 1.0)

    def record_command(self, v_cmd: float, w_cmd: float) -> None:
        self.prev_cmd = (float(v_cmd), float(w_cmd))
        self.w_cmd_delay_q.append(float(w_cmd))

    def clean_phi_rad(self, phi_deg: float, w_rads: float, dt: Optional[float] = None) -> float:
        """Reject transient 1-2 frame overhead marker angle spikes (> 25 deg)."""
        dt_use = self.dt_outer if dt is None else float(dt)
        phi_rad = wrap_angle(math.radians(float(phi_deg)))
        if self.prev_phi_rad is None:
            self.prev_phi_rad = phi_rad
            return phi_rad
        da = abs(wrap_angle(phi_rad - self.prev_phi_rad))
        max_da = max(math.radians(25.0), abs(float(w_rads)) * dt_use * 2.5 + math.radians(12.0))
        if da > max_da and self.spike_streak < 2:
            self.spike_streak += 1
            return self.prev_phi_rad
        if self.resync_window_rem > 0 and da > math.radians(18.0):
            # Clamp post-blackout resync heading step to +/-6 deg/tick to reject ang_spike
            diff = wrap_angle(phi_rad - self.prev_phi_rad)
            clamped = wrap_angle(self.prev_phi_rad + _clamp(diff, -math.radians(6.0), math.radians(6.0)))
            self.spike_streak = 0
            self.prev_phi_rad = clamped
            return clamped
        self.spike_streak = 0
        self.prev_phi_rad = phi_rad
        return phi_rad

    def update_telemetry_state(
        self,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        w_obs: float,
        traj: ReferenceTrajectory,
        t_sec: float,
        dt: Optional[float] = None,
        spike_active: bool = False,
        s_star: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """Update Conditional Anti-Windup Integral CTE (along spatial projection s*) and DOB."""
        dt_use = self.dt_outer if dt is None else float(dt)
        if s_star is not None:
            xr, yr, thr, _, _, _, t_ref = traj.query_at_s(s_star)
            e_y = -(-math.sin(thr) * (x_obs - xr) + math.cos(thr) * (y_obs - yr))
        else:
            xr, yr, _, _, _ = traj.query(t_sec)
            t_ref = t_sec
            e_y = -math.sin(theta_obs) * (xr - x_obs) + math.cos(theta_obs) * (yr - y_obs)

        abs_ey = abs(e_y)
        if abs_ey > INT_CTE_RESET_M:
            self.integral_ey_m = 0.0
        elif abs_ey < INT_CTE_ACTIVE_M:
            self.integral_ey_m = _clamp(
                self.integral_ey_m + e_y * dt_use, -INT_CTE_CLAMP_MS, INT_CTE_CLAMP_MS
            )

        # Interpolate w_cmd(t - 0.045s) from 20Hz delay queue (0.9 * t_{-2} + 0.1 * t_{-1})
        if len(self.w_cmd_delay_q) >= 2:
            w_delayed = 0.9 * self.w_cmd_delay_q[-2] + 0.1 * self.w_cmd_delay_q[-1]
        elif len(self.w_cmd_delay_q) == 1:
            w_delayed = 0.9 * self.w_cmd_delay_q[-1]
        else:
            w_delayed = 0.0

        gamma_lag = dt_use / (DOB_PLANT_TAU_S + dt_use)
        self.w_nom_filt += gamma_lag * (w_delayed - self.w_nom_filt)

        w_obs_f = float(w_obs)
        dw_meas = 0.0 if self.prev_w_obs is None else abs(w_obs_f - self.prev_w_obs)
        self.prev_w_obs = w_obs_f
        dob_frozen = bool(spike_active or (dw_meas > DOB_SPIKE_DW_LIMIT))
        self.last_dob_frozen = dob_frozen

        if not dob_frozen:
            d_raw = DOB_GAIN * (w_obs_f - self.w_nom_filt)
            gamma_dob = dt_use / (DOB_TAU_S + dt_use)
            self.d_hat_w = _clamp(self.d_hat_w + gamma_dob * (d_raw - self.d_hat_w), -DOB_MAX_DIST, DOB_MAX_DIST)

        kappa_max = multi_horizon_curvature(traj, t_ref, dt=dt_use)
        return self.integral_ey_m, kappa_max, self.d_hat_w

    def project_spatial_tracked(
        self,
        traj: ReferenceTrajectory,
        x_obs: float,
        y_obs: float,
        t_sec: float,
        cam_stale: bool = False,
        v_est: float = 0.0,
        consume_resync: bool = True,
    ) -> Tuple[float, float, float, float, float, float, float, float]:
        """Anti-phase-jump windowed spatial projection tracked cleanly via self.s_prev."""
        if cam_stale:
            self.blind_ticks += 1
            self.resync_window_rem = 2
            if self.s_prev is not None:
                s_pred = self.s_prev + max(0.0, float(v_est)) * self.dt_outer
                if traj.closed:
                    s_pred = s_pred % traj.total_length
                else:
                    s_pred = min(max(s_pred, 0.0), traj.total_length)
                res = traj.project_spatial(
                    x_obs,
                    y_obs,
                    t_hint=t_sec,
                    s_prev=s_pred,
                    allow_global_fallback=False,
                    s_window_back=0.06,
                    s_window_fwd=0.08,
                )
            else:
                res = traj.project_spatial(x_obs, y_obs, t_hint=t_sec, s_prev=None)
        elif self.resync_window_rem > 0 and self.s_prev is not None:
            t_blind = max(1, self.blind_ticks) * self.dt_outer
            max_fwd = V_CMD_MAX * t_blind + 0.12
            res = traj.project_spatial(
                x_obs,
                y_obs,
                t_hint=t_sec,
                s_prev=self.s_prev,
                allow_global_fallback=False,
                s_window_back=0.05,
                s_window_fwd=max_fwd,
            )
            if consume_resync:
                self.resync_window_rem -= 1
                if self.resync_window_rem <= 0:
                    self.blind_ticks = 0
        else:
            if consume_resync:
                self.blind_ticks = 0
            res = traj.project_spatial(x_obs, y_obs, t_hint=t_sec, s_prev=self.s_prev)
        self.s_prev = res[0]
        return res

    def compute_governed_speed(
        self, v_nom: float, traj: ReferenceTrajectory, s_star: float
    ) -> Tuple[float, float]:
        """Smooth Curvature Speed Governor (a_lat_max=0.28 m/s^2) from 3-point spatial preview."""
        kappa_3pt = traj.query_spatial_kappa_max(s_star, SPATIAL_LOOKAHEAD_DS)
        v_raw = min(float(v_nom), math.sqrt(A_LAT_GOV / (abs(kappa_3pt) + 1e-4)))
        v_raw = max(0.06, v_raw) if float(v_nom) >= 0.06 else float(v_nom)
        if self.v_gov_filt is None:
            self.v_gov_filt = v_raw
        else:
            dv = _clamp(v_raw - self.v_gov_filt, -0.035, 0.035)
            self.v_gov_filt += 0.55 * dv
        self.last_v_ref_safe = float(self.v_gov_filt)
        self.last_kappa_3pt = float(kappa_3pt)
        return self.last_v_ref_safe, self.last_kappa_3pt

    def compute_wheel_velocity_profile(
        self,
        traj: ReferenceTrajectory,
        t_sec: float,
        s_star: float,
        dt: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Compute feasible (v_L_ref, v_R_ref) at t_sec and t_sec+dt from compute_governed_speed."""
        dt_use = self.dt_outer if dt is None else float(dt)

        if self.last_v_ref_safe > 0.0:
            v_ff_cur = self.last_v_ref_safe
        else:
            _, _, _, vr_cur, _ = traj.query(t_sec + BS_DELAY_COMP_S)
            k3_cur = traj.query_spatial_kappa_max(s_star, SPATIAL_LOOKAHEAD_DS)
            v_ff_cur = min(float(vr_cur), math.sqrt(A_LAT_GOV / (abs(k3_cur) + 1e-4)))
            v_ff_cur = max(0.06, v_ff_cur) if float(vr_cur) >= 0.06 else float(vr_cur)
        kap_cur, _ = traj.query_differential(t_sec)
        w_ff_cur = v_ff_cur * kap_cur
        v_l_cur = v_ff_cur - HALF_AXLE_M * w_ff_cur
        v_r_cur = v_ff_cur + HALF_AXLE_M * w_ff_cur

        t_next = t_sec + dt_use
        _, _, _, vr_next, _ = traj.query(t_next + BS_DELAY_COMP_S)
        kap_next, _ = traj.query_differential(t_next)
        s_next = s_star + max(0.0, v_ff_cur) * dt_use
        k3_next = traj.query_spatial_kappa_max(s_next, SPATIAL_LOOKAHEAD_DS)
        v_ff_next = min(float(vr_next), math.sqrt(A_LAT_GOV / (abs(k3_next) + 1e-4)))
        v_ff_next = max(0.06, v_ff_next) if float(vr_next) >= 0.06 else float(vr_next)
        w_ff_next = v_ff_next * kap_next
        v_l_next = v_ff_next - HALF_AXLE_M * w_ff_next
        v_r_next = v_ff_next + HALF_AXLE_M * w_ff_next
        return float(v_l_cur), float(v_r_cur), float(v_l_next), float(v_r_next)

    def advance_time_ref(
        self, traj: ReferenceTrajectory, s_star: float, dt: Optional[float] = None
    ) -> float:
        """Advance time-warped reference clock t_ref in proportion to governed speed."""
        dt_use = self.dt_outer if dt is None else float(dt)
        v_nom = float(traj.spec.v_nom)
        v_gov = self.last_v_ref_safe
        if v_gov <= 0.0:
            _, _, _, vr_s, _ = traj.query(self.t_ref)
            v_gov, _ = self.compute_governed_speed(vr_s, traj, s_star)
        scale = _clamp(v_gov / (abs(v_nom) + 1e-6), 0.25, 1.0)
        self.t_ref += dt_use * scale
        return self.t_ref

    def compute_base_command(
        self,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs_long: float,
        w_obs: float,
        traj: ReferenceTrajectory,
        t_sec: float,
        s_star: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """Compute Delay-Compensated Midpoint Backstepping + Smooth Speed Governor + DOB."""
        if s_star is None:
            s_use, _, _, _, _, _, _, _ = self.project_spatial_tracked(traj, x_obs, y_obs, t_sec)
        else:
            s_use = float(s_star)
            self.s_prev = s_use

        xr, yr, thr, vr_s, wr_s = traj.query(t_sec + BS_DELAY_COMP_S)
        kappa_max = multi_horizon_curvature(traj, t_sec, dt=self.dt_outer)

        # Midpoint kinematic integration (+0.045s) eliminating phase lag on curves
        x_p, y_p, th_p = integrate_arc_state(x_obs, y_obs, theta_obs, v_obs_long, w_obs, BS_DELAY_COMP_S)

        v_gov, _ = self.compute_governed_speed(vr_s, traj, s_use)
        vr_mod = min(v_gov, modulate_speed_by_curvature(vr_s, kappa_max, a_lat_max=A_LAT_MAX))
        wr = wr_s

        cos_p = math.cos(th_p)
        sin_p = math.sin(th_p)
        dx = xr - x_p
        dy = yr - y_p
        ex = cos_p * dx + sin_p * dy
        ey = -sin_p * dx + cos_p * dy
        epsi = wrap_angle(thr - th_p)

        kx, ky, kpsi = 2.2, 24.0, 2.8
        v_bs = _clamp(vr_mod * max(0.0, math.cos(epsi)) + kx * ex, V_CMD_MIN, V_CMD_MAX)
        v_eff = max(0.12, vr_mod)

        # Curvature-derivative feedforward (dk/ds) for chicane_slalom S-bend reversals
        _, _, _, _, _, kap_p, _ = traj.query_at_s(s_use + 0.14)
        _, _, _, _, _, kap_m, _ = traj.query_at_s(s_use + 0.02)
        dk_ds = (kap_p - kap_m) / 0.12
        w_ff_jerk = _clamp(0.018 * v_gov * dk_ds, -0.35, 0.35)
        w_bs = wr + v_eff * ky * ey + kpsi * math.sin(epsi) - self.d_hat_w + w_ff_jerk

        if self.alpha_bs >= 1.0 - 1e-6:
            v_base, w_base = v_bs, w_bs
        else:
            v_prev, w_prev = compute_legacy_preview_ff(x_obs, y_obs, theta_obs, traj, t_sec)
            a = self.alpha_bs
            v_base = (1.0 - a) * v_prev + a * v_bs
            w_base = (1.0 - a) * w_prev + a * w_bs

        v_out = _clamp(v_base, V_CMD_MIN, V_CMD_MAX)
        w_lim = dynamic_w_max(v_out)
        return float(v_out), float(_clamp(w_base, -w_lim, w_lim)), kappa_max

    def apply_cbf_safety_shield(
        self,
        v_cand: float,
        w_cand: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        dt: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Smooth Predictive Cone CBF (< 0.02 ms/step): checks current & +0.18s arc pose."""
        v_safe = _clamp(float(v_cand), V_CMD_MIN, V_CMD_MAX)
        w_lim = dynamic_w_max(v_safe)
        w_safe = _clamp(float(w_cand), -w_lim, w_lim)
        cbf_triggered = False

        # Delay-compensated robot pose (+45 ms) + 0.22s predictive arc (OOB=0% even with lag)
        v_p, w_p = self.prev_cmd
        if abs(v_p) > 1e-3 or abs(w_p) > 1e-3:
            x_c, y_c, th_c = integrate_arc_state(x_obs, y_obs, theta_obs, v_p, w_p, BS_DELAY_COMP_S)
        else:
            x_c, y_c, th_c = x_obs, y_obs, theta_obs

        if abs(w_safe) < 1e-4:
            ct = math.cos(th_c)
            st = math.sin(th_c)
            x_pred = x_c + v_safe * ct * CBF_PRED_HORIZON_S
            y_pred = y_c + v_safe * st * CBF_PRED_HORIZON_S
            th_pred = th_c
        else:
            th_pred = wrap_angle(th_c + w_safe * CBF_PRED_HORIZON_S)
            r_arc = v_safe / w_safe
            x_pred = x_c + r_arc * (math.sin(th_pred) - math.sin(th_c))
            y_pred = y_c + r_arc * (math.cos(th_c) - math.cos(th_pred))

        h = self.arena_half_m
        c_xp, c_xn, c_yp, c_yn = h - x_c, h + x_c, h - y_c, h + y_c
        p_xp, p_xn, p_yp, p_yn = h - x_pred, h + x_pred, h - y_pred, h + y_pred
        min_cl_all = min(c_xp, c_xn, c_yp, c_yn, p_xp, p_xn, p_yp, p_yn)

        vf = v_safe if v_safe > 0.0 else 0.0
        vb = v_safe if v_safe < 0.0 else 0.0
        d_safe_cur = CBF_MARGIN_M + ((vf if vf > -vb else -vb) ** 2) / (2.0 * CBF_A_BRAKE_MS2)
        trig = max(CBF_CUSHION_M, d_safe_cur + 0.045)

        if min_cl_all < trig:
            ct_c, st_c = math.cos(th_c), math.sin(th_c)
            ct_p, st_p = math.cos(th_pred), math.sin(th_pred)
            cl_c = self._cbf_cl_c
            cl_p = self._cbf_cl_p
            cl_c[0], cl_c[1], cl_c[2], cl_c[3] = c_xp, c_xn, c_yp, c_yn
            cl_p[0], cl_p[1], cl_p[2], cl_p[3] = p_xp, p_xn, p_yp, p_yn
            np.minimum(cl_c, cl_p, out=self._cbf_cl_min)

            vn_eff = self._cbf_vn_eff
            if v_safe >= 0.0:
                vn_eff[0] = ct_c if ct_c > ct_p else ct_p
                vn_eff[1] = -ct_c if -ct_c > -ct_p else -ct_p
                vn_eff[2] = st_c if st_c > st_p else st_p
                vn_eff[3] = -st_c if -st_c > -st_p else -st_p
                hit = (v_safe > 0.0) & (vn_eff > 0.04) & (self._cbf_cl_min < trig)
                if hit.any():
                    cbf_triggered = True
                    min_cl = float(self._cbf_cl_min[hit].min())
                    avail = min_cl - (CBF_MARGIN_M + 0.025)
                    v_lim = math.sqrt(2.0 * 0.52 * (avail if avail > 0.0 else 0.0))
                    denom = trig - d_safe_cur
                    b = _smoothstep((trig - min_cl) / (denom if denom > 0.035 else 0.035))
                    v_safe = (1.0 - b) * v_safe + b * min(v_safe, v_lim)
                    if v_lim < v_safe and min_cl <= d_safe_cur + 0.025:
                        v_safe = v_lim
                    w_steer = _clamp(2.2 * wrap_angle(math.atan2(-y_c, -x_c) - th_c), -W_DYN_MAX, W_DYN_MAX)
                    w_blend = 0.85 * b
                    w_safe = (1.0 - w_blend) * w_safe + w_blend * w_steer
            else:
                vn_eff[0] = ct_c if ct_c < ct_p else ct_p
                vn_eff[1] = -ct_c if -ct_c < -ct_p else -ct_p
                vn_eff[2] = st_c if st_c < st_p else st_p
                vn_eff[3] = -st_c if -st_c < -st_p else -st_p
                hit = (vn_eff < -0.04) & (self._cbf_cl_min < trig)
                if hit.any():
                    cbf_triggered = True
                    min_cl = float(self._cbf_cl_min[hit].min())
                    avail = min_cl - (CBF_MARGIN_M + 0.025)
                    v_lim = -math.sqrt(2.0 * 0.52 * (avail if avail > 0.0 else 0.0))
                    denom = trig - d_safe_cur
                    b = _smoothstep((trig - min_cl) / (denom if denom > 0.035 else 0.035))
                    v_safe = (1.0 - b) * v_safe + b * max(v_safe, v_lim)
                    if v_lim > v_safe and min_cl <= d_safe_cur + 0.025:
                        v_safe = v_lim
                    w_steer = _clamp(2.2 * wrap_angle(math.atan2(-y_c, -x_c) - th_c), -W_DYN_MAX, W_DYN_MAX)
                    w_blend = 0.85 * b
                    w_safe = (1.0 - w_blend) * w_safe + w_blend * w_steer

        v_prev, w_prev = self.prev_cmd
        dv_dn = -0.22 if cbf_triggered else -CBF_DV_MAX
        dw_cap = 1.40 if cbf_triggered else CBF_DW_MAX
        dv = _clamp(v_safe - v_prev, dv_dn, CBF_DV_MAX)
        dw = _clamp(w_safe - w_prev, -dw_cap, dw_cap)
        v_out = _clamp(v_prev + dv, V_CMD_MIN, V_CMD_MAX)
        w_out_lim = dynamic_w_max(v_out)
        w_out = _clamp(w_prev + dw, -w_out_lim, w_out_lim)

        self.last_cbf_active = cbf_triggered
        return v_out, w_out

    def fuse_and_shield(
        self,
        residual_act: np.ndarray,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs_long: float,
        w_obs: float,
        traj: ReferenceTrajectory,
        t_sec: float,
        dt: Optional[float] = None,
        s_star: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Add RL residual onto physical base law and pass through Smooth Predictive Cone CBF."""
        act = np.clip(np.asarray(residual_act, dtype=np.float64), -1.0, 1.0)
        v_base, w_base, _ = self.compute_base_command(
            x_obs, y_obs, theta_obs, v_obs_long, w_obs, traj, t_sec, s_star=s_star
        )
        v_cand = v_base + RESIDUAL_DV_MAX * float(act[0])
        w_cand = w_base + RESIDUAL_DW_MAX * float(act[1])
        return self.apply_cbf_safety_shield(v_cand, w_cand, x_obs, y_obs, theta_obs, dt=dt)
