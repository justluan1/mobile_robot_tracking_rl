"""Gymnasium environment for sub-centimeter Visual Servoing tracking on Mobile_Robot_1.

Incorporates hardware & overhead camera imperfections audited from Mobile_Robot_1:
  - Asymmetric Left/Right wheel gains (+/-8%) and independent deadzones.
  - Battery voltage sag factor BATT_SAG in [0.85, 1.00].
  - Closed-loop latency jitter [0.025, 0.065] s (predict_lead + Serial/RF latency).
  - 30 Hz camera frame drops (2%-5%), +/-2.0-2.5 deg angle noise, and transient 1-2 frame
    marker angle spikes (e.g. ANG_SPIKE observed in camera/traceback) passed through
    camera_core.py's AdaptiveKalman6D with dp outlier gating.
  - RF/Serial packet drops (3%-8%) holding previous 20 Hz command for an extra 50 ms.
  - Curvature-Aware Speed Modulation at |kappa_ref| > 8.0 m^-1.
"""

import collections
import math
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from envs.trajectories import (
    PROCEDURAL_TRAJECTORY_TYPES,
    ReferenceTrajectory,
    TRAJECTORY_TYPES,
    UNSEEN_TRAJECTORY_TYPES,
    TrajectorySpec,
    wrap_angle,
)
from models.physics_residual_core import (
    ARENA_HALF_M,
    HALF_AXLE_M,
    PREVIEW_S,
    RESIDUAL_DV_MAX,
    RESIDUAL_DW_MAX,
    SPATIAL_LOOKAHEAD_DS,
    V_CMD_MAX,
    W_CMD_MAX,
    WHEEL_R_M,
    PhysicsResidualCore,
    compute_legacy_preview_ff,
    dynamic_w_max,
    integrate_arc_state,
    multi_horizon_curvature,
)

LOOKAHEAD_OFFSETS_S = (0.15, 0.30, 0.50)


def compute_preview_feedforward(
    x_obs: float,
    y_obs: float,
    theta_obs: float,
    traj: ReferenceTrajectory,
    t_sec: float,
    preview_s: float = PREVIEW_S,
    a_lat_max: float = 0.36,
) -> Tuple[float, float]:
    """Compute curvature-aware geometric preview feedforward (v_ff [m/s], w_ff [rad/s])."""
    return compute_legacy_preview_ff(
        x_obs, y_obs, theta_obs, traj, t_sec, preview_s=preview_s, a_lat_max=a_lat_max
    )


def build_legacy_18_observation(
    x_obs: float,
    y_obs: float,
    theta_obs: float,
    vx_obs: float,
    vy_obs: float,
    w_obs: float,
    traj: ReferenceTrajectory,
    t_sec: float,
    prev_cmd_vw: Tuple[float, float],
    arena_half_size_m: float = 0.50,
    v_cmd_max: float = 0.50,
    w_cmd_max: float = 3.0,
) -> np.ndarray:
    """Original 18-dim observation builder preserved for evaluating 2.5M legacy baseline."""
    xr, yr, thr, vr, wr = traj.query(t_sec)
    cos_t = math.cos(theta_obs)
    sin_t = math.sin(theta_obs)

    dx = xr - x_obs
    dy = yr - y_obs
    e_x = cos_t * dx + sin_t * dy
    e_y = -sin_t * dx + cos_t * dy
    e_theta = wrap_angle(thr - theta_obs)
    v_obs_long = cos_t * vx_obs + sin_t * vy_obs

    look_feats = []
    for dt_ahead in LOOKAHEAD_OFFSETS_S:
        lx, ly, _, _, _ = traj.query(t_sec + dt_ahead)
        ldx = lx - x_obs
        ldy = ly - y_obs
        look_feats.extend(((cos_t * ldx + sin_t * ldy) / 0.30, (-sin_t * ldx + cos_t * ldy) / 0.30))

    boundary_margin = min(arena_half_size_m - abs(x_obs), arena_half_size_m - abs(y_obs)) / arena_half_size_m

    return np.array(
        [
            e_x / 0.25,
            e_y / 0.25,
            math.sin(e_theta),
            math.cos(e_theta),
            v_obs_long / v_cmd_max,
            w_obs / w_cmd_max,
            vr / v_cmd_max,
            wr / w_cmd_max,
            (wr - w_obs) / w_cmd_max,
            prev_cmd_vw[0] / v_cmd_max,
            prev_cmd_vw[1] / w_cmd_max,
            *look_feats,
            float(np.clip(boundary_margin, -0.2, 1.0)),
        ],
        dtype=np.float32,
    )


def build_tracking_observation(
    x_obs: float,
    y_obs: float,
    theta_obs: float,
    vx_obs: float,
    vy_obs: float,
    w_obs: float,
    traj: ReferenceTrajectory,
    t_sec: float,
    prev_cmd_vw: Tuple[float, float],
    arena_half_size_m: float = 0.50,
    v_cmd_max: float = 0.50,
    w_cmd_max: float = 3.0,
) -> np.ndarray:
    """Construct 24-dim observation vector (dims 0..17 legacy + 6 differential preview dims)."""
    base_18 = build_legacy_18_observation(
        x_obs, y_obs, theta_obs, vx_obs, vy_obs, w_obs,
        traj, t_sec, prev_cmd_vw, arena_half_size_m, v_cmd_max, w_cmd_max,
    )
    _, _, th_10, _, _ = traj.query(t_sec + 0.10)
    _, _, th_20, _, _ = traj.query(t_sec + 0.20)
    _, _, th_35, _, _ = traj.query(t_sec + 0.35)
    dth_10 = wrap_angle(th_10 - theta_obs)
    dth_20 = wrap_angle(th_20 - theta_obs)
    dth_35 = wrap_angle(th_35 - theta_obs)
    kappa_ref, w_dot_ref = traj.query_differential(t_sec + 0.08)

    extra_6 = np.array(
        [
            math.cos(dth_10),
            math.sin(dth_10),
            math.cos(dth_20),
            math.sin(dth_35),
            float(np.clip(kappa_ref / 25.0, -3.0, 3.0)),
            float(np.clip(w_dot_ref / 10.0, -2.0, 2.0)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([base_18, extra_6], axis=0)


def build_tracking_26_observation(
    x_obs: float,
    y_obs: float,
    theta_obs: float,
    vx_obs: float,
    vy_obs: float,
    w_obs: float,
    traj: ReferenceTrajectory,
    t_sec: float,
    prev_cmd_vw: Tuple[float, float],
    integral_ey_m: float,
    kappa_max: float,
    arena_half_size_m: float = ARENA_HALF_M,
    v_cmd_max: float = V_CMD_MAX,
    w_cmd_max: float = W_CMD_MAX,
) -> np.ndarray:
    """Construct 26-dim observation vector (24D + Anti-Windup Integral CTE + Multi-Horizon kappa_max)."""
    base_24 = build_tracking_observation(
        x_obs, y_obs, theta_obs, vx_obs, vy_obs, w_obs,
        traj, t_sec, prev_cmd_vw, arena_half_size_m, v_cmd_max, w_cmd_max,
    )
    extra_2 = np.array(
        [
            float(np.clip(integral_ey_m * 25.0, -1.0, 1.0)),
            float(np.clip(kappa_max / 25.0, 0.0, 3.0)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([base_24, extra_2], axis=0)


def build_tracking_32_actor_obs(
    x_obs: float,
    y_obs: float,
    theta_obs: float,
    vx_obs: float,
    vy_obs: float,
    w_obs: float,
    traj: ReferenceTrajectory,
    t_sec: float,
    prev_cmd_vw: Tuple[float, float],
    integral_ey_m: float,
    kappa_max: float,
    s_star: Optional[float] = None,
    t_star: Optional[float] = None,
    arena_half_size_m: float = ARENA_HALF_M,
    v_cmd_max: float = V_CMD_MAX,
    w_cmd_max: float = W_CMD_MAX,
) -> np.ndarray:
    """Construct 32-dim Omega Actor observation (dims 0..24 t_sec parity + 3 spatial body lookaheads + kappa_max)."""
    if s_star is None or t_star is None:
        s_star, t_star, _, _, _, _, _, _ = traj.project_spatial(x_obs, y_obs, t_hint=t_sec)

    base_24 = build_tracking_observation(
        x_obs, y_obs, theta_obs, vx_obs, vy_obs, w_obs,
        traj, t_sec, prev_cmd_vw, arena_half_size_m, v_cmd_max, w_cmd_max,
    )
    int_feat = np.array([float(np.clip(integral_ey_m * 25.0, -1.0, 1.0))], dtype=np.float32)
    look_6 = traj.query_spatial_lookahead_body(s_star, x_obs, y_obs, theta_obs, SPATIAL_LOOKAHEAD_DS)
    kap_feat = np.array([float(np.clip(kappa_max / 25.0, 0.0, 3.0))], dtype=np.float32)
    return np.concatenate([base_24, int_feat, look_6, kap_feat], axis=0)


def build_tracking_38_actor_obs(
    x_obs: float,
    y_obs: float,
    theta_obs: float,
    vx_obs: float,
    vy_obs: float,
    w_obs: float,
    traj: ReferenceTrajectory,
    t_sec: float,
    prev_cmd_vw: Tuple[float, float],
    integral_ey_m: float,
    kappa_max: float,
    wheel_vw_4: Tuple[float, float, float, float],
    s_star: Optional[float] = None,
    t_star: Optional[float] = None,
    arena_half_size_m: float = ARENA_HALF_M,
    v_cmd_max: float = V_CMD_MAX,
    w_cmd_max: float = W_CMD_MAX,
) -> np.ndarray:
    """Construct 38-dim Actor observation: 32D Omega + 6D Wheel-Velocity Feedforward & errors."""
    obs_32 = build_tracking_32_actor_obs(
        x_obs=x_obs,
        y_obs=y_obs,
        theta_obs=theta_obs,
        vx_obs=vx_obs,
        vy_obs=vy_obs,
        w_obs=w_obs,
        traj=traj,
        t_sec=t_sec,
        prev_cmd_vw=prev_cmd_vw,
        integral_ey_m=integral_ey_m,
        kappa_max=kappa_max,
        s_star=s_star,
        t_star=t_star,
        arena_half_size_m=arena_half_size_m,
        v_cmd_max=v_cmd_max,
        w_cmd_max=w_cmd_max,
    )
    v_obs_long = math.cos(theta_obs) * vx_obs + math.sin(theta_obs) * vy_obs
    v_l_est = v_obs_long - 0.0855 * w_obs
    v_r_est = v_obs_long + 0.0855 * w_obs
    vl_c, vr_c, vl_n, vr_n = wheel_vw_4
    wheel_6 = np.array(
        [
            float(np.clip(vl_c / v_cmd_max, -1.5, 1.5)),
            float(np.clip(vr_c / v_cmd_max, -1.5, 1.5)),
            float(np.clip(vl_n / v_cmd_max, -1.5, 1.5)),
            float(np.clip(vr_n / v_cmd_max, -1.5, 1.5)),
            float(np.clip((v_l_est - vl_c) / v_cmd_max, -2.0, 2.0)),
            float(np.clip((v_r_est - vr_c) / v_cmd_max, -2.0, 2.0)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([obs_32, wheel_6], axis=0)


class _DiscreteWheelPlant:
    """Discrete 50 Hz wheel PID + 2nd-order DC motor transfer function from init_robot_params.m."""

    def __init__(self, kp: float, ki: float, kd: float, n_filt: float, num0: float, den0: np.ndarray) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.n_filt = n_filt
        self.num0 = float(num0)
        self.den0 = np.asarray(den0, dtype=np.float64)
        self.roots0 = np.roots(self.den0)
        self.num = np.array([self.num0], dtype=np.float64)
        self.den = self.den0.copy()
        self.deadzone_pwm = 0.0
        self.k_inert = 1.0
        self.pwm_max = 1023.0
        self.reset()

    def configure(self, k_inert: float, motor_gain: float, deadzone_pwm: float) -> None:
        scaled_roots = np.power(self.roots0, 1.0 / max(k_inert, 0.5))
        den = np.real(np.poly(scaled_roots))
        dc0 = self.num0 / float(np.sum(self.den0))
        num_val = dc0 * motor_gain / max(k_inert, 0.5) * float(np.sum(den))
        self.den = den
        self.num = np.array([num_val], dtype=np.float64)
        self.deadzone_pwm = float(deadzone_pwm)
        self.k_inert = float(max(k_inert, 0.5))

    def reset(self) -> None:
        self.integral = 0.0
        self.d_state = 0.0
        self._prev_err = 0.0
        self.u_prev1 = 0.0
        self.u_prev2 = 0.0
        self.y_prev1 = 0.0
        self.y_prev2 = 0.0

    def step_50hz(self, v_ref_cms: float, dt: float = 0.02) -> float:
        y_cur = self.y_prev1
        err = v_ref_cms - y_cur
        gain_scale = 1.0 + 0.75 * max(0.0, self.k_inert - 1.0)
        kp_eff = self.kp * gain_scale
        ki_eff = self.ki * gain_scale
        kd_eff = self.kd * gain_scale

        self.integral += err * dt
        i_max = self.pwm_max / max(ki_eff, 1e-3)
        self.integral = float(np.clip(self.integral, -i_max, i_max))

        alpha_d = min(1.0, self.n_filt * dt)
        raw_deriv = (err - self._prev_err) / dt
        self._prev_err = err
        self.d_state += alpha_d * (kd_eff * raw_deriv - self.d_state)

        pwm = float(np.clip(kp_eff * err + ki_eff * self.integral + self.d_state, -self.pwm_max, self.pwm_max))
        if abs(pwm) <= self.deadzone_pwm:
            u_eff = 0.0
        elif pwm > 0.0:
            u_eff = pwm - self.deadzone_pwm
        else:
            u_eff = pwm + self.deadzone_pwm

        y_next = (
            self.num[0] * u_eff
            - self.den[1] * self.y_prev1
            - self.den[2] * self.y_prev2
        )
        self.u_prev2 = self.u_prev1
        self.u_prev1 = u_eff
        self.y_prev2 = self.y_prev1
        self.y_prev1 = float(np.clip(y_next, -80.0, 80.0))
        return self.y_prev1


class MobileRobotTrackingEnv(gym.Env):
    """26-dim Safe Physics-Residual Visual-Servoing RL env matched to Mobile_Robot_1."""

    metadata = {"render_modes": []}

    WHEEL_R = WHEEL_R_M
    HALF_AXLE = HALF_AXLE_M
    ARENA_HALF = ARENA_HALF_M
    V_CMD_MAX = V_CMD_MAX
    W_CMD_MAX = W_CMD_MAX
    WHEEL_SPEED_MAX = 0.60
    V_ACCEL_MAX = 1.20
    W_ACCEL_MAX = 8.0
    EMA_ALPHA_V = 0.45
    EMA_ALPHA_W = 0.45

    RESIDUAL_DV_MAX = RESIDUAL_DV_MAX
    RESIDUAL_DW_MAX = RESIDUAL_DW_MAX
    PREVIEW_S = PREVIEW_S

    def __init__(
        self,
        max_episode_steps: int = 400,
        dt_outer: float = 0.05,
        dt_substep: float = 0.01,
        cam_delay_range_s: Tuple[float, float] = (0.025, 0.065),
        cam_fps: float = 30.0,
        v_nom_range: Tuple[float, float] = (0.14, 0.36),
        traj_weights: Optional[Sequence[float]] = None,
        slip_depth_range: Tuple[float, float] = (0.0, 0.12),
        load_kg_range: Tuple[float, float] = (0.0, 0.8),
        motor_deadzone_range: Tuple[float, float] = (0.0, 8.0),
        asym_gain_range: Tuple[float, float] = (-0.08, 0.08),
        batt_factor_range: Tuple[float, float] = (0.85, 1.00),
        rf_drop_range: Tuple[float, float] = (0.03, 0.08),
        cam_drop_range: Tuple[float, float] = (0.02, 0.05),
        ang_spike_prob: float = 0.015,
        cam_noise_pos_m: float = 0.004,
        cam_noise_ang_rad: float = math.radians(2.0),
        cam_blackout_prob: float = 0.0,
        cam_blackout_dur_range_s: Tuple[float, float] = (0.20, 0.35),
        lat_slip_coeff_range: Tuple[float, float] = (0.0, 0.05),
        motor_lag_range_s: Tuple[float, float] = (0.04, 0.10),
        recovery_prob: float = 0.12,
        alpha_bs: float = 1.0,
        enable_cbf: bool = True,
        reward_weights: Optional[Dict[str, float]] = None,
        fixed_scenario: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.max_episode_steps = int(max_episode_steps)
        self.dt_outer = float(dt_outer)
        self.dt_substep = float(dt_substep)
        self.substeps = int(round(self.dt_outer / self.dt_substep))
        self.cam_delay_range_s = cam_delay_range_s
        self.cam_period = 1.0 / float(cam_fps)

        self.v_nom_range = v_nom_range
        if traj_weights is None:
            raw_w = [0.20, 0.15, 0.10, 0.35, 0.15, 0.05]
        else:
            raw_w = list(traj_weights)
        if len(raw_w) == 11:
            self._traj_pool = TRAJECTORY_TYPES + ("rounded_rect",) + PROCEDURAL_TRAJECTORY_TYPES
        elif len(raw_w) == 6:
            self._traj_pool = TRAJECTORY_TYPES + UNSEEN_TRAJECTORY_TYPES
        elif len(raw_w) == 5:
            self._traj_pool = TRAJECTORY_TYPES + ("rounded_rect",)
        else:
            self._traj_pool = TRAJECTORY_TYPES
        self.traj_probs = np.asarray(raw_w, dtype=np.float64)
        self.traj_probs = self.traj_probs / np.sum(self.traj_probs)
        self.slip_depth_range = slip_depth_range
        self.load_kg_range = load_kg_range
        self.motor_deadzone_range = motor_deadzone_range
        self.asym_gain_range = asym_gain_range
        self.batt_factor_range = batt_factor_range
        self.rf_drop_range = rf_drop_range
        self.cam_drop_range = cam_drop_range
        self.ang_spike_prob = float(ang_spike_prob)
        self.cam_noise_pos_m = float(cam_noise_pos_m)
        self.cam_noise_ang_rad = float(cam_noise_ang_rad)
        self.cam_blackout_prob = float(cam_blackout_prob)
        self.cam_blackout_dur_range_s = cam_blackout_dur_range_s
        self.lat_slip_coeff_range = lat_slip_coeff_range
        self.motor_lag_range_s = motor_lag_range_s
        self.recovery_prob = float(recovery_prob)
        self.enable_cbf = bool(enable_cbf)
        self.fixed_scenario = fixed_scenario

        self.core = PhysicsResidualCore(alpha_bs=alpha_bs, arena_half_m=self.ARENA_HALF, dt_outer=self.dt_outer)

        rw = dict(
            w_macro=1.5,
            w_meso=2.6,
            w_micro=5.5,
            w_prec_pos=3.8,
            w_prec_head=1.4,
            w_cte=3.8,
            w_theta=1.5,
            w_smooth=0.85,
            w_jerk=0.55,
            w_bulge=1.0,
            w_peak_cte=12.0,
            fine_smooth_boost=1.2,
            fine_thresh_m=0.015,
        )
        if reward_weights:
            rw.update(reward_weights)
        self.rw = rw
        self._lambda_bulge = float(self.rw.get("w_bulge", 1.0))
        self._lambda_du = 1.0
        self._ep_peak_ec_m = 0.0

        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(52,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self._right_motor = _DiscreteWheelPlant(
            kp=16.822, ki=42.609, kd=1.360, n_filt=26.788,
            num0=0.001374, den0=np.array([1.0, -1.858, 0.8631]),
        )
        self._left_motor = _DiscreteWheelPlant(
            kp=21.091, ki=43.548, kd=2.160, n_filt=26.788,
            num0=0.002036, den0=np.array([1.0, -1.827, 0.8344]),
        )

        self.traj: Optional[ReferenceTrajectory] = None
        self._t_sec = 0.0
        self._step_count = 0
        self._x = 0.0
        self._y = 0.0
        self._theta = 0.0
        self._v_true = 0.0
        self._w_true = 0.0
        self._vr_cms = 0.0
        self._vl_cms = 0.0
        self._vr_sp_cms = 0.0
        self._vl_sp_cms = 0.0
        self._filt_v = 0.0
        self._filt_w = 0.0
        self._held_vw = np.zeros(2, dtype=np.float64)
        self._prev_cmd = np.zeros(2, dtype=np.float64)
        self._prev2_cmd = np.zeros(2, dtype=np.float64)
        self._inner_acc = 0.0
        self._last_cam_t = -1.0

        self._slip_depth = 0.0
        self._geom_wheel_r = 0.0
        self._geom_wheel_l = 0.0
        self._geom_axle = 0.0
        self._cam_p_drop = 0.03
        self._rf_p_drop = 0.04
        self._cam_delay_steps = 4
        self._ang_spike_rem = 0
        self._ang_spike_val = 0.0
        self._akf_outliers = 0
        self._ep_cam_noise_ang = self.cam_noise_ang_rad
        self._last_step_spiked = False
        self._cam_blackout_rem_s = 0.0
        self._ep_cam_blackout_prob = self.cam_blackout_prob
        self._lat_slip_coeff = 0.0
        self._motor_lag_s = 0.04
        self._vr_sp_lag_cms = 0.0
        self._vl_sp_lag_cms = 0.0
        self._forced_blackout_steps: set[int] = set()
        self._forced_blackout_dur_s = 0.25
        self._missed_cam_frames = 0
        self._resync_ticks_rem = 0
        self._ep_asym_r = 0.0
        self._ep_asym_l = 0.0
        self._ep_batt_factor = 1.0

        self._delay_buf: Deque[Tuple[float, float, float]] = collections.deque(maxlen=12)
        self._akf_x = 0.0
        self._akf_y = 0.0
        self._akf_th = 0.0
        self._akf_vx = 0.0
        self._akf_vy = 0.0
        self._akf_w = 0.0
        self._akf_Px = np.diag([10.0, 10.0])
        self._akf_Py = np.diag([10.0, 10.0])
        self._akf_Pa = np.diag([10.0, 10.0])

    def set_alpha_bs(self, alpha_bs: float) -> None:
        self.core.set_alpha_bs(alpha_bs)

    def set_lagrange_multipliers(self, lambda_bulge: float, lambda_du: float) -> None:
        self._lambda_bulge = float(np.clip(lambda_bulge, 0.2, 8.0))
        self._lambda_du = float(np.clip(lambda_du, 0.3, 6.0))

    def reset_scenario(self, scenario: Dict[str, Any], seed: int, ang_spike_prob: float = 0.015) -> np.ndarray:
        """Reconfigure fixed_scenario & spike rate cleanly for parallel vectorized eval."""
        self.fixed_scenario = dict(scenario)
        self.ang_spike_prob = float(ang_spike_prob)
        obs, _ = self.reset(seed=seed)
        return obs

    def _sample_scenario(self, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sc = dict(self.fixed_scenario or {})
        if options:
            sc.update(options)

        traj_type = sc.get("traj_type", str(self._rng.choice(self._traj_pool, p=self.traj_probs)))
        traj_seed = int(sc.get("traj_seed", int(self._rng.integers(0, 2**31 - 1))))
        is_open = traj_type.lower() == "open_point_to_point"
        closed = bool(sc.get("closed", not is_open))
        max_sc = 0.32 if traj_type == "rounded_rect" else 0.31
        max_ctr = 0.0 if traj_type.lower() in PROCEDURAL_TRAJECTORY_TYPES else (0.015 if traj_type == "rounded_rect" else 0.03)
        scale_x = float(sc.get("scale_x", self._rng.uniform(0.22, max_sc)))
        scale_y = float(sc.get("scale_y", scale_x if traj_type in ("circle", "rose3") else self._rng.uniform(0.22, max_sc)))
        center_x = float(sc.get("center_x", 0.0 if max_ctr == 0.0 else self._rng.uniform(-max_ctr, max_ctr)))
        center_y = float(sc.get("center_y", 0.0 if max_ctr == 0.0 else self._rng.uniform(-max_ctr, max_ctr)))
        v_nom = float(sc.get("v_nom", self._rng.uniform(*self.v_nom_range)))
        reverse = bool(sc.get("reverse", bool(self._rng.integers(0, 2))))
        phase_offset = 0.0 if not closed else float(sc.get("phase_offset", self._rng.uniform(0.0, 1.0)))

        load_kg = float(sc.get("load_kg", self._rng.uniform(*self.load_kg_range)))
        load_shift = float(sc.get("load_shift", self._rng.uniform(-0.10, 0.10)))
        batt_factor = float(sc.get("batt_factor", self._rng.uniform(*self.batt_factor_range)))
        asym_r = float(sc.get("asym_gain_r", self._rng.uniform(*self.asym_gain_range)))
        asym_l = float(sc.get("asym_gain_l", self._rng.uniform(*self.asym_gain_range)))
        dz_r = float(sc.get("deadzone_pwm_r", sc.get("deadzone_pwm", self._rng.uniform(*self.motor_deadzone_range))))
        dz_l = float(sc.get("deadzone_pwm_l", sc.get("deadzone_pwm", self._rng.uniform(*self.motor_deadzone_range))))

        slip_depth = float(sc.get("slip_depth", self._rng.uniform(*self.slip_depth_range)))
        lat_slip_coeff = float(sc.get("lat_slip_coeff", self._rng.uniform(*self.lat_slip_coeff_range)))
        motor_lag_s = float(sc.get("motor_lag_s", self._rng.uniform(*self.motor_lag_range_s)))
        cam_delay_s = float(sc.get("cam_delay_s", self._rng.uniform(*self.cam_delay_range_s)))
        cam_p_drop = float(sc.get("cam_p_drop", self._rng.uniform(*self.cam_drop_range)))
        rf_p_drop = float(sc.get("rf_p_drop", self._rng.uniform(*self.rf_drop_range)))
        cam_noise_ang = float(sc.get("cam_noise_ang_rad", self.cam_noise_ang_rad))
        cam_blackout_prob = float(sc.get("cam_blackout_prob", self.cam_blackout_prob))
        forced_blackout_steps = sc.get("forced_blackout_steps", ())
        forced_blackout_dur_s = float(sc.get("forced_blackout_dur_s", 0.25))

        if "init_pos_err_m" in sc and "init_ang_err_rad" in sc:
            init_pos_err = float(sc["init_pos_err_m"])
            init_ang_err = float(sc["init_ang_err_rad"])
        elif float(self._rng.random()) < self.recovery_prob:
            init_pos_err = float(self._rng.uniform(0.05, 0.13))
            init_ang_err = float(math.radians(self._rng.uniform(18.0, 50.0)))
        else:
            init_pos_err = float(self._rng.uniform(0.0, 0.025))
            init_ang_err = float(math.radians(self._rng.uniform(0.0, 12.0)))

        return {
            "traj_type": traj_type,
            "scale_x": scale_x,
            "scale_y": scale_y,
            "center_x": center_x,
            "center_y": center_y,
            "v_nom": v_nom,
            "reverse": reverse,
            "phase_offset": phase_offset,
            "closed": closed,
            "traj_seed": traj_seed,
            "load_kg": load_kg,
            "load_shift": load_shift,
            "batt_factor": batt_factor,
            "asym_gain_r": asym_r,
            "asym_gain_l": asym_l,
            "deadzone_pwm_r": dz_r,
            "deadzone_pwm_l": dz_l,
            "slip_depth": slip_depth,
            "lat_slip_coeff": lat_slip_coeff,
            "motor_lag_s": motor_lag_s,
            "cam_delay_s": cam_delay_s,
            "cam_p_drop": cam_p_drop,
            "rf_p_drop": rf_p_drop,
            "cam_noise_ang_rad": cam_noise_ang,
            "cam_blackout_prob": cam_blackout_prob,
            "forced_blackout_steps": forced_blackout_steps,
            "forced_blackout_dur_s": forced_blackout_dur_s,
            "init_pos_err_m": init_pos_err,
            "init_ang_err_rad": init_ang_err,
        }

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        sc = self._sample_scenario(options)
        self.traj = ReferenceTrajectory(
            TrajectorySpec(
                traj_type=sc["traj_type"],
                scale_x=sc["scale_x"],
                scale_y=sc["scale_y"],
                center_x=sc["center_x"],
                center_y=sc["center_y"],
                v_nom=sc["v_nom"],
                reverse=sc["reverse"],
                phase_offset=sc["phase_offset"],
                closed=sc["closed"],
                traj_seed=sc["traj_seed"],
            )
        )

        load_ratio = sc["load_kg"] / 1.0
        k_inert_r = 1.0 + load_ratio * (1.0 + sc["load_shift"])
        k_inert_l = 1.0 + load_ratio * (1.0 - sc["load_shift"])
        gain_r = sc["batt_factor"] * (1.0 + sc["asym_gain_r"])
        gain_l = sc["batt_factor"] * (1.0 + sc["asym_gain_l"])
        self._right_motor.reset()
        self._left_motor.reset()
        self._right_motor.configure(k_inert_r, gain_r, sc["deadzone_pwm_r"])
        self._left_motor.configure(k_inert_l, gain_l, sc["deadzone_pwm_l"])

        self._slip_depth = sc["slip_depth"]
        self._lat_slip_coeff = sc["lat_slip_coeff"]
        self._motor_lag_s = sc["motor_lag_s"]
        self._ep_asym_r = sc["asym_gain_r"]
        self._ep_asym_l = sc["asym_gain_l"]
        self._ep_batt_factor = sc["batt_factor"]
        self._cam_delay_steps = max(1, int(round(sc["cam_delay_s"] / self.dt_substep)))
        self._cam_p_drop = sc["cam_p_drop"]
        self._rf_p_drop = sc["rf_p_drop"]
        self._ep_cam_noise_ang = sc["cam_noise_ang_rad"]
        self._ep_cam_blackout_prob = sc["cam_blackout_prob"]
        self._forced_blackout_steps = set(int(s) for s in sc["forced_blackout_steps"])
        self._forced_blackout_dur_s = sc["forced_blackout_dur_s"]
        self._cam_blackout_rem_s = 0.0
        self._missed_cam_frames = 0
        self._resync_ticks_rem = 0
        self._ep_peak_ec_m = 0.0
        self._vr_sp_lag_cms = 0.0
        self._vl_sp_lag_cms = 0.0
        self._geom_wheel_r = float(self._rng.uniform(-0.02, 0.02))
        self._geom_wheel_l = float(self._rng.uniform(-0.02, 0.02))
        self._geom_axle = float(self._rng.uniform(-0.015, 0.015))
        self._ang_spike_rem = 0
        self._ang_spike_val = 0.0
        self._akf_outliers = 0

        self._t_sec = 0.0
        self._step_count = 0
        self._inner_acc = 0.0
        self._last_cam_t = -1.0

        x0, y0, th0, _, _ = self.traj.query(0.0)
        ang_off = float(self._rng.uniform(0.0, 2.0 * math.pi))
        r_off = float(sc["init_pos_err_m"])
        self._x = float(np.clip(x0 + r_off * math.cos(ang_off), -0.44, 0.44))
        self._y = float(np.clip(y0 + r_off * math.sin(ang_off), -0.44, 0.44))
        self._theta = wrap_angle(th0 + float(self._rng.choice([-1.0, 1.0])) * sc["init_ang_err_rad"])

        self._v_true = 0.0
        self._w_true = 0.0
        self._vr_cms = 0.0
        self._vl_cms = 0.0
        self._vr_sp_cms = 0.0
        self._vl_sp_cms = 0.0
        self._filt_v = 0.0
        self._filt_w = 0.0
        self._held_vw[:] = 0.0
        self._prev_cmd[:] = 0.0
        self._prev2_cmd[:] = 0.0

        buf_len = max(8, self._cam_delay_steps + 3)
        self._delay_buf = collections.deque(maxlen=buf_len)
        for _ in range(buf_len):
            self._delay_buf.append((self._x, self._y, self._theta))

        self._akf_x = self._x
        self._akf_y = self._y
        self._akf_th = self._theta
        self._akf_vx = 0.0
        self._akf_vy = 0.0
        self._akf_w = 0.0
        self._akf_Px = np.diag([10.0, 10.0])
        self._akf_Py = np.diag([10.0, 10.0])
        self._akf_Pa = np.diag([10.0, 10.0])
        self._last_step_spiked = False
        self._s_prev_true: Optional[float] = None
        self.core.reset()

        obs = self.get_observation()
        info = self._build_info(0.0, 0.0, 0.0, 0.0, 0.0)
        return obs, info

    @staticmethod
    def _kf_predict(pos: float, vel: float, P: np.ndarray, dt: float, q_p: float, q_v: float, is_angle: bool = False) -> Tuple[float, float, np.ndarray]:
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = np.array([[q_p * dt, 0.0], [0.0, q_v * dt]], dtype=np.float64)
        state_pred = F @ np.array([pos, vel], dtype=np.float64)
        P_pred = F @ P @ F.T + Q
        if is_angle:
            state_pred[0] = ((state_pred[0] + 180.0) % 360.0) - 180.0
        return float(state_pred[0]), float(state_pred[1]), P_pred

    @staticmethod
    def _kf_correct(pos: float, vel: float, P: np.ndarray, meas: float, r_eff: float, is_angle: bool = False) -> Tuple[float, float, np.ndarray]:
        innov = ((meas - pos + 180.0) % 360.0) - 180.0 if is_angle else (meas - pos)
        k_gain = P[:, 0] / (P[0, 0] + r_eff)
        state_new = np.array([pos, vel], dtype=np.float64) + k_gain * innov
        if is_angle:
            state_new[0] = ((state_new[0] + 180.0) % 360.0) - 180.0
        P_new = (np.eye(2) - np.outer(k_gain, np.array([1.0, 0.0]))) @ P
        return float(state_new[0]), float(state_new[1]), P_new

    def _update_camera_and_akf(self, dt: float) -> None:
        """Simulate 30 Hz camera + Arc-Length Kalman dead-reckoning + dynamic resync gate."""
        self._delay_buf.append((self._x, self._y, self._theta))
        jitter = int(self._rng.choice([-1, 0, 0, 0, 1]))
        delay_idx = int(np.clip(len(self._delay_buf) - 1 - (self._cam_delay_steps + jitter), 0, len(self._delay_buf) - 1))
        delayed_x, delayed_y, delayed_th = self._delay_buf[delay_idx]

        if self._missed_cam_frames > 0:
            # Arc-Length Kalman dead-reckoning during blind burst (replaces straight tangent extrusion)
            v_akf_long = math.cos(self._akf_th) * self._akf_vx + math.sin(self._akf_th) * self._akf_vy
            v_use = 0.65 * v_akf_long + 0.35 * float(self._prev_cmd[0])
            w_use = 0.45 * self._akf_w + 0.55 * (float(self._prev_cmd[1]) - self.core.d_hat_w)
            x_arc, y_arc, th_arc = integrate_arc_state(self._akf_x, self._akf_y, self._akf_th, v_use, w_use, dt)
            x_cm = x_arc * 100.0
            y_cm = y_arc * 100.0
            a_deg = math.degrees(th_arc)
            vx_cms = v_use * 100.0 * math.cos(th_arc)
            vy_cms = v_use * 100.0 * math.sin(th_arc)
            w_degs = math.degrees(w_use)
            self._akf_Px[0, 0] = min(200.0, self._akf_Px[0, 0] + 18.0 * dt)
            self._akf_Py[0, 0] = min(200.0, self._akf_Py[0, 0] + 18.0 * dt)
            self._akf_Pa[0, 0] = min(400.0, self._akf_Pa[0, 0] + 35.0 * dt)
        else:
            x_cm, vx_cms, self._akf_Px = self._kf_predict(self._akf_x * 100.0, self._akf_vx * 100.0, self._akf_Px, dt, 8.0, 45.0)
            y_cm, vy_cms, self._akf_Py = self._kf_predict(self._akf_y * 100.0, self._akf_vy * 100.0, self._akf_Py, dt, 8.0, 45.0)
            a_deg, w_degs, self._akf_Pa = self._kf_predict(math.degrees(self._akf_th), math.degrees(self._akf_w), self._akf_Pa, dt, 12.0, 50.0, is_angle=True)

        if (self._t_sec - self._last_cam_t >= self.cam_period - 1e-6) or (self._last_cam_t < 0.0):
            self._last_cam_t = self._t_sec
            if self._cam_blackout_rem_s > 0.0:
                self._cam_blackout_rem_s = max(0.0, self._cam_blackout_rem_s - self.cam_period)
                self._missed_cam_frames += 1
            elif float(self._rng.random()) < self._cam_p_drop:
                self._missed_cam_frames += 1
            else:
                if self._ang_spike_rem <= 0 and float(self._rng.random()) < self.ang_spike_prob:
                    self._ang_spike_rem = int(self._rng.integers(1, 3))
                    self._ang_spike_val = float(self._rng.choice([-1.0, 1.0]) * math.radians(self._rng.uniform(10.0, 35.0)))
                spike = self._ang_spike_val if self._ang_spike_rem > 0 else 0.0
                self._ang_spike_rem = max(0, self._ang_spike_rem - 1)

                xm_cm = (delayed_x + float(self._rng.normal(0.0, self.cam_noise_pos_m))) * 100.0
                ym_cm = (delayed_y + float(self._rng.normal(0.0, self.cam_noise_pos_m))) * 100.0
                am_deg = math.degrees(wrap_angle(delayed_th + float(self._rng.normal(0.0, self._ep_cam_noise_ang)) + spike))

                # Auto-widen outlier gate proportionally to consecutive missed frames (prevents double-blind lock)
                gate_scale = 1.0 + 0.85 * float(self._missed_cam_frames)
                v_speed = math.hypot(vx_cms, vy_cms)
                dp = math.hypot(xm_cm - x_cm, ym_cm - y_cm)
                if dp > max(3.5, v_speed * self.cam_period * 2.2 + 2.0) * gate_scale and self._akf_outliers < 5:
                    self._akf_outliers += 1
                else:
                    was_blind = self._missed_cam_frames > 0
                    self._akf_outliers = 0
                    self._missed_cam_frames = 0
                    if was_blind:
                        self._resync_ticks_rem = 2
                    r_pos = 0.45 * (4.0 if (v_speed < 1.0 and dp < 0.15) else 1.0)
                    da_raw = ((am_deg - a_deg + 180.0) % 360.0) - 180.0
                    da = abs(da_raw)
                    if self._resync_ticks_rem > 0:
                        self._resync_ticks_rem -= 1
                        r_ang = 1.5 * (3.0 if (abs(w_degs) < 2.0 and da < 0.8) else 1.0)
                        if da > 18.0:
                            am_clamped = ((a_deg + float(np.clip(da_raw, -6.0, 6.0)) + 180.0) % 360.0) - 180.0
                            a_deg, w_degs, self._akf_Pa = self._kf_correct(a_deg, w_degs, self._akf_Pa, am_clamped, r_ang, is_angle=True)
                            self._last_step_spiked = True
                        else:
                            a_deg, w_degs, self._akf_Pa = self._kf_correct(a_deg, w_degs, self._akf_Pa, am_deg, r_ang, is_angle=True)
                    elif da < 25.0 * gate_scale:
                        r_ang = 1.5 * (3.0 if (abs(w_degs) < 2.0 and da < 0.8) else 1.0)
                        a_deg, w_degs, self._akf_Pa = self._kf_correct(a_deg, w_degs, self._akf_Pa, am_deg, r_ang, is_angle=True)
                    else:
                        self._last_step_spiked = True
                    x_cm, vx_cms, self._akf_Px = self._kf_correct(x_cm, vx_cms, self._akf_Px, xm_cm, r_pos)
                    y_cm, vy_cms, self._akf_Py = self._kf_correct(y_cm, vy_cms, self._akf_Py, ym_cm, r_pos)

        self._akf_x = x_cm * 0.01
        self._akf_y = y_cm * 0.01
        self._akf_th = wrap_angle(math.radians(a_deg))
        self._akf_vx = float(np.clip(vx_cms * 0.01, -0.7, 0.7))
        self._akf_vy = float(np.clip(vy_cms * 0.01, -0.7, 0.7))
        self._akf_w = float(np.clip(math.radians(w_degs), -4.0, 4.0))

    def get_actor_32_observation(self, s_star: Optional[float] = None, t_star: Optional[float] = None) -> np.ndarray:
        """32D deployment Actor observation (identical to ONNX input)."""
        assert self.traj is not None
        t_ref = self.core.t_ref
        if s_star is None or t_star is None:
            v_est = math.cos(self._akf_th) * self._akf_vx + math.sin(self._akf_th) * self._akf_vy
            s_star, t_star, _, _, _, _, _, _ = self.core.project_spatial_tracked(
                self.traj, self._akf_x, self._akf_y, t_ref,
                cam_stale=(self._missed_cam_frames > 0), v_est=v_est, consume_resync=False,
            )
        kappa_max = multi_horizon_curvature(self.traj, t_ref, dt=self.dt_outer)
        return build_tracking_32_actor_obs(
            x_obs=self._akf_x,
            y_obs=self._akf_y,
            theta_obs=self._akf_th,
            vx_obs=self._akf_vx,
            vy_obs=self._akf_vy,
            w_obs=self._akf_w,
            traj=self.traj,
            t_sec=t_ref,
            prev_cmd_vw=(float(self._prev_cmd[0]), float(self._prev_cmd[1])),
            integral_ey_m=self.core.integral_ey_m,
            kappa_max=kappa_max,
            s_star=s_star,
            t_star=t_star,
            arena_half_size_m=self.ARENA_HALF,
            v_cmd_max=self.V_CMD_MAX,
            w_cmd_max=self.W_CMD_MAX,
        )

    def get_actor_38_observation(
        self, s_star: Optional[float] = None, t_star: Optional[float] = None
    ) -> np.ndarray:
        """38D Actor observation: 32D Omega + 6D Wheel-Velocity Feedforward & errors."""
        assert self.traj is not None
        t_ref = self.core.t_ref
        if s_star is None or t_star is None:
            v_est = math.cos(self._akf_th) * self._akf_vx + math.sin(self._akf_th) * self._akf_vy
            s_star, t_star, _, _, _, _, _, _ = self.core.project_spatial_tracked(
                self.traj, self._akf_x, self._akf_y, t_ref,
                cam_stale=(self._missed_cam_frames > 0), v_est=v_est, consume_resync=False,
            )
        kappa_max = multi_horizon_curvature(self.traj, t_ref, dt=self.dt_outer)
        wheel_vw_4 = self.core.compute_wheel_velocity_profile(self.traj, t_ref, s_star, dt=self.dt_outer)
        return build_tracking_38_actor_obs(
            x_obs=self._akf_x,
            y_obs=self._akf_y,
            theta_obs=self._akf_th,
            vx_obs=self._akf_vx,
            vy_obs=self._akf_vy,
            w_obs=self._akf_w,
            traj=self.traj,
            t_sec=t_ref,
            prev_cmd_vw=(float(self._prev_cmd[0]), float(self._prev_cmd[1])),
            integral_ey_m=self.core.integral_ey_m,
            kappa_max=kappa_max,
            wheel_vw_4=wheel_vw_4,
            s_star=s_star,
            t_star=t_star,
            arena_half_size_m=self.ARENA_HALF,
            v_cmd_max=self.V_CMD_MAX,
            w_cmd_max=self.W_CMD_MAX,
        )

    def get_observation(self) -> np.ndarray:
        """52D Asymmetric Critic observation: [0..37] Actor 38D + [38..51] 14D privileged ground truth."""
        assert self.traj is not None
        t_ref = self.core.t_ref
        v_est = math.cos(self._akf_th) * self._akf_vx + math.sin(self._akf_th) * self._akf_vy
        s_akf, t_akf, _, _, _, _, _, _ = self.core.project_spatial_tracked(
            self.traj, self._akf_x, self._akf_y, t_ref,
            cam_stale=(self._missed_cam_frames > 0), v_est=v_est, consume_resync=True,
        )
        obs_38 = self.get_actor_38_observation(s_star=s_akf, t_star=t_akf)

        s_t, _, xr_t, yr_t, thr_t, _, _, _ = self.traj.project_spatial(
            self._x, self._y, t_hint=t_ref, s_prev=self._s_prev_true
        )
        self._s_prev_true = s_t
        ct_r = math.cos(thr_t)
        st_r = math.sin(thr_t)
        dx_t = xr_t - self._x
        dy_t = yr_t - self._y
        el_true = ct_r * dx_t + st_r * dy_t
        ec_true = -st_r * dx_t + ct_r * dy_t
        eth_true = wrap_angle(thr_t - self._theta)

        priv_14 = np.array(
            [
                float(np.clip(ec_true / 0.25, -4.0, 4.0)),
                float(np.clip(el_true / 0.25, -4.0, 4.0)),
                math.sin(eth_true),
                math.cos(eth_true),
                float(np.clip(self._v_true / self.V_CMD_MAX, -1.5, 1.5)),
                float(np.clip(self._w_true / self.W_CMD_MAX, -2.0, 2.0)),
                float(self._lat_slip_coeff / 0.06),
                float(self._slip_depth / 0.12),
                float(self._ep_asym_r / 0.08),
                float(self._ep_asym_l / 0.08),
                float((self._ep_batt_factor - 0.925) / 0.075),
                float((self._motor_lag_s - 0.07) / 0.03),
                1.0 if self._cam_blackout_rem_s > 0.0 else 0.0,
                float(np.clip(self._cam_blackout_rem_s / 0.35, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )
        return np.concatenate([obs_38, priv_14], axis=0)

    def get_legacy_26_observation(self) -> np.ndarray:
        """26-dim observation preserved for evaluating 40M baseline."""
        assert self.traj is not None
        kappa_max = multi_horizon_curvature(self.traj, self._t_sec, dt=self.dt_outer)
        return build_tracking_26_observation(
            x_obs=self._akf_x,
            y_obs=self._akf_y,
            theta_obs=self._akf_th,
            vx_obs=self._akf_vx,
            vy_obs=self._akf_vy,
            w_obs=self._akf_w,
            traj=self.traj,
            t_sec=self._t_sec,
            prev_cmd_vw=(float(self._prev_cmd[0]), float(self._prev_cmd[1])),
            integral_ey_m=self.core.integral_ey_m,
            kappa_max=kappa_max,
            arena_half_size_m=self.ARENA_HALF,
            v_cmd_max=self.V_CMD_MAX,
            w_cmd_max=self.W_CMD_MAX,
        )

    def get_legacy_24_observation(self, w_cmd_max: float = 3.0) -> np.ndarray:
        """24-dim observation preserved for evaluating 18M baseline."""
        assert self.traj is not None
        return build_tracking_observation(
            x_obs=self._akf_x,
            y_obs=self._akf_y,
            theta_obs=self._akf_th,
            vx_obs=self._akf_vx,
            vy_obs=self._akf_vy,
            w_obs=self._akf_w,
            traj=self.traj,
            t_sec=self._t_sec,
            prev_cmd_vw=(float(self._prev_cmd[0]), float(self._prev_cmd[1])),
            arena_half_size_m=self.ARENA_HALF,
            v_cmd_max=self.V_CMD_MAX,
            w_cmd_max=w_cmd_max,
        )

    def get_legacy_18_observation(self) -> np.ndarray:
        assert self.traj is not None
        return build_legacy_18_observation(
            x_obs=self._akf_x,
            y_obs=self._akf_y,
            theta_obs=self._akf_th,
            vx_obs=self._akf_vx,
            vy_obs=self._akf_vy,
            w_obs=self._akf_w,
            traj=self.traj,
            t_sec=self._t_sec,
            prev_cmd_vw=(float(self._prev_cmd[0]), float(self._prev_cmd[1])),
            arena_half_size_m=self.ARENA_HALF,
            v_cmd_max=self.V_CMD_MAX,
            w_cmd_max=self.W_CMD_MAX,
        )

    def get_observed_pose(self) -> Tuple[float, float, float]:
        return self._akf_x, self._akf_y, self._akf_th

    def step_vw(self, v_cmd_ms: float, w_cmd_rads: float) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.traj is not None
        v_raw = float(np.clip(v_cmd_ms, -self.V_CMD_MAX, self.V_CMD_MAX))
        w_lim = dynamic_w_max(v_raw) if self.enable_cbf else 3.0
        w_raw = float(np.clip(w_cmd_rads, -w_lim, w_lim))

        du_v = (v_raw - float(self._prev_cmd[0])) / self.V_CMD_MAX
        du_w = (w_raw - float(self._prev_cmd[1])) / self.W_CMD_MAX
        du_norm = math.hypot(du_v, du_w)

        d2u_v = (v_raw - 2.0 * float(self._prev_cmd[0]) + float(self._prev2_cmd[0])) / self.V_CMD_MAX
        d2u_w = (w_raw - 2.0 * float(self._prev_cmd[1]) + float(self._prev2_cmd[1])) / self.W_CMD_MAX
        d2u_norm = math.hypot(d2u_v, d2u_w)

        self._prev2_cmd[:] = self._prev_cmd
        self._prev_cmd[0] = v_raw
        self._prev_cmd[1] = w_raw
        self.core.record_command(v_raw, w_raw)
        self._last_step_spiked = False

        # Trigger camera blackout / glare burst (200-350 ms continuous blind interval)
        if self._cam_blackout_rem_s <= 0.0:
            if self._step_count in self._forced_blackout_steps:
                self._cam_blackout_rem_s = self._forced_blackout_dur_s
            elif self._ep_cam_blackout_prob > 0.0 and float(self._rng.random()) < self._ep_cam_blackout_prob:
                self._cam_blackout_rem_s = float(self._rng.uniform(*self.cam_blackout_dur_range_s))

        # Simulate PC->Master->Slave RF/Serial packet drop (ESP holds previous setpoint 50ms)
        if float(self._rng.random()) >= self._rf_p_drop or self._step_count == 0:
            self._held_vw[0] = v_raw
            self._held_vw[1] = w_raw
        v_target_esp = float(self._held_vw[0])
        w_target_esp = float(self._held_vw[1])

        for _ in range(self.substeps):
            self._inner_acc += self.dt_substep
            while self._inner_acc >= 0.02 - 1e-9:
                self._inner_acc -= 0.02
                dt_in = 0.02
                dv_max = self.V_ACCEL_MAX * dt_in
                dw_max = self.W_ACCEL_MAX * dt_in
                v_slew = self._filt_v + float(np.clip(v_target_esp - self._filt_v, -dv_max, dv_max))
                w_slew = self._filt_w + float(np.clip(w_target_esp - self._filt_w, -dw_max, dw_max))
                self._filt_v = self.EMA_ALPHA_V * v_slew + (1.0 - self.EMA_ALPHA_V) * self._filt_v
                self._filt_w = self.EMA_ALPHA_W * w_slew + (1.0 - self.EMA_ALPHA_W) * self._filt_w

                vr_sp_ms = self._filt_v + self.HALF_AXLE * self._filt_w
                vl_sp_ms = self._filt_v - self.HALF_AXLE * self._filt_w
                self._vr_sp_cms = float(np.clip(vr_sp_ms * 100.0, -self.WHEEL_SPEED_MAX * 100.0, self.WHEEL_SPEED_MAX * 100.0))
                self._vl_sp_cms = float(np.clip(vl_sp_ms * 100.0, -self.WHEEL_SPEED_MAX * 100.0, self.WHEEL_SPEED_MAX * 100.0))

                # Variable inner motor lag time constant (40-100 ms)
                alpha_lag = dt_in / (self._motor_lag_s + dt_in)
                self._vr_sp_lag_cms += alpha_lag * (self._vr_sp_cms - self._vr_sp_lag_cms)
                self._vl_sp_lag_cms += alpha_lag * (self._vl_sp_cms - self._vl_sp_lag_cms)

                self._vr_cms = self._right_motor.step_50hz(self._vr_sp_lag_cms, dt_in)
                self._vl_cms = self._left_motor.step_50hz(self._vl_sp_lag_cms, dt_in)

            centrifugal = min(1.0, abs(self._v_true * self._w_true) / 0.55)
            slip_cur = 1.0 - self._slip_depth * (0.20 + 0.80 * centrifugal)

            vr_t = (self._vr_cms * 0.01) * (1.0 + self._geom_wheel_r) * slip_cur
            vl_t = (self._vl_cms * 0.01) * (1.0 + self._geom_wheel_l) * slip_cur
            half_t = self.HALF_AXLE * (1.0 + self._geom_axle)

            self._v_true = 0.5 * (vr_t + vl_t)
            self._w_true = (vr_t - vl_t) / (2.0 * half_t)

            # Centrifugal lateral sideslip velocity: v_lat = c_slip * v * w
            v_lat = -self._lat_slip_coeff * self._v_true * self._w_true
            c_th = math.cos(self._theta)
            s_th = math.sin(self._theta)
            self._x += (self._v_true * c_th - v_lat * s_th) * self.dt_substep
            self._y += (self._v_true * s_th + v_lat * c_th) * self.dt_substep
            self._theta = wrap_angle(self._theta + self._w_true * self.dt_substep)
            self._t_sec += self.dt_substep
            self._update_camera_and_akf(self.dt_substep)

        self._step_count += 1
        s_akf, _, _, _, _, _, _, _ = self.traj.project_spatial(
            self._akf_x, self._akf_y, t_hint=self.core.t_ref, s_prev=self.core.s_prev
        )
        self.core.advance_time_ref(self.traj, s_akf, dt=self.dt_outer)
        t_ref = self.core.t_ref
        self.core.update_telemetry_state(
            x_obs=self._akf_x,
            y_obs=self._akf_y,
            theta_obs=self._akf_th,
            w_obs=self._akf_w,
            traj=self.traj,
            t_sec=t_ref,
            dt=self.dt_outer,
            spike_active=self._last_step_spiked,
            s_star=None,
        )

        # Windowed MPCC Geometric Spatial Projection s* (ground truth for reward)
        s_true, _, xr_s, yr_s, thr_s, vr_s, _, _ = self.traj.project_spatial(
            self._x, self._y, t_hint=t_ref, s_prev=self._s_prev_true
        )
        self._s_prev_true = s_true
        ct_r = math.cos(thr_s)
        st_r = math.sin(thr_s)
        dx_s = xr_s - self._x
        dy_s = yr_s - self._y
        el_true = ct_r * dx_s + st_r * dy_s
        ec_true = -st_r * dx_s + ct_r * dy_s

        cos_t = math.cos(self._theta)
        sin_t = math.sin(self._theta)
        ex_true = cos_t * dx_s + sin_t * dy_s
        ey_true = -sin_t * dx_s + cos_t * dy_s
        pos_err = math.hypot(ex_true, ey_true)
        head_err = abs(wrap_angle(thr_s - self._theta))

        abs_ec = abs(ec_true)
        if abs_ec > self._ep_peak_ec_m:
            self._ep_peak_ec_m = abs_ec

        if self.core.last_v_ref_safe > 0.0:
            v_ref_safe = self.core.last_v_ref_safe
            kappa_3pt = self.core.last_kappa_3pt
        else:
            v_ref_safe, kappa_3pt = self.core.compute_governed_speed(vr_s, self.traj, s_true)

        # Strict anti-inflation reward bounded in [-1.5, +1.0] (sub-5mm micro-polish + optional pointwise minimax)
        sigma_cte = float(self.rw.get("sigma_cte_m", 0.006))
        w_track_wide = float(self.rw.get("w_track_wide", 0.0))
        r_track_tight = math.exp(-((ec_true / sigma_cte) ** 2))
        if w_track_wide > 0.0:
            r_track_pos = (1.0 - w_track_wide) * r_track_tight + w_track_wide * math.exp(-((ec_true / 0.022) ** 2))
        else:
            r_track_pos = r_track_tight
        r_track = (
            r_track_pos
            * math.exp(-((head_err / 0.12) ** 2))
            * math.exp(-(((self._v_true - v_ref_safe) / 0.07) ** 2))
        )
        cte_hinge_m = float(self.rw.get("cte_hinge_m", 0.008))
        w_peak_lin = float(self.rw.get("w_peak_lin", 18.0))
        w_peak_quad = float(self.rw.get("w_peak_quad", 350.0))
        corner_cut_mult = float(self.rw.get("corner_cut_mult", 1.0))
        ex_cte = max(0.0, abs_ec - cte_hinge_m)
        is_corner_cut = (abs(kappa_3pt) > 6.0) and (ec_true * kappa_3pt < 0.0)
        peak_scale = corner_cut_mult if is_corner_cut else 1.0
        r_peak_cte = peak_scale * (-w_peak_lin * ex_cte - w_peak_quad * (ex_cte * ex_cte))

        g_kappa = 1.0 / (1.0 + 18.0 * abs(kappa_3pt))
        ex_du = max(0.0, du_norm - 0.035)
        ex_d2u = max(0.0, d2u_norm - 0.045)
        w_du_pen = float(self.rw.get("w_du_pen", 8.0))
        w_jerk_pen = float(self.rw.get("w_jerk_pen", 24.0))
        r_smooth = -g_kappa * (w_du_pen * (ex_du * ex_du) + w_jerk_pen * (ex_d2u * ex_d2u))

        r_cbf = -1.5 if self.core.last_cbf_active else 0.0

        w_wheel_track = float(self.rw.get("w_wheel_track", 0.0))
        wheel_ec_floor = float(self.rw.get("wheel_ec_floor", 0.0))
        r_wheel = 0.0
        if w_wheel_track > 0.0:
            v_l_ref, v_r_ref, _, _ = self.core.compute_wheel_velocity_profile(self.traj, t_ref, s_akf, dt=self.dt_outer)
            v_l_true = self._v_true - self.HALF_AXLE * self._w_true
            v_r_true = self._v_true + self.HALF_AXLE * self._w_true
            ec_gate = wheel_ec_floor + (1.0 - wheel_ec_floor) * math.exp(-((ec_true / 0.015) ** 2))
            r_wheel = (
                -w_wheel_track
                * ec_gate
                * ((v_l_true - v_l_ref) ** 2 + (v_r_true - v_r_ref) ** 2)
            )

        max_coord = max(abs(self._x), abs(self._y))
        out_of_bounds = max_coord > (self.ARENA_HALF - 0.01)

        reward = float(np.clip(r_track + r_peak_cte + r_smooth + r_cbf + r_wheel, -1.5, 1.0))
        terminated = False
        if out_of_bounds:
            reward = -50.0
            terminated = True
        truncated = self._step_count >= self.max_episode_steps

        obs = self.get_observation()
        info = self._build_info(
            ex_true, ey_true, head_err, du_norm, pos_err,
            ec_true=ec_true, out_of_bounds=out_of_bounds,
        )
        return obs, reward, terminated, truncated, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.traj is not None
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        v_obs_long = math.cos(self._akf_th) * self._akf_vx + math.sin(self._akf_th) * self._akf_vy
        s_akf = self.core.s_prev
        t_ref = self.core.t_ref
        if self.enable_cbf:
            v_cmd, w_cmd = self.core.fuse_and_shield(
                residual_act=act,
                x_obs=self._akf_x,
                y_obs=self._akf_y,
                theta_obs=self._akf_th,
                v_obs_long=v_obs_long,
                w_obs=self._akf_w,
                traj=self.traj,
                t_sec=t_ref,
                dt=self.dt_outer,
                s_star=s_akf,
            )
        else:
            v_base, w_base, _ = self.core.compute_base_command(
                self._akf_x, self._akf_y, self._akf_th, v_obs_long, self._akf_w, self.traj, t_ref, s_star=s_akf
            )
            v_cmd = float(np.clip(v_base + self.RESIDUAL_DV_MAX * float(act[0]), -0.10, self.V_CMD_MAX))
            w_lim = dynamic_w_max(v_cmd)
            w_cmd = float(np.clip(w_base + self.RESIDUAL_DW_MAX * float(act[1]), -w_lim, w_lim))
        return self.step_vw(v_cmd, w_cmd)

    def _build_info(
        self,
        ex_true: float,
        ey_true: float,
        head_err: float,
        du_norm: float,
        pos_err: float,
        ec_true: float | None = None,
        out_of_bounds: bool = False,
    ) -> Dict[str, Any]:
        assert self.traj is not None
        xr, yr, thr, vr, wr = self.traj.query(self.core.t_ref)
        ec_val = abs(ey_true if ec_true is None else ec_true) * 100.0
        return {
            "t_sec": self._t_sec,
            "t_ref": self.core.t_ref,
            "traj_type": self.traj.spec.traj_type,
            "x_true": self._x,
            "y_true": self._y,
            "theta_true": self._theta,
            "x_ref": xr,
            "y_ref": yr,
            "theta_ref": thr,
            "v_ref": vr,
            "w_ref": wr,
            "ex_cm": ex_true * 100.0,
            "ey_cm": ey_true * 100.0,
            "ec_cm": ec_val,
            "cte_cm": ec_val,
            "peak_ec_cm": self._ep_peak_ec_m * 100.0,
            "pos_err_cm": pos_err * 100.0,
            "heading_err_deg": math.degrees(head_err),
            "du_norm": du_norm,
            "v_cmd_ms": float(self._prev_cmd[0]),
            "w_cmd_rads": float(self._prev_cmd[1]),
            "cbf_active": bool(self.core.last_cbf_active),
            "dob_frozen": bool(self.core.last_dob_frozen),
            "cam_blackout": bool(self._cam_blackout_rem_s > 0.0),
            "missed_cam_frames": int(self._missed_cam_frames),
            "d_hat_w": float(self.core.d_hat_w),
            "integral_ey_m": float(self.core.integral_ey_m),
            "out_of_bounds": out_of_bounds,
        }
