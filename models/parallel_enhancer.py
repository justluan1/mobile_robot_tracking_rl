"""Zero-training 4-layer parallel control enhancer for MM2M (v2.0) 20 Hz ONNX deployment.

Pipeline order (all layers sit BEFORE Predictive Cone CBF):
  1. SpatialILC                 -- s-indexed repetitive error compensation for closed trajectories
  2. OnlineSteeringGainCalibrator -- online yaw-gain estimation (fast warmup, slow/locked later)
  3. CurvatureAdaptiveEMA       -- smooth straightaways, full bandwidth in turns/corrections
  4. InnerWheelAntiStiction     -- keep inner wheel out of static deadzone during tight apexes
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

import numpy as np

from envs.trajectories import ReferenceTrajectory
from models.physics_residual_core import HALF_AXLE_M, V_CMD_MAX, V_CMD_MIN, dynamic_w_max


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _soft_deadzone(val: float, dz: float) -> float:
    if abs(val) <= dz:
        return 0.0
    return val - math.copysign(dz, val)


@dataclass
class ParallelEnhancerConfig:
    """Toggleable configuration for the 4 parallel non-RL enhancement layers."""

    enable_ilc: bool = True
    enable_gain_cal: bool = True
    enable_adaptive_ema: bool = True
    enable_anti_stiction: bool = True

    # Layer 1: Spatial ILC (closed trajectories only; deadzone avoids learning ±4mm camera noise)
    ilc_bin_m: float = 0.015
    ilc_lr_v: float = 0.04
    ilc_lr_w: float = 0.08
    ilc_decay: float = 0.990
    ilc_lead_bins: int = 2
    ilc_delay_steps: int = 2
    ilc_dv_max: float = 0.025
    ilc_dw_max: float = 0.35
    ilc_gain_v: float = 0.30
    ilc_gain_w_ec: float = 2.0
    ilc_gain_w_eth: float = 0.65
    ilc_ex_deadzone_m: float = 0.006
    ilc_ey_deadzone_m: float = 0.004
    ilc_eth_deadzone_rad: float = 0.03

    # Layer 2: Online Steering-Gain Calibration (deadband prevents fighting built-in DOB)
    gain_delay_steps: int = 2
    gain_warmup_s: float = 8.0
    gain_alpha_fast: float = 0.05
    gain_alpha_slow_ilc: float = 0.004
    gain_alpha_slow_solo: float = 0.02
    gain_min: float = 0.82
    gain_max: float = 1.25
    gain_deadband: float = 0.12
    gain_comp_power: float = 0.40

    # Layer 3: Curvature-Adaptive EMA (placed BEFORE Anti-Stiction)
    ema_alpha_straight: float = 0.78
    ema_kappa_full: float = 2.5
    ema_ey_full_m: float = 0.008

    # Layer 4: Inner-Wheel Anti-Stiction (only true tight-apex turns, AFTER EMA, BEFORE CBF)
    stiction_w_thresh: float = 1.65
    stiction_vin_thresh_ms: float = 0.018
    stiction_dv_max_ms: float = 0.018


class ParallelControlEnhancer:
    """Zero-training 4-layer parallel enhancer wrapping (v_cand, w_cand) before CBF."""

    def __init__(self, config: Optional[ParallelEnhancerConfig] = None) -> None:
        self.cfg = config if config is not None else ParallelEnhancerConfig()
        self._ilc_v: Optional[np.ndarray] = None
        self._ilc_w: Optional[np.ndarray] = None
        self._ilc_length_m: float = 0.0
        self._s_hist: Deque[float] = deque(maxlen=8)

        self._cmd_hist: Deque[Tuple[float, float]] = deque(maxlen=8)
        self._gain_num: float = 0.0
        self._gain_den: float = 0.0
        self._g_w_hat: float = 1.0

        self._ema_v: Optional[float] = None
        self._ema_w: Optional[float] = None
        self._elapsed_s: float = 0.0

    def reset(self) -> None:
        self._ilc_v = None
        self._ilc_w = None
        self._ilc_length_m = 0.0
        self._s_hist.clear()
        self._cmd_hist.clear()
        self._gain_num = 0.0
        self._gain_den = 0.0
        self._g_w_hat = 1.0
        self._ema_v = None
        self._ema_w = None
        self._elapsed_s = 0.0

    @property
    def steering_gain_hat(self) -> float:
        return self._g_w_hat

    def _ensure_ilc_table(self, traj: ReferenceTrajectory) -> bool:
        if not bool(getattr(traj.spec, "closed", False)):
            return False
        total_len = float(getattr(traj, "total_length", 0.0))
        if total_len <= 0.1:
            return False
        if self._ilc_v is None or abs(total_len - self._ilc_length_m) > 1e-3:
            n_bins = max(16, int(round(total_len / self.cfg.ilc_bin_m)))
            self._ilc_v = np.zeros(n_bins, dtype=np.float64)
            self._ilc_w = np.zeros(n_bins, dtype=np.float64)
            self._ilc_length_m = total_len
        return True

    def _s_to_bin(self, s_m: float) -> int:
        assert self._ilc_v is not None and self._ilc_length_m > 0.0
        n_bins = len(self._ilc_v)
        frac = (s_m % self._ilc_length_m) / self._ilc_length_m
        return int(frac * n_bins) % n_bins

    def _update_ilc(self, s_star: float, ex_path: float, ey_path: float, e_th: float) -> None:
        if self._ilc_v is None or self._ilc_w is None:
            return
        self._s_hist.append(float(s_star))
        if len(self._s_hist) <= self.cfg.ilc_delay_steps:
            return
        s_delayed = self._s_hist[-1 - self.cfg.ilc_delay_steps]
        idx = self._s_to_bin(s_delayed)
        n_bins = len(self._ilc_v)

        ex_eff = _soft_deadzone(ex_path, self.cfg.ilc_ex_deadzone_m)
        ey_eff = _soft_deadzone(ey_path, self.cfg.ilc_ey_deadzone_m)
        eth_eff = _soft_deadzone(e_th, self.cfg.ilc_eth_deadzone_rad)

        dv_err = _clamp(self.cfg.ilc_gain_v * ex_eff, -self.cfg.ilc_dv_max, self.cfg.ilc_dv_max)
        dw_err = _clamp(
            self.cfg.ilc_gain_w_ec * ey_eff + self.cfg.ilc_gain_w_eth * eth_eff,
            -self.cfg.ilc_dw_max,
            self.cfg.ilc_dw_max,
        )

        # 3-tap spatial kernel [0.2, 0.6, 0.2] keeps the learned profile smooth along s
        for offset, weight in ((-1, 0.2), (0, 0.6), (1, 0.2)):
            j = (idx + offset) % n_bins
            self._ilc_v[j] = _clamp(
                self.cfg.ilc_decay * self._ilc_v[j] + self.cfg.ilc_lr_v * weight * dv_err,
                -self.cfg.ilc_dv_max,
                self.cfg.ilc_dv_max,
            )
            self._ilc_w[j] = _clamp(
                self.cfg.ilc_decay * self._ilc_w[j] + self.cfg.ilc_lr_w * weight * dw_err,
                -self.cfg.ilc_dw_max,
                self.cfg.ilc_dw_max,
            )

    def _read_ilc(self, s_star: float) -> Tuple[float, float]:
        if self._ilc_v is None or self._ilc_w is None:
            return 0.0, 0.0
        n_bins = len(self._ilc_v)
        idx = (self._s_to_bin(s_star) + self.cfg.ilc_lead_bins) % n_bins
        return float(self._ilc_v[idx]), float(self._ilc_w[idx])

    def _update_gain_cal(self, w_obs: float, cam_stale: bool) -> None:
        if cam_stale or len(self._cmd_hist) <= self.cfg.gain_delay_steps:
            return
        v_del, w_del = self._cmd_hist[-1 - self.cfg.gain_delay_steps]
        if abs(w_del) < 0.40 or abs(v_del) < 0.08:
            return

        if self._elapsed_s <= self.cfg.gain_warmup_s:
            alpha = self.cfg.gain_alpha_fast
        elif self.cfg.enable_ilc:
            alpha = self.cfg.gain_alpha_slow_ilc
        else:
            alpha = self.cfg.gain_alpha_slow_solo

        self._gain_num = (1.0 - alpha) * self._gain_num + alpha * (w_obs * w_del)
        self._gain_den = (1.0 - alpha) * self._gain_den + alpha * (w_del * w_del)
        if self._gain_den > 0.05:
            ratio = self._gain_num / (self._gain_den + 1e-4)
            self._g_w_hat = _clamp(ratio, self.cfg.gain_min, self.cfg.gain_max)

    def process(
        self,
        v_cand: float,
        w_cand: float,
        *,
        traj: ReferenceTrajectory,
        s_star: float,
        t_star: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        w_obs: float,
        kappa_max: float,
        dt: float,
        cam_stale: bool = False,
    ) -> Tuple[float, float]:
        """Apply enabled enhancement layers in conflict-free order before Predictive Cone CBF."""
        self._elapsed_s += float(dt)
        xr, yr, thr, _, _ = traj.query(t_star)
        dx = float(x_obs) - float(xr)
        dy = float(y_obs) - float(yr)
        c_th = math.cos(float(thr))
        s_th = math.sin(float(thr))
        ex_path = -(c_th * dx + s_th * dy)
        ey_path = -(-s_th * dx + c_th * dy)
        e_th = _wrap_pi(float(thr) - float(theta_obs))

        v_out = float(v_cand)
        w_out = float(w_cand)

        # Layer 1: Spatial ILC (closed trajectories, no update when cam is stale)
        if self.cfg.enable_ilc and self._ensure_ilc_table(traj):
            if not cam_stale:
                self._update_ilc(s_star, ex_path, ey_path, e_th)
            dv_ilc, dw_ilc = self._read_ilc(s_star)
            v_out += dv_ilc
            w_out += dw_ilc

        # Layer 2: Online Steering-Gain Calibration (deadband prevents fighting built-in DOB)
        if self.cfg.enable_gain_cal:
            self._update_gain_cal(w_obs, cam_stale)
            if abs(self._g_w_hat - 1.0) > self.cfg.gain_deadband:
                g_eff = 1.0 + _soft_deadzone(self._g_w_hat - 1.0, self.cfg.gain_deadband)
                w_out = w_out / (g_eff ** self.cfg.gain_comp_power)

        # Layer 3: Curvature-Adaptive EMA (MUST sit before Anti-Stiction)
        if self.cfg.enable_adaptive_ema:
            if self._ema_v is None or self._ema_w is None:
                self._ema_v = v_out
                self._ema_w = w_out
            else:
                k_act = min(abs(float(kappa_max)) / self.cfg.ema_kappa_full, 1.0)
                e_act = min(abs(ey_path) / self.cfg.ema_ey_full_m, 1.0)
                activity = max(k_act, e_act)
                alpha = self.cfg.ema_alpha_straight + (1.0 - self.cfg.ema_alpha_straight) * activity
                v_out = (1.0 - alpha) * self._ema_v + alpha * v_out
                w_out = (1.0 - alpha) * self._ema_w + alpha * w_out
                self._ema_v = v_out
                self._ema_w = w_out

        # Layer 4: Inner-Wheel Anti-Stiction Shaping (MUST sit after EMA, before CBF)
        if self.cfg.enable_anti_stiction and abs(w_out) >= self.cfg.stiction_w_thresh and v_out >= 0.0:
            v_in = v_out - HALF_AXLE_M * abs(w_out)
            if abs(v_in) < self.cfg.stiction_vin_thresh_ms:
                need_dv = self.cfg.stiction_vin_thresh_ms - v_in
                if 0.0 < need_dv <= self.cfg.stiction_dv_max_ms * 1.5:
                    v_out += min(need_dv, self.cfg.stiction_dv_max_ms)

        v_out = _clamp(v_out, V_CMD_MIN, V_CMD_MAX)
        w_lim = dynamic_w_max(v_out)
        w_out = _clamp(w_out, -w_lim, w_lim)
        return v_out, w_out

    def record_executed_command(self, v_cmd: float, w_cmd: float) -> None:
        """Record final post-CBF command actually sent to ESP32 for delayed gain calibration."""
        self._cmd_hist.append((float(v_cmd), float(w_cmd)))
