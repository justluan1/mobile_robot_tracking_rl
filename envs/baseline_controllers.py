"""Classical trajectory tracking baselines ported 1:1 from Mobile_Robot_1 Slave_RF.ino.

Supports the 4 onboard controllers of Mobile_Robot_1:
  - fixed_pid
  - adaptive_pid
  - robust_adaptive
  - kanayama
All error calculations preserve the exact cm-scale gains from Slave_RF.ino / init_robot_params.m
while exposing an SI (meters, m/s, rad, rad/s) interface for benchmarking.
"""

import math
from typing import Tuple


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _head_term(e: float) -> float:
    return math.sin(e) if abs(e) <= (0.5 * math.pi) else (1.0 if e > 0.0 else -1.0)


class MobileRobotBaselineController:
    """Faithful Python port of Mobile_Robot_1's ESP32 outer tracking controllers."""

    MODES = ("fixed_pid", "adaptive_pid", "robust_adaptive", "kanayama")

    def __init__(self, mode: str = "robust_adaptive", use_cam: bool = True, cam_pt_offset_cm: float = 0.0) -> None:
        if mode not in self.MODES:
            raise ValueError(f"Unknown baseline mode '{mode}'. Choose from {self.MODES}.")
        self.mode = mode
        self.use_cam = bool(use_cam)

        # Gains verbatim from esp/Slave_RF/Slave_RF.ino
        self.kx = 0.648
        self.ky = 0.0101
        self.kth = 1.024
        self.cam_ky_max = 0.010
        self.cam_w_corr_max = 1.2
        self.cam_vcorr_frac = 0.60
        self.cam_pt_offset_cm = float(cam_pt_offset_cm)

        self.ad_bx = 0.720
        self.ad_bth = 0.100
        self.ad_ki0 = 0.048
        self.ad_alpha = 2.50
        self.ad_ex0 = 10.0
        self.ad_ey0 = 10.0
        self.ad_eth0 = 0.20
        self.ad_iu_max = 0.45

        self.adapt_kd0 = 0.150
        self.adapt_n0 = 26.788

        self.v_cmd_max_cms = 50.0
        self.w_cmd_max_rads = 3.0

        self.int_ey = 0.0
        self.de_filt_th = 0.0

    def reset(self) -> None:
        self.int_ey = 0.0
        self.de_filt_th = 0.0

    def _eff_ky(self) -> float:
        return min(self.ky, self.cam_ky_max) if self.use_cam else self.ky

    def _lim_vcorr(self, v_ref_cms: float, k_ex: float) -> float:
        r = max(-0.50 * v_ref_cms, k_ex)
        return min(r, self.cam_vcorr_frac * v_ref_cms) if self.use_cam else r

    def _pt_off_ang(self, v_ref_cms: float, w_ref: float) -> float:
        off = self.cam_pt_offset_cm if self.use_cam else 4.0
        return math.atan2(w_ref * off, v_ref_cms) if (off > 0.0 and v_ref_cms > 1.0) else 0.0

    def compute(
        self,
        x_ref_m: float,
        y_ref_m: float,
        theta_ref: float,
        v_ref_ms: float,
        w_ref: float,
        x_now_m: float,
        y_now_m: float,
        theta_now: float,
        dt: float = 0.05,
        ramp: float = 1.0,
    ) -> Tuple[float, float]:
        """Compute (v_cmd [m/s], w_cmd [rad/s]) using Slave_RF.ino control law."""
        xr = x_ref_m * 100.0
        yr = y_ref_m * 100.0
        vr = v_ref_ms * 100.0
        xn = x_now_m * 100.0
        yn = y_now_m * 100.0

        cos_t = math.cos(theta_now)
        sin_t = math.sin(theta_now)
        dx = xr - xn
        dy = yr - yn
        e_x = cos_t * dx + sin_t * dy
        e_y = -sin_t * dx + cos_t * dy
        off_ang = self._pt_off_ang(vr, w_ref)
        e_theta = _wrap_pi(theta_ref - theta_now - off_ang)
        e_norm = math.hypot(e_x, e_y)

        err_scale = 0.25 + 0.75 * ramp
        ex_scaled = e_x * err_scale
        ey_scaled = e_y * err_scale

        w_corr_lim = self.cam_w_corr_max if self.use_cam else 1.80

        if self.mode == "kanayama":
            v_corr_x = self._lim_vcorr(vr, self.kx * ex_scaled)
            v_raw = vr * math.cos(off_ang) * math.cos(e_theta) + v_corr_x
            w_corr = vr * self._eff_ky() * ey_scaled + self.kth * _head_term(e_theta)
            w_corr = max(-w_corr_lim, min(w_corr_lim, w_corr))
            w_raw = w_ref + w_corr

        elif self.mode == "fixed_pid":
            if ramp >= 1.0 and e_norm < 3.0:
                self.int_ey = max(-0.5, min(0.5, self.int_ey + e_y * dt))
            else:
                self.int_ey *= 0.80
            fd_th = (self.adapt_kd0 * _head_term(e_theta) - self.de_filt_th) * self.adapt_n0
            # Clamp Euler step stability when dt=0.05s > 1/N0
            alpha_d = min(1.0, dt * self.adapt_n0)
            self.de_filt_th += alpha_d * (self.adapt_kd0 * _head_term(e_theta) - self.de_filt_th)
            v_corr_x = self._lim_vcorr(vr, self.kx * ex_scaled)
            v_raw = vr * math.cos(off_ang) * math.cos(e_theta) + v_corr_x
            w_corr = vr * self._eff_ky() * ey_scaled + self.kth * _head_term(e_theta) + self.ad_ki0 * self.int_ey + self.de_filt_th
            w_corr = max(-w_corr_lim, min(w_corr_lim, w_corr))
            w_raw = w_ref + w_corr

        elif self.mode == "adaptive_pid":
            sx = math.tanh(self.ad_alpha * abs(e_x) / self.ad_ex0)
            sy = math.tanh(self.ad_alpha * abs(e_y) / self.ad_ey0)
            sth = math.tanh(self.ad_alpha * abs(e_theta) / self.ad_eth0)
            kx_eff = self.kx * (1.0 + self.ad_bx * sx)
            ky_eff = self._eff_ky() * (1.0 + self.ad_bx * sy)
            if self.use_cam:
                ky_eff = min(ky_eff, self.cam_ky_max)
            kth_eff = self.kth * (1.0 + self.ad_bth * sth)
            ki_eff = self.ad_ki0 / (1.0 + 0.1 * e_norm * e_norm)
            i_max = (self.ad_iu_max / self.ad_ki0) if self.ad_ki0 > 1e-4 else 0.0
            if ramp >= 1.0 and e_norm < 3.0:
                self.int_ey = max(-i_max, min(i_max, self.int_ey + e_y * dt))
            else:
                self.int_ey *= 0.80
            v_corr_x = self._lim_vcorr(vr, kx_eff * ex_scaled)
            v_raw = vr * math.cos(off_ang) * math.cos(e_theta) + v_corr_x
            w_corr = vr * ky_eff * ey_scaled + kth_eff * _head_term(e_theta) + ki_eff * self.int_ey
            w_corr = max(-w_corr_lim, min(w_corr_lim, w_corr))
            w_raw = w_ref + w_corr

        else:  # robust_adaptive
            ex_f = math.copysign(abs(e_x) - 0.2812, e_x) if abs(e_x) > 0.2812 else 0.0
            ey_f = math.copysign(abs(e_y) - 0.2812, e_y) if abs(e_y) > 0.2812 else 0.0
            eth_f = math.copysign(abs(e_theta) - 0.02, e_theta) if abs(e_theta) > 0.02 else 0.0
            ef_norm = math.hypot(ex_f, ey_f)
            ex_s = ex_f * err_scale
            ey_s = ey_f * err_scale
            sx = math.tanh(self.ad_alpha * abs(ex_f) / self.ad_ex0)
            sy = math.tanh(self.ad_alpha * abs(ey_f) / self.ad_ey0)
            sth = math.tanh(self.ad_alpha * abs(eth_f) / self.ad_eth0)
            kx_eff = self.kx * (1.0 + self.ad_bx * sx)
            ky_eff = self._eff_ky() * (1.0 + self.ad_bx * sy)
            if self.use_cam:
                ky_eff = min(ky_eff, self.cam_ky_max)
            kth_eff = self.kth * (1.0 + self.ad_bth * sth) + 0.0384 * abs(w_ref)
            ki_eff = self.ad_ki0 / (1.0 + 0.1 * ef_norm * ef_norm)
            i_max = (self.ad_iu_max / self.ad_ki0) if self.ad_ki0 > 1e-4 else 0.0
            if ramp >= 1.0 and ef_norm < 3.0:
                self.int_ey = max(-i_max, min(i_max, self.int_ey + ey_f * dt))
            else:
                self.int_ey *= 0.80
            v_corr_x = self._lim_vcorr(vr, kx_eff * ex_s)
            v_raw = vr * math.cos(off_ang) * math.cos(e_theta) + v_corr_x
            w_corr = vr * ky_eff * ey_s + kth_eff * _head_term(e_theta) + ki_eff * self.int_ey
            w_corr = max(-w_corr_lim, min(w_corr_lim, w_corr))
            w_raw = w_ref + w_corr

        v_min = 0.40 * vr * ramp if (not self.use_cam and ramp > 0.10 and vr > 0.0 and math.cos(e_theta) > 0.5) else 0.0
        v_cmd_cms = max(v_min, min(self.v_cmd_max_cms, v_raw))
        w_cmd = max(-self.w_cmd_max_rads, min(self.w_cmd_max_rads, w_raw))
        return v_cmd_cms / 100.0, w_cmd
