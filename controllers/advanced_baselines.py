"""Advanced trajectory tracking controllers for Mobile_Robot_1 4-tier benchmarking.

Provides:
  - BacksteppingController: Delay-compensated kinematic backstepping (+0.045s).
  - NMPCTracker: Nonlinear MPC with horizon N=8 solved via warm-started SLSQP (maxiter=15).
  - RobustAdaptiveSMC: Integral Sliding Mode Controller with boundary-layer tanh smoothing.
"""

import math
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from envs.trajectories import ReferenceTrajectory, wrap_angle
from models.physics_residual_core import (
    ARENA_HALF_M,
    BS_DELAY_COMP_S,
    V_CMD_MAX,
    V_CMD_MIN,
    W_CMD_MAX,
    modulate_speed_by_curvature,
    multi_horizon_curvature,
)


class BacksteppingController:
    """Delay-compensated kinematic Backstepping with curvature-aware speed modulation."""

    def __init__(self, kx: float = 2.2, ky: float = 22.0, kpsi: float = 2.6) -> None:
        self.kx = float(kx)
        self.ky = float(ky)
        self.kpsi = float(kpsi)

    def reset(self) -> None:
        pass

    def compute(
        self,
        traj: ReferenceTrajectory,
        t_sec: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs: float = 0.0,
        w_obs: float = 0.0,
    ) -> Tuple[float, float]:
        x_p = x_obs + v_obs * math.cos(theta_obs) * BS_DELAY_COMP_S
        y_p = y_obs + v_obs * math.sin(theta_obs) * BS_DELAY_COMP_S
        th_p = wrap_angle(theta_obs + w_obs * BS_DELAY_COMP_S)

        xr, yr, thr, vr, wr = traj.query(t_sec + BS_DELAY_COMP_S)
        kap_max = multi_horizon_curvature(traj, t_sec)
        vr_mod = modulate_speed_by_curvature(vr, kap_max)

        c, s = math.cos(th_p), math.sin(th_p)
        dx, dy = xr - x_p, yr - y_p
        ex = c * dx + s * dy
        ey = -s * dx + c * dy
        epsi = wrap_angle(thr - th_p)

        v_cmd = vr_mod * max(0.0, math.cos(epsi)) + self.kx * ex
        w_cmd = wr + max(0.12, vr_mod) * self.ky * ey + self.kpsi * math.sin(epsi)
        return float(np.clip(v_cmd, V_CMD_MIN, V_CMD_MAX)), float(np.clip(w_cmd, -W_CMD_MAX, W_CMD_MAX))


class NMPCTracker:
    """Fast Nonlinear Model Predictive Control (horizon N=8, lag-aware model, exact grad SLSQP)."""

    def __init__(self, horizon: int = 8, dt: float = 0.05, maxiter: int = 15, tau_act: float = 0.14) -> None:
        self.N = int(horizon)
        self.dt = float(dt)
        self.maxiter = int(maxiter)
        self.alpha_act = self.dt / (float(tau_act) + self.dt)
        self.u_prev_seq = np.zeros((self.N, 2), dtype=np.float64)
        self.prev_u = np.zeros(2, dtype=np.float64)
        self.bounds = [(V_CMD_MIN, V_CMD_MAX), (-W_CMD_MAX, W_CMD_MAX)] * self.N

    def reset(self) -> None:
        self.u_prev_seq.fill(0.0)
        self.prev_u.fill(0.0)

    def compute(
        self,
        traj: ReferenceTrajectory,
        t_sec: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs: float = 0.0,
        w_obs: float = 0.0,
    ) -> Tuple[float, float]:
        x0 = x_obs + v_obs * math.cos(theta_obs) * BS_DELAY_COMP_S
        y0 = y_obs + v_obs * math.sin(theta_obs) * BS_DELAY_COMP_S
        th0 = wrap_angle(theta_obs + w_obs * BS_DELAY_COMP_S)
        v0 = float(np.clip(v_obs, V_CMD_MIN, V_CMD_MAX))
        w0 = float(np.clip(w_obs, -W_CMD_MAX, W_CMD_MAX))

        refs = np.empty((self.N, 5), dtype=np.float64)
        for k in range(self.N):
            refs[k] = traj.query(t_sec + BS_DELAY_COMP_S + (k + 1) * self.dt)

        u_init = np.empty((self.N, 2), dtype=np.float64)
        if np.all(self.u_prev_seq == 0.0):
            u_init[:, 0] = np.clip(refs[:, 3], V_CMD_MIN, V_CMD_MAX)
            u_init[:, 1] = np.clip(refs[:, 4], -W_CMD_MAX, W_CMD_MAX)
        else:
            u_init[:-1] = self.u_prev_seq[1:]
            u_init[-1] = [
                float(np.clip(refs[-1, 3], V_CMD_MIN, V_CMD_MAX)),
                float(np.clip(refs[-1, 4], -W_CMD_MAX, W_CMD_MAX)),
            ]

        prev_v, prev_w = float(self.prev_u[0]), float(self.prev_u[1])
        dt = self.dt
        al = self.alpha_act
        arena_lim = ARENA_HALF_M - 0.06
        N = self.N

        def cost_and_grad(u_flat: np.ndarray) -> Tuple[float, np.ndarray]:
            xs = [0.0] * (N + 1)
            ys = [0.0] * (N + 1)
            ths = [0.0] * (N + 1)
            vas = [0.0] * (N + 1)
            was = [0.0] * (N + 1)
            xs[0], ys[0], ths[0], vas[0], was[0] = x0, y0, th0, v0, w0

            total = 0.0
            grads = np.zeros(2 * N, dtype=np.float64)
            pv, pw = prev_v, prev_w

            # Forward rollout with 1st-order actuator lag
            dth_cache = [0.0] * N
            ex_cache = [0.0] * N
            ey_cache = [0.0] * N
            eth_cache = [0.0] * N
            ct_cache = [0.0] * N
            st_cache = [0.0] * N

            for k in range(N):
                vc = float(u_flat[2 * k])
                wc = float(u_flat[2 * k + 1])
                va = vas[k] + al * (vc - vas[k])
                wa = was[k] + al * (wc - was[k])
                vas[k + 1] = va
                was[k + 1] = wa

                th_n = wrap_angle(ths[k] + wa * dt)
                ct = math.cos(th_n)
                st = math.sin(th_n)
                x_n = xs[k] + va * ct * dt
                y_n = ys[k] + va * st * dt
                xs[k + 1] = x_n
                ys[k + 1] = y_n
                ths[k + 1] = th_n
                ct_cache[k] = ct
                st_cache[k] = st

                xr, yr, thr, vr, wr = refs[k]
                dx, dy = xr - x_n, yr - y_n
                ex = ct * dx + st * dy
                ey = -st * dx + ct * dy
                eth = wrap_angle(thr - th_n)
                ex_cache[k], ey_cache[k], eth_cache[k] = ex, ey, eth

                sw = 1.0 if k < N - 1 else 2.0
                total += sw * (28.0 * ex * ex + 48.0 * ey * ey + 10.0 * eth * eth)
                total += 1.00 * (vc - vr) ** 2 + 0.35 * (wc - wr) ** 2
                total += 3.50 * (vc - pv) ** 2 + 1.10 * (wc - pw) ** 2

                ox = max(0.0, abs(x_n) - arena_lim)
                oy = max(0.0, abs(y_n) - arena_lim)
                if ox > 0.0:
                    total += 4000.0 * ox * ox
                if oy > 0.0:
                    total += 4000.0 * oy * oy
                pv, pw = vc, wc

            # Exact reverse-mode autodiff through the 8-step rollout
            gx, gy, gth, gva, gwa = 0.0, 0.0, 0.0, 0.0, 0.0
            g_next_vc, g_next_wc = 0.0, 0.0
            for k in range(N - 1, -1, -1):
                vc = float(u_flat[2 * k])
                wc = float(u_flat[2 * k + 1])
                xr, yr, thr, vr, wr = refs[k]
                pv_k = prev_v if k == 0 else float(u_flat[2 * (k - 1)])
                pw_k = prev_w if k == 0 else float(u_flat[2 * (k - 1) + 1])

                sw = 1.0 if k < N - 1 else 2.0
                ct, st = ct_cache[k], st_cache[k]
                ex, ey, eth = ex_cache[k], ey_cache[k], eth_cache[k]

                g_ex = 2.0 * sw * 28.0 * ex
                g_ey = 2.0 * sw * 48.0 * ey
                g_eth = 2.0 * sw * 10.0 * eth

                # ex = ct*(xr-x) + st*(yr-y), ey = -st*(xr-x) + ct*(yr-y)
                gx_cur = gx - ct * g_ex + st * g_ey
                gy_cur = gy - st * g_ex - ct * g_ey
                gth_cur = gth + ey * g_ex - ex * g_ey - g_eth

                x_n, y_n = xs[k + 1], ys[k + 1]
                if abs(x_n) > arena_lim:
                    ox = abs(x_n) - arena_lim
                    gx_cur += 8000.0 * ox * (1.0 if x_n > 0.0 else -1.0)
                if abs(y_n) > arena_lim:
                    oy = abs(y_n) - arena_lim
                    gy_cur += 8000.0 * oy * (1.0 if y_n > 0.0 else -1.0)

                va_n = vas[k + 1]
                gva_n = gva + (ct * gx_cur + st * gy_cur) * dt
                gth_n_total = gth_cur + (-va_n * st * gx_cur + va_n * ct * gy_cur) * dt

                gwa_n = gwa + gth_n_total * dt
                gth = gth_n_total

                # Actuator lag update: va_n = (1-al)*vas[k] + al*vc
                g_vc = 2.00 * (vc - vr) + 7.00 * (vc - pv_k) + g_next_vc + al * gva_n
                g_wc = 0.70 * (wc - wr) + 2.20 * (wc - pw_k) + g_next_wc + al * gwa_n
                grads[2 * k] = g_vc
                grads[2 * k + 1] = g_wc

                g_next_vc = -7.00 * (vc - pv_k)
                g_next_wc = -2.20 * (wc - pw_k)
                gva = (1.0 - al) * gva_n
                gwa = (1.0 - al) * gwa_n
                gx = gx_cur
                gy = gy_cur

            return total, grads

        res = minimize(
            cost_and_grad,
            u_init.ravel(),
            method="SLSQP",
            jac=True,
            bounds=self.bounds,
            options={"maxiter": self.maxiter, "ftol": 1e-4, "disp": False},
        )
        opt_seq = np.asarray(res.x, dtype=np.float64).reshape(self.N, 2)
        self.u_prev_seq = opt_seq
        v_cmd = float(np.clip(opt_seq[0, 0], V_CMD_MIN, V_CMD_MAX))
        w_cmd = float(np.clip(opt_seq[0, 1], -W_CMD_MAX, W_CMD_MAX))
        self.prev_u[:] = (v_cmd, w_cmd)
        return v_cmd, w_cmd


class RobustAdaptiveSMC:
    """Coupled Sliding Mode Controller with tanh boundary layer & adaptive yaw disturbance comp."""

    def __init__(self, c_y: float = 4.2, k_s1: float = 2.4, k_s2: float = 2.8, phi_s: float = 0.14) -> None:
        self.c_y = float(c_y)
        self.k_s1 = float(k_s1)
        self.k_s2 = float(k_s2)
        self.phi_s = float(phi_s)
        self.d_hat_w = 0.0

    def reset(self) -> None:
        self.d_hat_w = 0.0

    def compute(
        self,
        traj: ReferenceTrajectory,
        t_sec: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs: float = 0.0,
        w_obs: float = 0.0,
        dt: float = 0.05,
    ) -> Tuple[float, float]:
        xr, yr, thr, vr, wr = traj.query(t_sec + BS_DELAY_COMP_S)
        kap_max = multi_horizon_curvature(traj, t_sec)
        vr_mod = modulate_speed_by_curvature(vr, kap_max)

        c, s = math.cos(theta_obs), math.sin(theta_obs)
        dx, dy = xr - x_obs, yr - y_obs
        ex = c * dx + s * dy
        ey = -s * dx + c * dy
        eth = wrap_angle(thr - theta_obs)

        # Sliding surfaces: s1 tracks longitudinal error, s2 couples lateral + heading errors
        s1 = ex
        s2 = eth + self.c_y * vr_mod * ey

        self.d_hat_w = float(np.clip(self.d_hat_w + 0.18 * math.tanh(s2 / self.phi_s) * dt, -0.45, 0.45))

        v_cmd = vr_mod * max(0.0, math.cos(eth)) + self.k_s1 * s1 + 0.10 * math.tanh(s1 / 0.04)
        w_cmd = (
            wr
            + max(0.12, vr_mod) * 18.0 * ey
            + self.k_s2 * s2
            + 0.75 * math.tanh(s2 / self.phi_s)
            + self.d_hat_w
        )
        return float(np.clip(v_cmd, V_CMD_MIN, V_CMD_MAX)), float(np.clip(w_cmd, -W_CMD_MAX, W_CMD_MAX))
