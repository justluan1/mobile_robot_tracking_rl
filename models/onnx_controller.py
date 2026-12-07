"""Lightweight 32D ONNX Runtime deployment controller using shared Omega PhysicsResidualCore (20 Hz)."""

import math
from pathlib import Path
from typing import Optional, Tuple

import onnxruntime as ort

from envs.mobile_robot_tracking_env import build_tracking_38_actor_obs
from envs.trajectories import ReferenceTrajectory
from models.physics_residual_core import (
    PhysicsResidualCore,
    W_CMD_MAX,
    integrate_arc_state,
    multi_horizon_curvature,
)


class OnnxTrackingController:
    """Fused MPCC Midpoint Backstepping + DOB + 32D ONNX Actor + Predictive Cone CBF (< 0.045 ms/step CPU)."""

    def __init__(self, onnx_path: str | Path) -> None:
        self.onnx_path = Path(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.core = PhysicsResidualCore(alpha_bs=1.0)
        self._dr_pose: Optional[Tuple[float, float, float]] = None

    def reset(self) -> None:
        self.core.reset(alpha_bs=1.0)
        self._dr_pose = None

    def step_from_akf_telemetry(
        self,
        x_cm: float,
        y_cm: float,
        phi_deg: float,
        vx_cms: float,
        vy_cms: float,
        w_rads: float,
        traj: ReferenceTrajectory,
        t_sec: float,
        cam_stale: bool = False,
    ) -> Tuple[float, float]:
        """Compute (v_cmd [cm/s], w_cmd [rad/s]) from AKF telemetry with arc dead-reckoning fallback."""
        if cam_stale and self._dr_pose is not None:
            x_prev, y_prev, th_prev = self._dr_pose
            v_use = float(self.core.prev_cmd[0])
            w_use = float(self.core.prev_cmd[1]) - self.core.d_hat_w
            x_m, y_m, th_rad = integrate_arc_state(x_prev, y_prev, th_prev, v_use, w_use, self.core.dt_outer)
            v_obs_long = v_use
            vx_ms = v_use * math.cos(th_rad)
            vy_ms = v_use * math.sin(th_rad)
            w_eff = w_use
        else:
            x_m = float(x_cm) * 0.01
            y_m = float(y_cm) * 0.01
            th_rad = self.core.clean_phi_rad(phi_deg, w_rads)
            vx_ms = float(vx_cms) * 0.01
            vy_ms = float(vy_cms) * 0.01
            v_obs_long = math.cos(th_rad) * vx_ms + math.sin(th_rad) * vy_ms
            w_eff = float(w_rads)

        self._dr_pose = (x_m, y_m, th_rad)
        t_ref = self.core.t_ref
        s_star, t_star, _, _, _, _, _, _ = self.core.project_spatial_tracked(
            traj, x_m, y_m, t_ref, cam_stale=cam_stale, v_est=v_obs_long, consume_resync=True
        )

        integral_ey_m, kappa_max, _ = self.core.update_telemetry_state(
            x_obs=x_m,
            y_obs=y_m,
            theta_obs=th_rad,
            w_obs=w_eff,
            traj=traj,
            t_sec=t_ref,
            dt=self.core.dt_outer,
            s_star=None,
        )

        wheel_vw_4 = self.core.compute_wheel_velocity_profile(traj, t_ref, s_star, dt=self.core.dt_outer)
        raw_obs = build_tracking_38_actor_obs(
            x_obs=x_m,
            y_obs=y_m,
            theta_obs=th_rad,
            vx_obs=vx_ms,
            vy_obs=vy_ms,
            w_obs=w_eff,
            traj=traj,
            t_sec=t_ref,
            prev_cmd_vw=self.core.prev_cmd,
            integral_ey_m=integral_ey_m,
            kappa_max=kappa_max,
            wheel_vw_4=wheel_vw_4,
            s_star=s_star,
            t_star=t_star,
            arena_half_size_m=self.core.arena_half_m,
            w_cmd_max=W_CMD_MAX,
        )
        residual = self.sess.run(["residual_action"], {"raw_obs": raw_obs[None, :]})[0][0]
        v_cmd_ms, w_cmd_rads = self.core.fuse_and_shield(
            residual_act=residual,
            x_obs=x_m,
            y_obs=y_m,
            theta_obs=th_rad,
            v_obs_long=v_obs_long,
            w_obs=w_eff,
            traj=traj,
            t_sec=t_ref,
            dt=self.core.dt_outer,
            s_star=s_star,
        )
        self.core.record_command(v_cmd_ms, w_cmd_rads)
        self.core.advance_time_ref(traj, s_star, dt=self.core.dt_outer)
        return v_cmd_ms * 100.0, w_cmd_rads
