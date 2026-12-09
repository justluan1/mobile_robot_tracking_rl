"""Benchmark & 45s comparison video renderer: Base Law vs MM2M (v2.0) vs MM2M + 4-Layer Enhancer."""

import importlib
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import envs.mobile_robot_tracking_env as env_mod
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from models.onnx_controller import OnnxTrackingController
from models.parallel_enhancer import ParallelEnhancerConfig
from models.physics_residual_core import HALF_AXLE_M

_u9 = importlib.import_module("scripts.eval_unseen_9_trajectories")
UnseenReferenceTrajectory = _u9.UnseenReferenceTrajectory
_r105 = importlib.import_module("scripts.render_105m_videos")


def rollout_onnx(
    scenario: Dict[str, Any],
    ctrl: Optional[OnnxTrackingController],
    steps: int = 900,
    seed: int = 4200,
    ang_spike_prob: float = 0.0,
) -> Dict[str, Any]:
    """Run deterministic closed-loop rollout via 20 Hz OnnxTrackingController (or Base Law if ctrl=None)."""
    orig_ref = env_mod.ReferenceTrajectory
    env_mod.ReferenceTrajectory = UnseenReferenceTrajectory
    try:
        env = MobileRobotTrackingEnv(
            max_episode_steps=steps,
            fixed_scenario=scenario,
            ang_spike_prob=ang_spike_prob,
            alpha_bs=1.0,
            enable_cbf=True,
            seed=seed,
        )
        env.reset(seed=seed)
        if ctrl is not None:
            ctrl.reset()
        assert env.traj is not None
        ref_x = env.traj.x * 100.0
        ref_y = env.traj.y * 100.0

        t_arr, x_arr, y_arr, th_arr, cte_arr = [], [], [], [], []
        blk_arr, oob_arr = [], []
        vl_ref_arr, vr_ref_arr, vl_act_arr, vr_act_arr = [], [], [], []

        for _ in range(steps):
            s_akf = env.core.s_prev if env.core.s_prev is not None else 0.0
            vl_r, vr_r, _, _ = env.core.compute_wheel_velocity_profile(
                env.traj, env.core.t_ref, s_akf, dt=env.dt_outer
            )
            if ctrl is None:
                _, _, term, trunc, info = env.step(np.zeros(2, dtype=np.float32))
            else:
                v_cm, w_rad = ctrl.step_from_akf_telemetry(
                    x_cm=env._akf_x * 100.0,
                    y_cm=env._akf_y * 100.0,
                    phi_deg=float(np.degrees(env._akf_th)),
                    vx_cms=env._akf_vx * 100.0,
                    vy_cms=env._akf_vy * 100.0,
                    w_rads=env._akf_w,
                    traj=env.traj,
                    t_sec=env._t_sec,
                    cam_stale=(env._missed_cam_frames > 0),
                )
                _, _, term, trunc, info = env.step_vw(v_cm / 100.0, w_rad)

            t_arr.append(float(info["t_sec"]))
            x_arr.append(float(info["x_true"]) * 100.0)
            y_arr.append(float(info["y_true"]) * 100.0)
            th_arr.append(float(info["theta_true"]))
            cte_arr.append(float(info["cte_cm"]))
            blk_arr.append(bool(info.get("cam_blackout", False)))
            oob_arr.append(bool(info.get("out_of_bounds", False)))
            vl_ref_arr.append(vl_r * 100.0)
            vr_ref_arr.append(vr_r * 100.0)
            vl_act_arr.append((env._v_true - HALF_AXLE_M * env._w_true) * 100.0)
            vr_act_arr.append((env._v_true + HALF_AXLE_M * env._w_true) * 100.0)
            if term or trunc:
                break
        env.close()
    finally:
        env_mod.ReferenceTrajectory = orig_ref

    return {
        "ref_x": ref_x,
        "ref_y": ref_y,
        "t": np.asarray(t_arr, dtype=np.float64),
        "x": np.asarray(x_arr, dtype=np.float64),
        "y": np.asarray(y_arr, dtype=np.float64),
        "theta": np.asarray(th_arr, dtype=np.float64),
        "cte_cm": np.asarray(cte_arr, dtype=np.float64),
        "blackout": np.asarray(blk_arr, dtype=bool),
        "oob": np.asarray(oob_arr, dtype=bool),
        "vl_ref": np.asarray(vl_ref_arr, dtype=np.float64),
        "vr_ref": np.asarray(vr_ref_arr, dtype=np.float64),
        "vl_act": np.asarray(vl_act_arr, dtype=np.float64),
        "vr_act": np.asarray(vr_act_arr, dtype=np.float64),
    }


def _metrics(r: Dict[str, Any]) -> str:
    cte = r["cte_cm"]
    rmse = float(np.sqrt(np.mean(cte ** 2)))
    p95 = float(np.percentile(cte, 95))
    mx = float(np.max(cte))
    whl = float(np.sqrt(0.5 * np.mean((r["vl_act"] - r["vl_ref"]) ** 2 + (r["vr_act"] - r["vr_ref"]) ** 2)))
    oob = int(np.any(r["oob"]))
    return f"RMSE={rmse:.3f} P95={p95:.2f} Max={mx:.2f} Whl={whl:.2f} oob={oob}"


def main() -> None:
    onnx_path = PROJECT_ROOT / "models" / "tracking_policy.onnx"
    out_dir = PROJECT_ROOT / "outputs" / "videos" / "mm2m_4layer_45s"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctrl_mm2m = OnnxTrackingController(onnx_path, enhancer_config=None)
    ctrl_enh = OnnxTrackingController(onnx_path, enhancer_config=ParallelEnhancerConfig())

    base_sc = {
        "center_x": 0.0,
        "center_y": 0.0,
        "v_nom": 0.32,
        "reverse": False,
        "phase_offset": 0.0,
        "slip_depth": 0.06,
        "cam_delay_s": 0.04,
        "load_kg": 0.4,
        "deadzone_pwm": 4.0,
        "rf_p_drop": 0.02,
        "cam_p_drop": 0.02,
        "motor_lag_s": 0.05,
        "lat_slip_coeff": 0.04,
        "init_pos_err_m": 0.0,
        "init_ang_err_rad": 0.0,
    }

    specs = [
        ("01_circle_mm2m_4l.mp4", "01. Circle (slip=0.04, dz=4.0) — Base vs MM2M vs MM2M+4Layer", {**base_sc, "traj_type": "circle", "scale_x": 0.27, "scale_y": 0.27}, 4201, 0.0),
        ("02_butterfly_mm2m_4l.mp4", "02. Butterfly (slip=0.04, dz=4.0) — Base vs MM2M vs MM2M+4Layer", {**base_sc, "traj_type": "butterfly", "scale_x": 0.27, "scale_y": 0.27}, 4200, 0.0),
        ("03_rounded_rect_mm2m_4l.mp4", "03. Rounded_Rect (slip=0.04, dz=4.0) — Base vs MM2M vs MM2M+4Layer", {**base_sc, "traj_type": "rounded_rect", "scale_x": 0.29, "scale_y": 0.29}, 4203, 0.0),
        ("04_eight_mm2m_4l.mp4", "04. Eight (R_min=5.3cm, slip=0.04) — Base vs MM2M vs MM2M+4Layer", {**base_sc, "traj_type": "eight", "scale_x": 0.27, "scale_y": 0.27}, 4202, 0.0),
        ("05_chicane_slalom_mm2m_4l.mp4", "05. Chicane Slalom (slip=0.04) — Base vs MM2M vs MM2M+4Layer", {**base_sc, "traj_type": "chicane_slalom", "scale_x": 0.27, "scale_y": 0.27}, 4204, 0.0),
        ("06_spiral_stress_mm2m_4l.mp4", "06. Spiral_Smooth Stress (2x250ms Blackout) — Base vs MM2M vs MM2M+4Layer", {**base_sc, "traj_type": "Spiral_Smooth", "scale_x": 0.28, "scale_y": 0.28, "forced_blackout_steps": (180, 540), "forced_blackout_dur_s": 0.25}, 5202, 0.015),
    ]

    for fname, title, sc, sd, spk in specs:
        rb = rollout_onnx(sc, None, steps=900, seed=sd, ang_spike_prob=spk)
        rmm = rollout_onnx(sc, ctrl_mm2m, steps=900, seed=sd, ang_spike_prob=spk)
        ren = rollout_onnx(sc, ctrl_enh, steps=900, seed=sd, ang_spike_prob=spk)

        out_p = out_dir / fname
        _r105.render_light_15s_video(
            title,
            rb,
            rmm,
            ren,
            out_p,
            fps=20,
            width_px=1560,
            height_px=800,
            label_a="MM2M (v2.0)",
            label_b="MM2M + 4-Layer",
            short_a="MM2M",
            short_b="MM2M+4L",
        )
        cap = cv2.VideoCapture(str(out_p))
        n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        gw = ctrl_enh.enhancer.steering_gain_hat if ctrl_enh.enhancer is not None else 1.0
        print(
            f"[Rendered] {fname} ({n_f}f @ {fps_v:.0f}fps, g_w={gw:.3f}) | "
            f"Base: {_metrics(rb)} | MM2M: {_metrics(rmm)} | MM2M+4L: {_metrics(ren)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
