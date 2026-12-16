"""Reproducible Benchmark: Classical Controllers (NMPC, SMC, Backstepping, Kanayama) & 4-Layer v3.0 Ablation."""

import importlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import envs.mobile_robot_tracking_env as env_mod
from controllers.advanced_baselines import BacksteppingController, NMPCTracker, RobustAdaptiveSMC
from envs.baseline_controllers import MobileRobotBaselineController
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from models.onnx_controller import OnnxTrackingController
from models.parallel_enhancer import ParallelEnhancerConfig

_u9 = importlib.import_module("scripts.eval_unseen_9_trajectories")
UnseenReferenceTrajectory = _u9.UnseenReferenceTrajectory
_ev = importlib.import_module("scripts.eval_mm2m_parallel_4layers")


def rollout_classical(
    kind: str,
    scenario: Dict[str, Any],
    steps: int = 900,
    seed: int = 4200,
    ang_spike_prob: float = 0.0,
) -> Tuple[float, float, int, float]:
    """Run closed-loop rollout for a classical baseline; return (rmse_cm, max_cte_cm, oob, avg_ms)."""
    if kind == "kanayama":
        ctrl: Any = MobileRobotBaselineController(mode="kanayama", use_cam=True)
    elif kind == "backstepping":
        ctrl = BacksteppingController()
    elif kind == "smc":
        ctrl = RobustAdaptiveSMC()
    elif kind == "nmpc":
        ctrl = NMPCTracker(horizon=8, dt=0.05, maxiter=15, tau_act=0.14)
    else:
        raise ValueError(f"Unknown classical controller: {kind}")

    orig_ref = env_mod.ReferenceTrajectory
    env_mod.ReferenceTrajectory = UnseenReferenceTrajectory
    ctes: List[float] = []
    oob = 0
    t_compute = 0.0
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
        ctrl.reset()
        assert env.traj is not None

        for _ in range(steps):
            xo, yo, tho = env.get_observed_pose()
            t0 = time.perf_counter()
            if kind == "kanayama":
                xr, yr, thr, vr, wr = env.traj.query(env._t_sec)
                vc, wc = ctrl.compute(xr, yr, thr, vr, wr, xo, yo, tho, dt=0.05)
            else:
                v_obs = math.cos(env._akf_th) * env._akf_vx + math.sin(env._akf_th) * env._akf_vy
                vc, wc = ctrl.compute(env.traj, env._t_sec, xo, yo, tho, v_obs=v_obs, w_obs=env._akf_w)
            t_compute += time.perf_counter() - t0
            _, _, term, trunc, info = env.step_vw(vc, wc)
            ctes.append(float(info["cte_cm"]))
            if bool(info.get("out_of_bounds", False)):
                oob = 1
            if term or trunc:
                break
        env.close()
    finally:
        env_mod.ReferenceTrajectory = orig_ref

    arr = np.asarray(ctes, dtype=np.float64)
    avg_ms = (t_compute * 1000.0) / max(1, len(ctes))
    return float(np.sqrt(np.mean(arr ** 2))), float(np.max(arr)), oob, avg_ms


def eval_onnx_variant(
    onnx_path: Path,
    cfg: Any,
    scenario: Dict[str, Any],
    steps: int,
    seed: int,
    ang_spike_prob: float,
) -> Tuple[float, float, int, float]:
    ctrl = OnnxTrackingController(onnx_path, enhancer_config=cfg) if cfg != "base" else None
    t0 = time.perf_counter()
    r = _ev.rollout_onnx(scenario, ctrl, steps=steps, seed=seed, ang_spike_prob=ang_spike_prob)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(r["cte_cm"]))
    cte = r["cte_cm"]
    return float(np.sqrt(np.mean(cte ** 2))), float(np.max(cte)), int(np.any(r["oob"])), elapsed_ms


def main() -> None:
    onnx_path = PROJECT_ROOT / "models" / "tracking_policy.onnx"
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
        ("Circle", {**base_sc, "traj_type": "circle", "scale_x": 0.27, "scale_y": 0.27}, 4201, 0.0),
        ("Butterfly", {**base_sc, "traj_type": "butterfly", "scale_x": 0.27, "scale_y": 0.27}, 4200, 0.0),
        ("Rounded_Rect", {**base_sc, "traj_type": "rounded_rect", "scale_x": 0.29, "scale_y": 0.29}, 4203, 0.0),
        ("Eight", {**base_sc, "traj_type": "eight", "scale_x": 0.27, "scale_y": 0.27}, 4202, 0.0),
        ("Chicane", {**base_sc, "traj_type": "chicane_slalom", "scale_x": 0.27, "scale_y": 0.27}, 4204, 0.0),
        ("Spiral_Stress", {**base_sc, "traj_type": "Spiral_Smooth", "scale_x": 0.28, "scale_y": 0.28, "forced_blackout_steps": (180, 540), "forced_blackout_dur_s": 0.25}, 5202, 0.015),
    ]

    print("=== TABLE 1: CLASSICAL CONTROLLERS VS MM2M (v2.0) VS v3.0 (45s / 900 steps) ===", flush=True)
    nmpc_ms_all: List[float] = []
    for name, sc, sd, spk in specs:
        res = {}
        for k in ("kanayama", "backstepping", "smc", "nmpc"):
            rmse, mx, oob, ms = rollout_classical(k, sc, steps=900, seed=sd, ang_spike_prob=spk)
            res[k] = f"{rmse:.3f}({mx:.2f},oob={oob})"
            if k == "nmpc":
                nmpc_ms_all.append(ms)
        r_b = eval_onnx_variant(onnx_path, "base", sc, 900, sd, spk)
        r_2 = eval_onnx_variant(onnx_path, None, sc, 900, sd, spk)
        r_3 = eval_onnx_variant(onnx_path, ParallelEnhancerConfig(), sc, 900, sd, spk)
        print(
            f"{name:13s} | Kana={res['kanayama']} | BS={res['backstepping']} | SMC={res['smc']} | "
            f"NMPC={res['nmpc']} | Base={r_b[0]:.3f}({r_b[1]:.2f}) | v2.0={r_2[0]:.3f}({r_2[1]:.2f}) | "
            f"v3.0={r_3[0]:.3f}({r_3[1]:.2f},oob={r_3[2]})",
            flush=True,
        )
    print(f"Avg NMPC compute time: {float(np.mean(nmpc_ms_all)):.3f} ms/step", flush=True)

    print("\n=== TABLE 2A: 4-LAYER ABLATION (Nominal Realistic: lat_slip=0.04, dz=4.0) ===", flush=True)
    ab_cfgs = [
        ("v2.0", None),
        ("+ILC", ParallelEnhancerConfig(enable_ilc=True, enable_gain_cal=False, enable_adaptive_ema=False, enable_anti_stiction=False)),
        ("+GainCal", ParallelEnhancerConfig(enable_ilc=False, enable_gain_cal=True, enable_adaptive_ema=False, enable_anti_stiction=False)),
        ("+EMA", ParallelEnhancerConfig(enable_ilc=False, enable_gain_cal=False, enable_adaptive_ema=True, enable_anti_stiction=False)),
        ("+AntiStic", ParallelEnhancerConfig(enable_ilc=False, enable_gain_cal=False, enable_adaptive_ema=False, enable_anti_stiction=True)),
        ("Full_v3.0", ParallelEnhancerConfig()),
    ]
    for name, sc, sd, spk in specs:
        row = [f"{name:13s}"]
        for label, cfg in ab_cfgs:
            rmse, mx, oob, _ = eval_onnx_variant(onnx_path, cfg, sc, 900, sd, spk)
            row.append(f"{label}={rmse:.3f}({mx:.2f})")
        print(" | ".join(row), flush=True)

    print("\n=== TABLE 2B: 4-LAYER ABLATION (High-Slip Floor Stress: lat_slip=0.18, dz=5.0) ===", flush=True)
    for name, sc, sd, spk in specs:
        sc_slip = {**sc, "lat_slip_coeff": 0.18, "deadzone_pwm": 5.0}
        row = [f"{name:13s}"]
        for label, cfg in ab_cfgs:
            rmse, mx, oob, _ = eval_onnx_variant(onnx_path, cfg, sc_slip, 900, sd, spk)
            row.append(f"{label}={rmse:.3f}({mx:.2f},oob={oob})")
        print(" | ".join(row), flush=True)


if __name__ == "__main__":
    main()
