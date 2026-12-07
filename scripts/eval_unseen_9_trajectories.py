"""Independent Zero-Shot Generalization Benchmark on 9 Unseen C2 Trajectories.

Compares:
  1. Base Law Only (act = [0, 0])
  2. 74M (archive_74M/best_sub1cm_74M.zip)
  3. 88M_Best (archive_88M/best_sub1cm_88M.zip)

Does NOT modify any tracked codebase modules.
"""

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import envs.mobile_robot_tracking_env as env_mod
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from envs.trajectories import ReferenceTrajectory, TrajectorySpec


UNSEEN_9_NAMES = (
    "Lissajous_2x3",
    "Rose_4",
    "Spiral_Smooth",
    "Slalom_Sin",
    "Teardrop",
    "Rounded_Triangle",
    "Stadium_Oval",
    "Asym_Clover",
    "Double_Chicane",
)


def _periodic_smooth(x: np.ndarray, y: np.ndarray, half_win: int = 18, passes: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Apply zero-phase periodic Hann smoothing so closed curves are C2-smooth everywhere."""
    w = np.hanning(2 * half_win + 1)
    w /= np.sum(w)
    xo, yo = x.copy(), y.copy()
    for _ in range(passes):
        xp = np.concatenate([xo[-half_win:], xo, xo[:half_win]])
        yp = np.concatenate([yo[-half_win:], yo, yo[:half_win]])
        xo = np.convolve(xp, w, mode="valid")
        yo = np.convolve(yp, w, mode="valid")
    return xo, yo


def sample_unseen_9(traj_type: str, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (x, y) samples in [-0.35, 0.35] m for the 9 unseen C2 trajectories."""
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)

    if traj_type == "Lissajous_2x3":
        xr = 0.30 * np.sin(2.0 * t)
        yr = 0.28 * np.sin(3.0 * t)
    elif traj_type == "Rose_4":
        r = 0.32 * np.cos(2.0 * t)
        xr = r * np.cos(t)
        yr = r * np.sin(t)
    elif traj_type == "Spiral_Smooth":
        r = 0.20 + 0.11 * np.cos(t)
        th = 2.0 * t
        xr = r * np.cos(th)
        yr = r * np.sin(th)
    elif traj_type == "Slalom_Sin":
        xr = 0.32 * np.cos(t)
        yr = 0.20 * np.sin(t) + 0.085 * np.sin(5.0 * t)
    elif traj_type == "Teardrop":
        xr = 0.31 * np.cos(t)
        yr = 0.28 * np.sin(t) * (0.60 - 0.36 * np.cos(t))
    elif traj_type == "Rounded_Triangle":
        verts = np.array([
            [0.33 * math.cos(0.0), 0.33 * math.sin(0.0)],
            [0.33 * math.cos(2.0 * math.pi / 3.0), 0.33 * math.sin(2.0 * math.pi / 3.0)],
            [0.33 * math.cos(4.0 * math.pi / 3.0), 0.33 * math.sin(4.0 * math.pi / 3.0)],
        ])
        per_edge = n // 3
        pts = []
        for k in range(3):
            p0, p1 = verts[k], verts[(k + 1) % 3]
            m = per_edge if k < 2 else (n - 2 * per_edge)
            u = np.linspace(0.0, 1.0, m, endpoint=False)[:, None]
            pts.append((1.0 - u) * p0 + u * p1)
        poly = np.vstack(pts)
        xr, yr = _periodic_smooth(poly[:, 0], poly[:, 1], half_win=48, passes=3)
    elif traj_type == "Stadium_Oval":
        a = 0.18
        r = 0.15
        perim = 4.0 * a + 2.0 * math.pi * r
        s = np.linspace(0.0, perim, n, endpoint=False)
        c0 = 2.0 * a
        c1 = c0 + math.pi * r
        c2 = c1 + 2.0 * a
        a1 = -0.5 * math.pi + (s - c0) / r
        a3 = 0.5 * math.pi + (s - c2) / r
        conds = [s < c0, s < c1, s < c2]
        xr = np.select(conds, [-a + s, a + r * np.cos(a1), a - (s - c1)], default=-a + r * np.cos(a3))
        yr = np.select(conds, [np.full(n, -r), r * np.sin(a1), np.full(n, r)], default=r * np.sin(a3))
        xr, yr = _periodic_smooth(xr, yr, half_win=16, passes=2)
    elif traj_type == "Asym_Clover":
        r = 0.195 + 0.085 * np.cos(3.0 * t) + 0.045 * np.cos(t + 0.3)
        xr = r * np.cos(t)
        yr = r * np.sin(t)
    elif traj_type == "Double_Chicane":
        n_top = n // 2
        n_arc1 = n // 8
        n_bot = n // 4
        n_arc2 = n - n_top - n_arc1 - n_bot
        x_top = np.linspace(-0.22, 0.22, n_top, endpoint=False)
        y_top = 0.16 + 0.065 * np.sin(4.0 * math.pi * (x_top + 0.22) / 0.44)
        ang1 = np.linspace(0.5 * math.pi, -0.5 * math.pi, n_arc1, endpoint=False)
        x_a1 = 0.22 + 0.11 * np.cos(ang1)
        y_a1 = 0.0 + 0.16 * np.sin(ang1)
        x_bot = np.linspace(0.22, -0.22, n_bot, endpoint=False)
        y_bot = np.full(n_bot, -0.16)
        ang2 = np.linspace(-0.5 * math.pi, -1.5 * math.pi, n_arc2, endpoint=False)
        x_a2 = -0.22 + 0.11 * np.cos(ang2)
        y_a2 = 0.0 + 0.16 * np.sin(ang2)
        xr = np.concatenate([x_top, x_a1, x_bot, x_a2])
        yr = np.concatenate([y_top, y_a1, y_bot, y_a2])
        xr, yr = _periodic_smooth(xr, yr, half_win=24, passes=3)
    else:
        raise ValueError(f"Unknown unseen traj: {traj_type}")

    max_ext = max(float(np.max(np.abs(xr))), float(np.max(np.abs(yr))))
    if max_ext > 0.34:
        s_fac = 0.34 / max_ext
        xr = xr * s_fac
        yr = yr * s_fac
    return xr, yr


class UnseenReferenceTrajectory(ReferenceTrajectory):
    """ReferenceTrajectory subclass supporting the 9 unseen C2 geometries."""

    @staticmethod
    def _sample_parametric(spec: TrajectorySpec, n: int) -> Tuple[np.ndarray, np.ndarray]:
        if spec.traj_type in UNSEEN_9_NAMES:
            return sample_unseen_9(spec.traj_type, n)
        return ReferenceTrajectory._sample_parametric(spec, n)


def eval_single(
    traj_name: str,
    model: PPO | None,
    vec_norm: VecNormalize | None,
    seed: int,
    stress: bool = False,
) -> Dict[str, float]:
    sc = {
        "traj_type": traj_name,
        "scale_x": 0.28,
        "scale_y": 0.28,
        "center_x": 0.0,
        "center_y": 0.0,
        "v_nom": 0.32,
        "reverse": False,
        "phase_offset": 0.0,
        "slip_depth": 0.08 if stress else 0.05,
        "cam_delay_s": 0.04,
        "load_kg": 0.5 if stress else 0.4,
        "deadzone_pwm": 4.0,
        "rf_p_drop": 0.04 if stress else 0.02,
        "cam_p_drop": 0.03 if stress else 0.02,
        "motor_lag_s": 0.07 if stress else 0.05,
        "lat_slip_coeff": 0.03 if stress else 0.02,
        "forced_blackout_steps": (90, 210) if stress else (),
        "forced_blackout_dur_s": 0.25,
        "init_pos_err_m": 0.0,
        "init_ang_err_rad": 0.0,
    }
    orig_ref_cls = env_mod.ReferenceTrajectory
    env_mod.ReferenceTrajectory = UnseenReferenceTrajectory
    try:
        env = MobileRobotTrackingEnv(
            max_episode_steps=350,
            fixed_scenario=sc,
            ang_spike_prob=0.015 if stress else 0.0,
            alpha_bs=1.0,
            enable_cbf=True,
            seed=seed,
        )
        obs, _ = env.reset(seed=seed)
        max_k = float(np.max(env.traj.abs_kappa))
        ctes: List[float] = []
        dus: List[float] = []
        oob = 0.0
        for _ in range(350):
            if model is None or vec_norm is None:
                act = np.zeros(2, dtype=np.float32)
            else:
                n_obs = vec_norm.normalize_obs(obs[None, :])
                act_p, _ = model.predict(n_obs, deterministic=True)
                act = act_p[0]
            obs, _, term, trunc, info = env.step(act)
            ctes.append(float(info["cte_cm"]))
            dus.append(float(info["du_norm"]))
            if info.get("out_of_bounds", False):
                oob = 100.0
            if term or trunc:
                break
        env.close()
    finally:
        env_mod.ReferenceTrajectory = orig_ref_cls

    return {
        "rmse_cm": float(np.sqrt(np.mean(np.square(ctes)))),
        "max_cm": float(np.max(ctes)),
        "du": float(np.mean(dus)),
        "oob_pct": oob,
        "max_kappa": max_k,
    }


def main() -> None:
    w_dir = Path(r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl")

    dv74 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vn74 = VecNormalize.load(str(w_dir / "archive_74M" / "vec_normalize_74M.pkl"), dv74)
    vn74.training = False
    vn74.norm_reward = False
    m74 = PPO.load(str(w_dir / "archive_74M" / "best_sub1cm_74M.zip"), device="cpu")

    dv88 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vn88 = VecNormalize.load(str(w_dir / "archive_88M" / "vec_normalize_88M.pkl"), dv88)
    vn88.training = False
    vn88.norm_reward = False
    m88 = PPO.load(str(w_dir / "archive_88M" / "best_sub1cm_88M.zip"), device="cpu")

    models = [
        ("BaseLaw", None, None),
        ("74M", m74, vn74),
        ("88M_Best", m88, vn88),
    ]

    results: Dict[str, Dict[str, Dict[str, float]]] = {name: {} for name in UNSEEN_9_NAMES}
    stress_oob: Dict[str, Dict[str, float]] = {name: {} for name in UNSEEN_9_NAMES}

    for idx, tname in enumerate(UNSEEN_9_NAMES):
        sd = 5100 + idx
        for mname, mod, vn in models:
            results[tname][mname] = eval_single(tname, mod, vn, seed=sd, stress=False)
            stress_oob[tname][mname] = eval_single(tname, mod, vn, seed=sd + 100, stress=True)["oob_pct"]

    dv74.close()
    dv88.close()

    header = (
        f"{'Trajectory':18s} | {'k_max':>5s} | "
        f"{'Base RMSE/Max/du':>19s} | {'74M RMSE/Max/du':>19s} | {'88M RMSE/Max/du':>19s} | {'OOB(Std/Str)':>12s}"
    )
    print("\n" + header)
    print("-" * len(header))

    agg = {mname: {"rmse": [], "max": [], "du": [], "oob": [], "oob_s": []} for mname, _, _ in models}
    for tname in UNSEEN_9_NAMES:
        kmax = results[tname]["BaseLaw"]["max_kappa"]
        parts = []
        oobs = []
        for mname, _, _ in models:
            r = results[tname][mname]
            agg[mname]["rmse"].append(r["rmse_cm"])
            agg[mname]["max"].append(r["max_cm"])
            agg[mname]["du"].append(r["du"])
            agg[mname]["oob"].append(r["oob_pct"])
            agg[mname]["oob_s"].append(stress_oob[tname][mname])
            parts.append(f"{r['rmse_cm']:5.3f}/{r['max_cm']:5.2f}/{r['du']:.4f}")
            oobs.append(f"{int(r['oob_pct']>0)}/{int(stress_oob[tname][mname]>0)}")
        print(f"{tname:18s} | {kmax:5.1f} | {parts[0]:>19s} | {parts[1]:>19s} | {parts[2]:>19s} | {' '.join(oobs):>12s}")

    print("-" * len(header))
    m_parts = []
    for mname, _, _ in models:
        m_parts.append(
            f"{np.mean(agg[mname]['rmse']):5.3f}/{np.mean(agg[mname]['max']):5.2f}/{np.mean(agg[mname]['du']):.4f}"
        )
    print(f"{'MEAN (9 Unseen)':18s} | {'--':>5s} | {m_parts[0]:>19s} | {m_parts[1]:>19s} | {m_parts[2]:>19s} | "
          f"OOB%={np.mean(agg['BaseLaw']['oob']):.0f}/{np.mean(agg['74M']['oob']):.0f}/{np.mean(agg['88M_Best']['oob']):.0f}")
    print(
        f"Stress OOB% (2x250ms blackout+slip+spike): "
        f"Base={np.mean(agg['BaseLaw']['oob_s']):.1f}%, "
        f"74M={np.mean(agg['74M']['oob_s']):.1f}%, "
        f"88M_Best={np.mean(agg['88M_Best']['oob_s']):.1f}%"
    )


if __name__ == "__main__":
    main()
