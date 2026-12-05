"""5-tier benchmark: Safe_Physics_RL_46M vs 40M, NMPC, Backstepping, SMC, Kanayama & Adaptive_PID."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from controllers.advanced_baselines import BacksteppingController, NMPCTracker, RobustAdaptiveSMC
from envs.baseline_controllers import MobileRobotBaselineController
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from envs.trajectories import TRAJECTORY_TYPES, UNSEEN_TRAJECTORY_TYPES
from scripts.curriculum_utils import load_legacy_26_vec_norm


def _compute_settling_time(
    cte_series_cm: List[float], dt: float = 0.05, thresh_cm: float = 1.0, hold_steps: int = 10
) -> Optional[float]:
    n = len(cte_series_cm)
    for i in range(n - hold_steps + 1):
        if all(c < thresh_cm for c in cte_series_cm[i : i + hold_steps]):
            return round(i * dt, 3)
    return None


def eval_episode_rl_46m(
    model: PPO,
    vec_norm: VecNormalize,
    scenario: Dict[str, Any],
    seed: int,
    max_steps: int = 400,
    ang_spike_prob: float = 0.015,
) -> Dict[str, Any]:
    env = MobileRobotTrackingEnv(
        max_episode_steps=max_steps,
        fixed_scenario=scenario,
        ang_spike_prob=ang_spike_prob,
        alpha_bs=1.0,
        enable_cbf=True,
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)
    ctes, poss, herrs, dus = [], [], [], []
    xs, ys, xrs, yrs, ts = [], [], [], [], []
    oob = False
    for _ in range(max_steps):
        n_obs = vec_norm.normalize_obs(obs[None, :])
        act, _ = model.predict(n_obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act[0])
        ctes.append(info["cte_cm"])
        poss.append(info["pos_err_cm"])
        herrs.append(info["heading_err_deg"])
        dus.append(info["du_norm"])
        xs.append(info["x_true"] * 100.0)
        ys.append(info["y_true"] * 100.0)
        xrs.append(info["x_ref"] * 100.0)
        yrs.append(info["y_ref"] * 100.0)
        ts.append(info["t_sec"])
        if info["out_of_bounds"]:
            oob = True
        if term or trunc:
            break
    env.close()
    return {
        "rmse_p_cm": float(np.sqrt(np.mean(np.square(ctes)))),
        "pos_rmse_cm": float(np.sqrt(np.mean(np.square(poss)))),
        "max_cte_cm": float(np.max(ctes)),
        "final_cte_cm": float(ctes[-1]),
        "heading_err_deg": float(np.mean(herrs)),
        "mean_du": float(np.mean(dus)),
        "settling_time_s": _compute_settling_time(ctes, dt=env.dt_outer),
        "out_of_bounds": oob,
        "x": xs,
        "y": ys,
        "xr": xrs,
        "yr": yrs,
        "t": ts,
        "cte_series": ctes,
    }


def eval_episode_rl_40m(
    model: PPO,
    vec_norm_26: VecNormalize,
    scenario: Dict[str, Any],
    seed: int,
    max_steps: int = 400,
    ang_spike_prob: float = 0.015,
) -> Dict[str, Any]:
    env = MobileRobotTrackingEnv(
        max_episode_steps=max_steps,
        fixed_scenario=scenario,
        ang_spike_prob=ang_spike_prob,
        alpha_bs=1.0,
        enable_cbf=True,
        seed=seed,
    )
    env.reset(seed=seed)
    ctes, poss, herrs, dus = [], [], [], []
    xs, ys, xrs, yrs, ts = [], [], [], [], []
    oob = False
    for _ in range(max_steps):
        obs26 = env.get_legacy_26_observation()
        n_obs = vec_norm_26.normalize_obs(obs26[None, :])
        act, _ = model.predict(n_obs, deterministic=True)
        _, _, term, trunc, info = env.step(act[0])
        ctes.append(info["cte_cm"])
        poss.append(info["pos_err_cm"])
        herrs.append(info["heading_err_deg"])
        dus.append(info["du_norm"])
        xs.append(info["x_true"] * 100.0)
        ys.append(info["y_true"] * 100.0)
        xrs.append(info["x_ref"] * 100.0)
        yrs.append(info["y_ref"] * 100.0)
        ts.append(info["t_sec"])
        if info["out_of_bounds"]:
            oob = True
        if term or trunc:
            break
    env.close()
    return {
        "rmse_p_cm": float(np.sqrt(np.mean(np.square(ctes)))),
        "pos_rmse_cm": float(np.sqrt(np.mean(np.square(poss)))),
        "max_cte_cm": float(np.max(ctes)),
        "final_cte_cm": float(ctes[-1]),
        "heading_err_deg": float(np.mean(herrs)),
        "mean_du": float(np.mean(dus)),
        "settling_time_s": _compute_settling_time(ctes, dt=env.dt_outer),
        "out_of_bounds": oob,
        "x": xs,
        "y": ys,
        "xr": xrs,
        "yr": yrs,
        "t": ts,
        "cte_series": ctes,
    }


def eval_episode_controller(
    ctrl_key: str,
    scenario: Dict[str, Any],
    seed: int,
    max_steps: int = 400,
    ang_spike_prob: float = 0.015,
) -> Dict[str, Any]:
    env = MobileRobotTrackingEnv(
        max_episode_steps=max_steps,
        fixed_scenario=scenario,
        ang_spike_prob=ang_spike_prob,
        seed=seed,
    )
    env.reset(seed=seed)

    if ctrl_key == "nmpc":
        ctrl = NMPCTracker(horizon=8, dt=env.dt_outer, maxiter=10)
        kind = "adv"
    elif ctrl_key == "backstepping":
        ctrl = BacksteppingController()
        kind = "adv"
    elif ctrl_key == "smc":
        ctrl = RobustAdaptiveSMC()
        kind = "adv"
    else:
        ctrl = MobileRobotBaselineController(mode=ctrl_key, use_cam=True, cam_pt_offset_cm=0.0)
        kind = "esp"
    ctrl.reset()

    ctes, poss, herrs, dus = [], [], [], []
    xs, ys, xrs, yrs, ts = [], [], [], [], []
    oob = False
    for _ in range(max_steps):
        xo, yo, tho = env.get_observed_pose()
        if kind == "esp":
            xr, yr, thr, vr, wr = env.traj.query(env._t_sec)
            vc, wc = ctrl.compute(xr, yr, thr, vr, wr, xo, yo, tho, dt=env.dt_outer)
        else:
            v_obs = math.cos(tho) * env._akf_vx + math.sin(tho) * env._akf_vy
            vc, wc = ctrl.compute(env.traj, env._t_sec, xo, yo, tho, v_obs=v_obs, w_obs=env._akf_w)
        _, _, term, trunc, info = env.step_vw(vc, wc)
        ctes.append(info["cte_cm"])
        poss.append(info["pos_err_cm"])
        herrs.append(info["heading_err_deg"])
        dus.append(info["du_norm"])
        xs.append(info["x_true"] * 100.0)
        ys.append(info["y_true"] * 100.0)
        xrs.append(info["x_ref"] * 100.0)
        yrs.append(info["y_ref"] * 100.0)
        ts.append(info["t_sec"])
        if info["out_of_bounds"]:
            oob = True
        if term or trunc:
            break
    env.close()
    return {
        "rmse_p_cm": float(np.sqrt(np.mean(np.square(ctes)))),
        "pos_rmse_cm": float(np.sqrt(np.mean(np.square(poss)))),
        "max_cte_cm": float(np.max(ctes)),
        "final_cte_cm": float(ctes[-1]),
        "heading_err_deg": float(np.mean(herrs)),
        "mean_du": float(np.mean(dus)),
        "settling_time_s": _compute_settling_time(ctes, dt=env.dt_outer),
        "out_of_bounds": oob,
        "x": xs,
        "y": ys,
        "xr": xrs,
        "yr": yrs,
        "t": ts,
        "cte_series": ctes,
    }


def aggregate(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    settled = [e["settling_time_s"] for e in eps if e["settling_time_s"] is not None]
    return {
        "rmse_p_cm": round(float(np.mean([e["rmse_p_cm"] for e in eps])), 3),
        "max_cte_cm": round(float(np.mean([e["max_cte_cm"] for e in eps])), 3),
        "worst_max_cte_cm": round(float(np.max([e["max_cte_cm"] for e in eps])), 3),
        "final_cte_cm": round(float(np.mean([e["final_cte_cm"] for e in eps])), 3),
        "heading_err_deg": round(float(np.mean([e["heading_err_deg"] for e in eps])), 3),
        "mean_du": round(float(np.mean([e["mean_du"] for e in eps])), 4),
        "oob_rate_pct": round(100.0 * float(np.mean([1.0 if e["out_of_bounds"] else 0.0 for e in eps])), 2),
        "settled_pct": round(100.0 * len(settled) / max(1, len(eps)), 1),
        "settling_time_s": round(float(np.mean(settled)), 3) if settled else None,
    }


ALL_CONTROLLERS = (
    "Safe_Physics_RL_74M",
    "Safe_Physics_RL_70M",
    "NMPC_Tracker",
    "Backstepping",
    "Robust_Adaptive_SMC",
    "Kanayama",
    "Adaptive_PID",
)


def eval_all_controllers(
    sc: Dict[str, Any],
    seed: int,
    ang_spike_prob: float,
    model_74: PPO,
    vn_74: VecNormalize,
    model_70: PPO,
    vn_70: VecNormalize,
) -> Dict[str, Dict[str, Any]]:
    return {
        "Safe_Physics_RL_74M": eval_episode_rl_46m(model_74, vn_74, sc, seed, ang_spike_prob=ang_spike_prob),
        "Safe_Physics_RL_70M": eval_episode_rl_46m(model_70, vn_70, sc, seed, ang_spike_prob=ang_spike_prob),
        "NMPC_Tracker": eval_episode_controller("nmpc", sc, seed, ang_spike_prob=ang_spike_prob),
        "Backstepping": eval_episode_controller("backstepping", sc, seed, ang_spike_prob=ang_spike_prob),
        "Robust_Adaptive_SMC": eval_episode_controller("smc", sc, seed, ang_spike_prob=ang_spike_prob),
        "Kanayama": eval_episode_controller("kanayama", sc, seed, ang_spike_prob=ang_spike_prob),
        "Adaptive_PID": eval_episode_controller("adaptive_pid", sc, seed, ang_spike_prob=ang_spike_prob),
    }


def plot_46m_report(
    sample_traces: Dict[str, Any],
    blackout_traces: Dict[str, Any],
    full_report: Dict[str, Any],
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(17, 13), dpi=160)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 0.95, 1.05], hspace=0.36, wspace=0.26)

    for col, traj in enumerate(TRAJECTORY_TYPES):
        tr74 = sample_traces[traj]["Safe_Physics_RL_74M"]
        tr70 = sample_traces[traj]["Safe_Physics_RL_70M"]
        trka = sample_traces[traj]["Kanayama"]

        ax_xy = fig.add_subplot(gs[0, col])
        ax_xy.plot(tr74["xr"], tr74["yr"], "k--", linewidth=1.3, label="Reference")
        ax_xy.plot(trka["x"], trka["y"], color="#ef4444", linewidth=1.0, alpha=0.45, label="Kanayama")
        ax_xy.plot(tr70["x"], tr70["y"], color="#f97316", linewidth=1.3, alpha=0.72, label="RL 70M")
        ax_xy.plot(tr74["x"], tr74["y"], color="#059669", linewidth=2.0, label="RL 74M Final")
        ax_xy.set_xlim(-42, 42)
        ax_xy.set_ylim(-42, 42)
        ax_xy.set_aspect("equal", "box")
        ax_xy.set_title(
            f"{traj.upper()} | 74M={tr74['rmse_p_cm']:.2f} vs 70M={tr70['rmse_p_cm']:.2f} cm",
            fontsize=8.8,
            fontweight="bold",
        )
        ax_xy.set_xlabel("X (cm)", fontsize=8)
        ax_xy.set_ylabel("Y (cm)", fontsize=8)
        ax_xy.grid(True, alpha=0.25)
        if col == 0:
            ax_xy.legend(loc="upper right", fontsize=6.6)

        ax_err = fig.add_subplot(gs[1, col])
        ax_err.plot(trka["t"], trka["cte_series"], color="#ef4444", linewidth=1.0, alpha=0.45, label="Kanayama")
        ax_err.plot(tr70["t"], tr70["cte_series"], color="#f97316", linewidth=1.2, alpha=0.72, label="RL 70M")
        ax_err.plot(tr74["t"], tr74["cte_series"], color="#059669", linewidth=1.6, label="RL 74M Final")
        ax_err.axhline(0.80, color="#7c3aed", linestyle=":", linewidth=1.2, label="0.80 cm Target")
        ax_err.set_ylim(0.0, min(14.0, max(2.2, max(trka["cte_series"]) * 1.1)))
        ax_err.set_title(f"{traj.upper()} CTE(t)", fontsize=9.0, fontweight="bold")
        ax_err.set_xlabel("Time (s)", fontsize=8)
        ax_err.set_ylabel("CTE |e_y| (cm)", fontsize=8)
        ax_err.grid(True, alpha=0.25)
        if col == 0:
            ax_err.legend(loc="upper right", fontsize=6.6)

    for idx, key_t in enumerate(("butterfly", "rounded_rect")):
        tr74 = blackout_traces[key_t]["Safe_Physics_RL_74M"]
        tr70 = blackout_traces[key_t]["Safe_Physics_RL_70M"]
        ax_b = fig.add_subplot(gs[2, idx])
        ax_b.plot(tr74["t"], tr74["cte_series"], color="#059669", linewidth=1.7, label=f"74M ({tr74['rmse_p_cm']:.2f} cm)")
        ax_b.plot(tr70["t"], tr70["cte_series"], color="#f97316", linewidth=1.3, alpha=0.80, label=f"70M ({tr70['rmse_p_cm']:.2f} cm)")
        ax_b.axvspan(3.0, 3.25, color="#fef08a", alpha=0.6, label="250ms Blind")
        ax_b.axvspan(9.0, 9.25, color="#fef08a", alpha=0.6)
        ax_b.set_title(f"BLACKOUT+SLIP {key_t} CTE(t)", fontsize=8.8, fontweight="bold")
        ax_b.set_xlabel("Time (s)", fontsize=8)
        ax_b.set_ylabel("CTE (cm)", fontsize=8)
        ax_b.grid(True, alpha=0.25)
        ax_b.legend(loc="upper right", fontsize=6.6)

    ax_bar = fig.add_subplot(gs[2, 2:])
    tiers = [
        ("Standard\n(40 eps)", full_report["standard_arena_eval_40eps"]["overall"]),
        ("HW Stress\n(20 eps)", full_report["hardware_imperfection_stress_eval_20eps"]),
        ("Zero-Shot\n(20 eps)", full_report["zeroshot_unseen_trajectories_eval_20eps"]),
        ("Recovery\n(20 eps)", full_report["recovery_stress_eval_20eps"]),
        ("Blackout+Slip\n(20 eps)", full_report["camera_blackout_and_slip_eval_20eps"]),
    ]
    x = np.arange(len(tiers))
    width = 0.21
    v74 = [t[1]["Safe_Physics_RL_74M"]["rmse_p_cm"] for t in tiers]
    v70 = [t[1]["Safe_Physics_RL_70M"]["rmse_p_cm"] for t in tiers]
    vnmp = [t[1]["NMPC_Tracker"]["rmse_p_cm"] for t in tiers]
    vka = [t[1]["Kanayama"]["rmse_p_cm"] for t in tiers]
    ax_bar.bar(x - 1.5 * width, v74, width, label="RL 74M Final", color="#059669")
    ax_bar.bar(x - 0.5 * width, v70, width, label="RL 70M", color="#f97316")
    ax_bar.bar(x + 0.5 * width, vnmp, width, label="NMPC", color="#2563eb")
    ax_bar.bar(x + 1.5 * width, vka, width, label="Kanayama", color="#ef4444")
    ax_bar.axhline(0.80, color="#7c3aed", linestyle="--", linewidth=1.2, label="0.80 cm Target")
    for xi, a, b in zip(x, v74, v70):
        ax_bar.text(xi - 1.5 * width, a + 0.08, f"{a:.2f}", ha="center", fontsize=6.5, fontweight="bold")
        ax_bar.text(xi - 0.5 * width, b + 0.08, f"{b:.2f}", ha="center", fontsize=6.5)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([t[0] for t in tiers], fontsize=8.0)
    ax_bar.set_ylabel("Mean rmse_p (cm)", fontsize=8.5)
    ax_bar.set_title("5-Tier Benchmark: RL 74M Final vs 70M, NMPC & Kanayama", fontsize=9.2, fontweight="bold")
    ax_bar.grid(True, axis="y", alpha=0.25)
    ax_bar.legend(loc="upper left", fontsize=6.8)

    ov74 = full_report["standard_arena_eval_40eps"]["overall"]["Safe_Physics_RL_74M"]
    ov70 = full_report["standard_arena_eval_40eps"]["overall"]["Safe_Physics_RL_70M"]
    bk74 = full_report["camera_blackout_and_slip_eval_20eps"]["Safe_Physics_RL_74M"]
    fig.suptitle(
        f"Mobile_Robot_1 74M Final (Anti-Phase-Jump + dk/ds FF + TimeWarp + 6 Procedural Families) | "
        f"Std: 74M={ov74['rmse_p_cm']:.3f} cm (max={ov74['max_cte_cm']:.2f}, du={ov74['mean_du']:.4f}, oob={ov74['oob_rate_pct']:.1f}%) "
        f"vs 70M={ov70['rmse_p_cm']:.3f} cm | Blackout={bk74['rmse_p_cm']:.3f} cm (oob={bk74['oob_rate_pct']:.1f}%)",
        fontsize=9.6,
        fontweight="bold",
    )
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-tier benchmark for 46M Omega Safe Physics RL vs 40M & 5 baselines.")
    parser.add_argument("--weights-dir", type=str, default=r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl")
    args = parser.parse_args()

    wdir = Path(args.weights_dir)
    dv_74 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vec_norm_74 = VecNormalize.load(str(wdir / "vec_normalize_74M.pkl"), dv_74)
    vec_norm_74.training = False
    vec_norm_74.norm_reward = False
    model_74 = PPO.load(str(wdir / "best_sub1cm_74M.zip"), device="cpu")

    dv_70 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vec_norm_70 = VecNormalize.load(str(wdir / "vec_normalize_70M.pkl"), dv_70)
    vec_norm_70.training = False
    vec_norm_70.norm_reward = False
    model_70 = PPO.load(str(wdir / "best_sub1cm_70M.zip"), device="cpu")

    rng = np.random.default_rng(2026)

    # ===== TIER 1: Standard_Arena_Eval (40 eps across 7 controllers) =====
    std_all: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_CONTROLLERS}
    std_by_traj: Dict[str, Any] = {}
    std_by_speed: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "standard_0.18_0.22": {c: [] for c in ALL_CONTROLLERS},
        "high_0.32_0.36": {c: [] for c in ALL_CONTROLLERS},
    }
    sample_traces: Dict[str, Any] = {}
    for traj in TRAJECTORY_TYPES:
        t_eps: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_CONTROLLERS}
        for ep_idx in range(10):
            is_high = ep_idx >= 5
            sp_key = "high_0.32_0.36" if is_high else "standard_0.18_0.22"
            v_nom = float(rng.uniform(0.32, 0.36)) if is_high else float(rng.uniform(0.18, 0.22))
            ep_seed = 5000 + TRAJECTORY_TYPES.index(traj) * 100 + ep_idx
            sc = {
                "traj_type": traj,
                "scale_x": float(rng.uniform(0.24, 0.30)),
                "scale_y": float(rng.uniform(0.24, 0.30)),
                "center_x": float(rng.uniform(-0.025, 0.025)),
                "center_y": float(rng.uniform(-0.025, 0.025)),
                "v_nom": v_nom,
                "reverse": bool(ep_idx % 2 == 1),
                "phase_offset": 0.0 if ep_idx == 0 else float(rng.uniform(0.0, 1.0)),
                "slip_depth": float(rng.uniform(0.02, 0.10)),
                "cam_delay_s": 0.04, "load_kg": 0.4, "deadzone_pwm": 4.0,
                "rf_p_drop": 0.02, "cam_p_drop": 0.02, "motor_lag_s": 0.04, "lat_slip_coeff": 0.0,
                "init_pos_err_m": float(rng.uniform(0.0, 0.025)),
                "init_ang_err_rad": float(math.radians(rng.uniform(0.0, 12.0))),
            }
            res = eval_all_controllers(sc, ep_seed, 0.0, model_74, vec_norm_74, model_70, vec_norm_70)
            for c in ALL_CONTROLLERS:
                std_all[c].append(res[c])
                t_eps[c].append(res[c])
                std_by_speed[sp_key][c].append(res[c])
            if ep_idx == 0:
                sample_traces[traj] = {k: res[k] for k in ("Safe_Physics_RL_74M", "Safe_Physics_RL_70M", "Kanayama")}
        std_by_traj[traj] = {c: aggregate(t_eps[c]) for c in ALL_CONTROLLERS}

    summary_std = {
        "overall": {c: aggregate(std_all[c]) for c in ALL_CONTROLLERS},
        "by_speed": {sp: {c: aggregate(eps[c]) for c in ALL_CONTROLLERS} for sp, eps in std_by_speed.items()},
        "per_trajectory": std_by_traj,
    }
    print("[Tier 1/5 Done] Standard_Arena_Eval (40 eps x 7 controllers)", flush=True)

    # ===== TIER 2: Hardware_Imperfection_Stress_Eval (20 eps) =====
    hw_all: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_CONTROLLERS}
    for traj in TRAJECTORY_TYPES:
        for ep_idx in range(5):
            ep_seed = 7000 + TRAJECTORY_TYPES.index(traj) * 50 + ep_idx
            sc = {
                "traj_type": traj, "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.24 if ep_idx < 3 else 0.33, "reverse": bool(ep_idx % 2 == 1),
                "phase_offset": float(ep_idx) * 0.2, "load_kg": 0.7, "batt_factor": 0.85,
                "asym_gain_r": 0.08 if ep_idx % 2 == 0 else -0.08,
                "asym_gain_l": -0.08 if ep_idx % 2 == 0 else 0.08,
                "deadzone_pwm_r": 7.0, "deadzone_pwm_l": 3.0, "slip_depth": 0.10,
                "lat_slip_coeff": 0.04, "motor_lag_s": 0.08,
                "cam_delay_s": 0.06, "cam_p_drop": 0.04, "rf_p_drop": 0.06,
                "cam_noise_ang_rad": math.radians(2.5),
                "init_pos_err_m": 0.015, "init_ang_err_rad": math.radians(8.0),
            }
            res = eval_all_controllers(sc, ep_seed, 0.025, model_74, vec_norm_74, model_70, vec_norm_70)
            for c in ALL_CONTROLLERS:
                hw_all[c].append(res[c])
    summary_hw = {c: aggregate(hw_all[c]) for c in ALL_CONTROLLERS}
    print("[Tier 2/5 Done] Hardware_Imperfection_Stress_Eval (20 eps x 7 controllers)", flush=True)

    # ===== TIER 3: ZeroShot_Unseen_Trajectories_Eval (20 eps) =====
    un_all: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_CONTROLLERS}
    un_by_traj: Dict[str, Any] = {}
    for utraj in UNSEEN_TRAJECTORY_TYPES:
        u_eps: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_CONTROLLERS}
        for ep_idx in range(10):
            ep_seed = 8000 + UNSEEN_TRAJECTORY_TYPES.index(utraj) * 50 + ep_idx
            sc = {
                "traj_type": utraj,
                "scale_x": float(rng.uniform(0.25, 0.285)),
                "scale_y": float(rng.uniform(0.25, 0.285)),
                "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.20 if ep_idx < 6 else 0.26, "reverse": bool(ep_idx % 2 == 1),
                "phase_offset": 0.0 if ep_idx == 0 else float(ep_idx) * 0.1,
                "slip_depth": 0.06, "cam_delay_s": 0.04, "load_kg": 0.4, "deadzone_pwm": 4.0,
                "rf_p_drop": 0.03, "cam_p_drop": 0.03, "motor_lag_s": 0.05, "lat_slip_coeff": 0.02,
                "init_pos_err_m": 0.015, "init_ang_err_rad": math.radians(6.0),
            }
            res = eval_all_controllers(sc, ep_seed, 0.01, model_74, vec_norm_74, model_70, vec_norm_70)
            for c in ALL_CONTROLLERS:
                un_all[c].append(res[c])
                u_eps[c].append(res[c])
        un_by_traj[utraj] = {c: aggregate(u_eps[c]) for c in ALL_CONTROLLERS}
    summary_unseen = {c: aggregate(un_all[c]) for c in ALL_CONTROLLERS}
    summary_unseen["per_trajectory"] = un_by_traj
    print("[Tier 3/5 Done] ZeroShot_Unseen_Trajectories_Eval (20 eps x 7 controllers)", flush=True)

    # ===== TIER 4: Recovery_Stress_Eval (20 eps) =====
    rec_all: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_CONTROLLERS}
    for traj in TRAJECTORY_TYPES:
        for ep_idx in range(5):
            ep_seed = 9000 + TRAJECTORY_TYPES.index(traj) * 50 + ep_idx
            sc = {
                "traj_type": traj, "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.20, "reverse": bool(ep_idx % 2 == 1), "phase_offset": float(ep_idx) * 0.2,
                "slip_depth": 0.08, "cam_delay_s": 0.04, "load_kg": 0.4, "deadzone_pwm": 4.0,
                "rf_p_drop": 0.03, "cam_p_drop": 0.02, "motor_lag_s": 0.05,
                "init_pos_err_m": 0.10, "init_ang_err_rad": math.radians(45.0),
            }
            res = eval_all_controllers(sc, ep_seed, 0.01, model_74, vec_norm_74, model_70, vec_norm_70)
            for c in ALL_CONTROLLERS:
                rec_all[c].append(res[c])
    summary_rec = {c: aggregate(rec_all[c]) for c in ALL_CONTROLLERS}
    print("[Tier 4/5 Done] Recovery_Stress_Eval (20 eps x 7 controllers)", flush=True)

    # ===== TIER 5: Camera_Blackout_And_Slip_Eval (20 eps) =====
    bk_all: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_CONTROLLERS}
    blackout_traces: Dict[str, Any] = {}
    bk_curves = ("circle", "eight", "rose3", "butterfly", "rounded_rect")
    for c_idx, traj in enumerate(bk_curves):
        for ep_idx in range(4):
            ep_seed = 10000 + c_idx * 50 + ep_idx
            sc = {
                "traj_type": traj,
                "scale_x": 0.29 if traj == "rounded_rect" else 0.27,
                "scale_y": 0.29 if traj == "rounded_rect" else 0.27,
                "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.24 if ep_idx < 2 else 0.32,
                "reverse": bool(ep_idx % 2 == 1),
                "phase_offset": 0.0 if ep_idx == 0 else 0.2 * ep_idx,
                "load_kg": 0.6, "batt_factor": 0.90,
                "asym_gain_r": 0.08 if ep_idx % 2 == 0 else -0.08,
                "asym_gain_l": -0.08 if ep_idx % 2 == 0 else 0.08,
                "deadzone_pwm_r": 6.0, "deadzone_pwm_l": 3.0,
                "slip_depth": 0.10, "lat_slip_coeff": 0.05, "motor_lag_s": 0.085,
                "cam_delay_s": 0.045, "cam_p_drop": 0.03, "rf_p_drop": 0.04,
                "forced_blackout_steps": (60, 180), "forced_blackout_dur_s": 0.25,
                "init_pos_err_m": 0.015, "init_ang_err_rad": math.radians(6.0),
            }
            res = eval_all_controllers(sc, ep_seed, 0.015, model_74, vec_norm_74, model_70, vec_norm_70)
            for c in ALL_CONTROLLERS:
                bk_all[c].append(res[c])
            if ep_idx == 0 and traj in ("butterfly", "rounded_rect"):
                blackout_traces[traj] = {"Safe_Physics_RL_74M": res["Safe_Physics_RL_74M"], "Safe_Physics_RL_70M": res["Safe_Physics_RL_70M"]}
    summary_bk = {c: aggregate(bk_all[c]) for c in ALL_CONTROLLERS}
    print("[Tier 5/5 Done] Camera_Blackout_And_Slip_Eval (20 eps x 7 controllers)", flush=True)

    full_report = {
        "standard_arena_eval_40eps": summary_std,
        "hardware_imperfection_stress_eval_20eps": summary_hw,
        "zeroshot_unseen_trajectories_eval_20eps": summary_unseen,
        "recovery_stress_eval_20eps": summary_rec,
        "camera_blackout_and_slip_eval_20eps": summary_bk,
    }
    out_json = wdir / "benchmark_sub1cm_74M_results.json"
    out_png = wdir / "benchmark_sub1cm_74M_report.png"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    plot_46m_report(sample_traces, blackout_traces, full_report, out_png)

    vec_norm_74.close()
    vec_norm_70.close()

    for label, block in [
        ("BENCHMARK 1: STANDARD ARENA EVAL (40 eps)", summary_std["overall"]),
        ("BENCHMARK 2: HARDWARE STRESS EVAL (20 eps)", summary_hw),
        ("BENCHMARK 3: ZERO-SHOT UNSEEN EVAL (20 eps)", {k: v for k, v in summary_unseen.items() if k != "per_trajectory"}),
        ("BENCHMARK 5: CAMERA BLACKOUT (250ms) & SIDESLIP EVAL (20 eps)", summary_bk),
    ]:
        print(f"\n=== {label} ===")
        for name, m in block.items():
            print(f"{name:21s} | rmse_p={m['rmse_p_cm']:6.3f} cm | max_cte={m['max_cte_cm']:6.3f} cm (worst={m['worst_max_cte_cm']:5.2f}) | "
                  f"head={m['heading_err_deg']:6.2f} deg | mean_du={m['mean_du']:.4f} | oob={m['oob_rate_pct']:.1f}%")
    print("\n=== BENCHMARK 4: RECOVERY STRESS EVAL (20 eps) ===")
    for name, m in summary_rec.items():
        print(f"{name:21s} | rmse_p={m['rmse_p_cm']:6.3f} cm | final_cte={m['final_cte_cm']:6.3f} cm | settled={m['settled_pct']:5.1f}% | "
              f"t_settle={m['settling_time_s']} s | oob={m['oob_rate_pct']:.1f}%")
    print(f"\nSaved: {out_json}\nSaved: {out_png}")


if __name__ == "__main__":
    main()
