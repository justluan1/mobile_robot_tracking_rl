"""240-episode Weakness & Failure Mode Diagnostic across 6 procedural + 6 standard/unseen trajectories."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from envs.trajectories import PROCEDURAL_TRAJECTORY_TYPES, TRAJECTORY_TYPES, UNSEEN_TRAJECTORY_TYPES

STANDARD_AND_UNSEEN = TRAJECTORY_TYPES + UNSEEN_TRAJECTORY_TYPES  # 6 curves
ALL_DIAG_FAMILIES = STANDARD_AND_UNSEEN + PROCEDURAL_TRAJECTORY_TYPES  # 12 curves x 20 eps = 240 eps


def run_diagnostic(model: PPO, vec_norm: VecNormalize, weights_dir: Path, tag: str = "70M") -> Dict[str, Any]:
    rng = np.random.default_rng(2027)
    per_family: Dict[str, Dict[str, Any]] = {}
    all_episodes: List[Dict[str, Any]] = []

    kappa_bins = {"lt4": [], "4_8": [], "8_11": [], "gt11": []}
    s_reversal_ctes: List[float] = []
    blackout_ctes: List[float] = []
    normal_ctes: List[float] = []

    for f_idx, traj_type in enumerate(ALL_DIAG_FAMILIES):
        ep_rows: List[Dict[str, Any]] = []
        for ep in range(20):
            ep_seed = 20000 + f_idx * 100 + ep
            sc = {
                "traj_type": traj_type,
                "traj_seed": ep_seed,
                "v_nom": float(rng.uniform(0.28, 0.36)),
                "reverse": bool(ep % 2 == 1),
                "phase_offset": 0.0 if traj_type == "open_point_to_point" else float(ep) * 0.13 % 1.0,
                "slip_depth": float(rng.uniform(0.03, 0.10)),
                "lat_slip_coeff": float(rng.uniform(0.01, 0.045)),
                "motor_lag_s": float(rng.uniform(0.04, 0.09)),
                "cam_delay_s": float(rng.uniform(0.03, 0.06)),
                "cam_p_drop": 0.03,
                "rf_p_drop": 0.04,
                "load_kg": float(rng.uniform(0.2, 0.7)),
                "deadzone_pwm": float(rng.uniform(2.0, 6.0)),
                "cam_blackout_prob": 0.015,
                "init_pos_err_m": 0.01,
                "init_ang_err_rad": math.radians(5.0),
            }
            dv = DummyVecEnv([lambda s=sc, sd=ep_seed: MobileRobotTrackingEnv(max_episode_steps=300, fixed_scenario=s, seed=sd)])
            obs = dv.reset()
            env = dv.envs[0]
            ctes, dus, heads = [], [], []
            peak_cte = 0.0
            peak_kappa = 0.0
            peak_t = 0.0
            oob = False

            last_x, last_y = float(env._x), float(env._y)
            last_v = float(env._v_true)
            for _ in range(300):
                norm_obs = vec_norm.normalize_obs(obs)
                act, _ = model.predict(norm_obs, deterministic=True)
                obs, _, dones, infos = dv.step(act)
                inf = infos[0]
                last_x = float(inf["x_true"])
                last_y = float(inf["y_true"])
                last_v = float(inf["v_cmd_ms"])
                cte = float(inf["cte_cm"])
                ctes.append(cte)
                dus.append(float(inf["du_norm"]))
                heads.append(float(inf["heading_err_deg"]))

                _, _, _, _, _, kap_s, _ = env.traj.query_at_s(env._s_prev_true or 0.0)
                ak = abs(kap_s)
                if cte > peak_cte:
                    peak_cte = cte
                    peak_kappa = ak
                    peak_t = float(inf["t_sec"])

                if ak < 4.0:
                    kappa_bins["lt4"].append(cte)
                elif ak < 8.0:
                    kappa_bins["4_8"].append(cte)
                elif ak < 11.0:
                    kappa_bins["8_11"].append(cte)
                else:
                    kappa_bins["gt11"].append(cte)

                if abs(float(inf["w_ref"])) > 1.5:
                    s_reversal_ctes.append(cte)
                if inf.get("cam_blackout", False):
                    blackout_ctes.append(cte)
                else:
                    normal_ctes.append(cte)

                if inf.get("out_of_bounds", False):
                    oob = True
                    break
                if dones[0]:
                    break

            final_pos_err_cm = 0.0
            final_v_cms = 0.0
            if traj_type == "open_point_to_point":
                gx, gy = float(env.traj.x[-1]), float(env.traj.y[-1])
                final_pos_err_cm = math.hypot(last_x - gx, last_y - gy) * 100.0
                final_v_cms = abs(last_v) * 100.0
            else:
                final_pos_err_cm = float(ctes[-1])

            dv.close()
            row = {
                "family": traj_type,
                "seed": ep_seed,
                "v_nom": round(sc["v_nom"], 3),
                "rmse_p_cm": float(np.sqrt(np.mean(np.square(ctes)))),
                "max_cte_cm": float(peak_cte),
                "peak_kappa": float(peak_kappa),
                "peak_t": float(peak_t),
                "mean_du": float(np.mean(dus)),
                "head_deg": float(np.mean(heads)),
                "final_err_cm": float(final_pos_err_cm),
                "final_v_cms": float(final_v_cms),
                "oob": oob,
            }
            ep_rows.append(row)
            all_episodes.append(row)

        per_family[traj_type] = {
            "group": "procedural" if traj_type in PROCEDURAL_TRAJECTORY_TYPES else "standard_unseen",
            "rmse_p_cm": round(float(np.mean([r["rmse_p_cm"] for r in ep_rows])), 3),
            "max_cte_cm": round(float(np.mean([r["max_cte_cm"] for r in ep_rows])), 3),
            "worst_cte_cm": round(float(np.max([r["max_cte_cm"] for r in ep_rows])), 3),
            "mean_du": round(float(np.mean([r["mean_du"] for r in ep_rows])), 4),
            "head_deg": round(float(np.mean([r["head_deg"] for r in ep_rows])), 2),
            "final_err_cm": round(float(np.mean([r["final_err_cm"] for r in ep_rows])), 3),
            "final_v_cms": round(float(np.mean([r["final_v_cms"] for r in ep_rows])), 2),
            "oob_rate_pct": round(100.0 * float(np.mean([1.0 if r["oob"] else 0.0 for r in ep_rows])), 1),
        }

    worst_5 = sorted(all_episodes, key=lambda r: r["max_cte_cm"], reverse=True)[:5]
    report = {
        "tag": tag,
        "total_episodes": len(all_episodes),
        "per_family": per_family,
        "curvature_buckets_mean_cte_cm": {k: round(float(np.mean(v)), 3) if v else 0.0 for k, v in kappa_bins.items()},
        "curvature_buckets_p95_cte_cm": {k: round(float(np.percentile(v, 95)), 3) if v else 0.0 for k, v in kappa_bins.items()},
        "high_w_ref_mean_cte_cm": round(float(np.mean(s_reversal_ctes)), 3) if s_reversal_ctes else 0.0,
        "blackout_vs_normal_mean_cte_cm": {
            "blackout": round(float(np.mean(blackout_ctes)), 3) if blackout_ctes else 0.0,
            "normal": round(float(np.mean(normal_ctes)), 3) if normal_ctes else 0.0,
        },
        "worst_5_episodes": worst_5,
    }
    out_json = weights_dir / f"weakness_diagnostic_{tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="240-episode Weakness & Failure Mode Diagnostic.")
    parser.add_argument("--weights-dir", type=str, default=r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl")
    parser.add_argument("--tag", type=str, default="70M")
    args = parser.parse_args()

    wdir = Path(args.weights_dir)
    zpath = wdir / f"best_sub1cm_{args.tag}.zip"
    if not zpath.exists():
        zpath = wdir / f"ppo_tracking_{args.tag}_final.zip"
    npath = wdir / f"vec_normalize_{args.tag}.pkl"

    dv = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vn = VecNormalize.load(str(npath), dv)
    vn.training = False
    vn.norm_reward = False
    model = PPO.load(str(zpath), device="cpu")

    rep = run_diagnostic(model, vn, wdir, tag=args.tag)
    vn.close()

    print(f"=== 240-EPISODE WEAKNESS DIAGNOSTIC ({args.tag}) ===")
    for fam, st in rep["per_family"].items():
        print(
            f"{fam:20s} [{st['group'][:4]}] | rmse={st['rmse_p_cm']:5.3f} | max={st['max_cte_cm']:5.3f} "
            f"(worst={st['worst_cte_cm']:5.2f}) | du={st['mean_du']:.4f} | final={st['final_err_cm']:5.2f} | oob={st['oob_rate_pct']:4.1f}%"
        )
    print("Curvature buckets mean CTE (cm):", rep["curvature_buckets_mean_cte_cm"])
    print("Curvature buckets P95 CTE (cm):", rep["curvature_buckets_p95_cte_cm"])
    print("High |w_ref|>1.5 mean CTE (cm):", rep["high_w_ref_mean_cte_cm"])
    print("Blackout vs Normal CTE (cm):", rep["blackout_vs_normal_mean_cte_cm"])
    print("Worst 5 episodes:", json.dumps(rep["worst_5_episodes"], indent=2))


if __name__ == "__main__":
    main()
