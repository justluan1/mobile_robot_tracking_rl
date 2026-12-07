"""Curriculum PPO Trainer (30M->40M): thread-locked, 16-env parallel Pareto gate & seamless resume."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.fast_vec_env import FastSubprocVecEnv
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from envs.trajectories import TRAJECTORY_TYPES
from scripts.curriculum_utils import (
    build_warm_started_omega_ppo,
    build_warm_started_ppo,
    build_warm_started_ppo_24to26,
    linear_schedule,
)


class CurriculumEnvFactory:
    """Picklable worker factory configured for a curriculum stage."""

    def __init__(self, env_cfg: dict, stage_cfg: dict, seed: int) -> None:
        self.env_cfg = env_cfg
        self.stage_cfg = stage_cfg
        self.seed = seed

    def __call__(self) -> MobileRobotTrackingEnv:
        st, ec = self.stage_cfg, self.env_cfg
        return MobileRobotTrackingEnv(
            max_episode_steps=int(ec["max_episode_steps"]),
            dt_outer=float(ec["dt_outer"]),
            dt_substep=float(ec["dt_substep"]),
            cam_delay_range_s=tuple(st.get("cam_delay_range_s", ec["cam_delay_range_s"])),
            cam_fps=float(ec["cam_fps"]),
            v_nom_range=tuple(st["v_nom_range"]),
            traj_weights=list(st["traj_weights"]),
            slip_depth_range=tuple(st["slip_depth_range"]),
            load_kg_range=tuple(ec["load_kg_range"]),
            motor_deadzone_range=tuple(ec["motor_deadzone_pwm"]),
            asym_gain_range=tuple(st.get("asym_gain_range", ec.get("asym_gain_range", (-0.08, 0.08)))),
            batt_factor_range=tuple(st.get("batt_factor_range", ec.get("batt_factor_range", (0.85, 1.0)))),
            rf_drop_range=tuple(st.get("rf_drop_range", ec.get("rf_drop_range", (0.03, 0.08)))),
            cam_drop_range=tuple(st.get("cam_drop_range", ec.get("cam_drop_range", (0.02, 0.05)))),
            ang_spike_prob=float(st.get("ang_spike_prob", ec.get("ang_spike_prob", 0.015))),
            cam_blackout_prob=float(st.get("cam_blackout_prob", 0.0)),
            lat_slip_coeff_range=tuple(st.get("lat_slip_coeff_range", (0.0, 0.0))),
            motor_lag_range_s=tuple(st.get("motor_lag_range_s", (0.04, 0.04))),
            recovery_prob=float(st["recovery_prob"]),
            alpha_bs=float(st.get("alpha_bs_start", 1.0)),
            enable_cbf=True,
            reward_weights=dict(st["reward_weights"]),
            seed=self.seed,
        )


class EvalEnvFactory:
    """Picklable factory for lightweight parallel Pareto evaluation workers."""

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __call__(self) -> MobileRobotTrackingEnv:
        return MobileRobotTrackingEnv(max_episode_steps=400, seed=self.seed)


def _build_pareto_32_scenarios() -> List[Tuple[Dict[str, Any], int, float]]:
    """Fixed 32-episode Pareto suite: 8 Standard + 8 HW_Stress + 8 Blackout + 8 Rounded_Rect."""
    scenarios: List[Tuple[Dict[str, Any], int, float]] = []
    # 1) 8 High-Speed Visual Servoing (v_nom=0.32 m/s across Circle, Eight, Rose3, Butterfly & Rounded_Rect)
    for idx, traj in enumerate(("circle", "eight", "rose3", "butterfly")):
        for rep in range(2):
            scenarios.append((
                {
                    "traj_type": traj if rep == 0 or idx != 2 else "rounded_rect",
                    "scale_x": 0.29 if (rep == 1 and idx == 2) else 0.27,
                    "scale_y": 0.29 if (rep == 1 and idx == 2) else 0.27,
                    "center_x": 0.0, "center_y": 0.0, "v_nom": 0.32,
                    "reverse": bool(rep == 1), "phase_offset": 0.0, "slip_depth": 0.05,
                    "cam_delay_s": 0.04, "load_kg": 0.4, "deadzone_pwm": 4.0,
                    "rf_p_drop": 0.02, "cam_p_drop": 0.02, "motor_lag_s": 0.05, "lat_slip_coeff": 0.02,
                    "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
                },
                1100 + idx * 10 + rep, 0.0,
            ))

    # 2) 8 HW Stress
    for idx, traj in enumerate(TRAJECTORY_TYPES):
        for rep in range(2):
            scenarios.append((
                {
                    "traj_type": traj, "scale_x": 0.27, "scale_y": 0.27,
                    "center_x": 0.0, "center_y": 0.0, "v_nom": 0.22 if rep == 0 else 0.32,
                    "reverse": bool(rep == 1), "phase_offset": 0.25 * rep, "slip_depth": 0.10,
                    "lat_slip_coeff": 0.04, "motor_lag_s": 0.08,
                    "cam_delay_s": 0.06, "load_kg": 0.7, "batt_factor": 0.85,
                    "asym_gain_r": 0.08 if rep == 0 else -0.08, "asym_gain_l": -0.08 if rep == 0 else 0.08,
                    "deadzone_pwm_r": 7.0, "deadzone_pwm_l": 3.0,
                    "rf_p_drop": 0.06, "cam_p_drop": 0.04, "cam_noise_ang_rad": float(np.deg2rad(2.5)),
                    "init_pos_err_m": 0.015, "init_ang_err_rad": float(np.deg2rad(8.0)),
                },
                1200 + idx * 10 + rep, 0.025,
            ))

    # 3) 8 Camera Blackout + Slip + Lag
    for idx, traj in enumerate(TRAJECTORY_TYPES):
        for rep in range(2):
            scenarios.append((
                {
                    "traj_type": traj, "scale_x": 0.27, "scale_y": 0.27,
                    "center_x": 0.0, "center_y": 0.0, "v_nom": 0.24 if rep == 0 else 0.32,
                    "reverse": bool(rep == 1), "phase_offset": 0.15 * rep, "slip_depth": 0.08,
                    "lat_slip_coeff": 0.05, "motor_lag_s": 0.09,
                    "cam_delay_s": 0.045, "load_kg": 0.5, "deadzone_pwm": 4.0,
                    "forced_blackout_steps": (60, 180), "forced_blackout_dur_s": 0.25,
                    "init_pos_err_m": 0.01, "init_ang_err_rad": float(np.deg2rad(5.0)),
                },
                1300 + idx * 10 + rep, 0.01,
            ))

    # 4) 8 Rounded_Rect boundary-hugging
    for rep in range(8):
        scenarios.append((
            {
                "traj_type": "rounded_rect", "scale_x": 0.28 + 0.005 * rep, "scale_y": 0.29,
                "center_x": 0.0, "center_y": 0.0, "v_nom": 0.20 if rep < 4 else 0.28,
                "reverse": bool(rep % 2 == 1), "phase_offset": 0.125 * rep, "slip_depth": 0.06,
                "lat_slip_coeff": 0.04, "motor_lag_s": 0.07,
                "cam_delay_s": 0.04, "load_kg": 0.4, "deadzone_pwm": 4.0,
                "rf_p_drop": 0.03, "cam_p_drop": 0.03,
                "init_pos_err_m": 0.015, "init_ang_err_rad": float(np.deg2rad(6.0)),
            },
            1400 + rep, 0.01,
        ))
    return scenarios


_PARETO_32_SCENARIOS = _build_pareto_32_scenarios()


def eval_pareto_32_parallel(model: PPO, vec_norm: VecNormalize, eval_vec: FastSubprocVecEnv) -> Dict[str, float]:
    """Run all 32 Pareto episodes in 2 parallel batches of 16 workers (< 2s)."""
    old_train = vec_norm.training
    old_norm_rew = vec_norm.norm_reward
    vec_norm.training = False
    vec_norm.norm_reward = False

    n_batch = eval_vec.num_envs
    all_rmses: List[float] = []
    all_peaks: List[float] = []
    all_dus: List[float] = []
    all_heads: List[float] = []
    std_rmses: List[float] = []
    std_peaks: List[float] = []
    std_dus: List[float] = []
    total_oobs = 0

    for b_idx in range(0, len(_PARETO_32_SCENARIOS), n_batch):
        batch = _PARETO_32_SCENARIOS[b_idx : b_idx + n_batch]
        obs = eval_vec.reset_scenarios_batch(batch)
        active = np.ones(n_batch, dtype=bool)
        ep_cte_sq: List[List[float]] = [[] for _ in range(n_batch)]
        ep_dus: List[List[float]] = [[] for _ in range(n_batch)]
        ep_heads: List[List[float]] = [[] for _ in range(n_batch)]

        for _ in range(400):
            if not np.any(active):
                break
            n_obs = vec_norm.normalize_obs(obs)
            act, _ = model.predict(n_obs, deterministic=True)
            obs, _, dones, infos = eval_vec.step(act)
            for i in range(n_batch):
                if active[i]:
                    inf = infos[i]
                    ep_cte_sq[i].append(float(inf["cte_cm"]) ** 2)
                    ep_dus[i].append(float(inf["du_norm"]))
                    ep_heads[i].append(float(inf["heading_err_deg"]))
                    if inf.get("out_of_bounds", False):
                        total_oobs += 1
                    if dones[i]:
                        active[i] = False

        for i in range(n_batch):
            rmse = float(np.sqrt(np.mean(ep_cte_sq[i])))
            pk = float(np.sqrt(np.max(ep_cte_sq[i])))
            du_m = float(np.mean(ep_dus[i]))
            all_rmses.append(rmse)
            all_peaks.append(pk)
            all_dus.append(du_m)
            all_heads.append(float(np.mean(ep_heads[i])))
            if b_idx == 0 and i < 8:
                std_rmses.append(rmse)
                std_peaks.append(pk)
                std_dus.append(du_m)

    vec_norm.training = old_train
    vec_norm.norm_reward = old_norm_rew
    return {
        "rmse_p_std_cm": float(np.mean(std_rmses)),
        "rmse_p_32_cm": float(np.mean(all_rmses)),
        "max_cte_std_cm": float(np.max(std_peaks)),
        "max_cte_32_cm": float(np.max(all_peaks)),
        "mean_du_std": float(np.mean(std_dus)),
        "mean_du_32": float(np.mean(all_dus)),
        "heading_err_deg": float(np.mean(all_heads)),
        "oob_count": float(total_oobs),
    }


def _set_actor_trainable(model: PPO, trainable: bool) -> None:
    """Freeze/unfreeze Actor network keeping Critic active."""
    for mod in (model.policy.mlp_extractor.policy_net, model.policy.action_net):
        for p in mod.parameters():
            p.requires_grad_(trainable)
    model.policy.log_std.requires_grad_(trainable)


class ParetoScheduleAndEvalCallback(BaseCallback):
    """Pareto Checkpoint Gate: parallel 16-env 32-ep eval; saves only when OOB=0%, du<=0.040, & rmse improves."""

    def __init__(
        self,
        save_freq: int,
        eval_freq: int,
        ckpt_dir: Path,
        best_zip_path: Path,
        best_norm_path: Path,
        stage_best_zip: Path,
        stage_best_norm: Path,
        vec_norm: VecNormalize,
        eval_vec: FastSubprocVecEnv,
        pareto_state: Dict[str, float],
        stage_pareto_state: Dict[str, float],
        initial_timesteps: int = 0,
        du_gate: float = 0.038,
        max_cte_gate: float = 2.0,
        use_lagrange: bool = False,
        lambda_bulge_init: float = 1.2,
        lambda_du_init: float = 1.0,
        target_peak_cm: float = 1.50,
        target_du: float = 0.035,
        actor_freeze_until: Optional[int] = None,
        main_lr_sched=None,
        alpha_bs_start: float = 1.0,
        alpha_bs_end: float = 1.0,
        alpha_bs_end_steps: Optional[int] = None,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.save_freq = int(save_freq)
        self.eval_freq = int(eval_freq)
        self.ckpt_dir = ckpt_dir
        self.best_zip_path = best_zip_path
        self.best_norm_path = best_norm_path
        self.stage_best_zip = stage_best_zip
        self.stage_best_norm = stage_best_norm
        self.vec_norm = vec_norm
        self.eval_vec = eval_vec
        self.pareto_state = pareto_state
        self.stage_pareto_state = stage_pareto_state
        self.start_steps = int(initial_timesteps)
        self._last_saved = int(initial_timesteps)
        self._last_eval = int(initial_timesteps)
        self.du_gate = float(du_gate)
        self.max_cte_gate = float(max_cte_gate)

        self.use_lagrange = bool(use_lagrange)
        self.lambda_bulge = float(lambda_bulge_init)
        self.lambda_du = float(lambda_du_init)
        self.target_peak_cm = float(target_peak_cm)
        self.target_du = float(target_du)
        self._rollout_dus: List[float] = []
        self._rollout_peaks: List[float] = []

        self.actor_freeze_until = actor_freeze_until
        self._actor_unfrozen = actor_freeze_until is None
        self.main_lr_sched = main_lr_sched
        self.alpha_bs_start = float(alpha_bs_start)
        self.alpha_bs_end = float(alpha_bs_end)
        self.alpha_bs_end_steps = alpha_bs_end_steps
        self._last_alpha = self.alpha_bs_start

    @staticmethod
    def pareto_rank(m: Dict[str, float], du_gate: float = 0.075, max_cte_gate: float = 2.5) -> Tuple[int, float]:
        max_std = m.get("max_cte_std_cm", m.get("max_cte_32_cm", 99.0))
        rmse_std = m.get("rmse_p_std_cm", m["rmse_p_32_cm"])
        if m["oob_count"] == 0.0 and m["mean_du_32"] <= du_gate and max_std <= max_cte_gate:
            return (0, 0.7 * rmse_std + 0.4 * m["rmse_p_32_cm"] + 0.65 * max_std + 10.0 * m["mean_du_32"])
        if m["oob_count"] == 0.0:
            return (1, 0.7 * rmse_std + 0.4 * m["rmse_p_32_cm"] + 0.65 * max_std + 25.0 * max(0.0, m["mean_du_32"] - du_gate))
        return (2, 0.7 * rmse_std + 0.4 * m["rmse_p_32_cm"] + 0.65 * max_std + 50.0 * m["oob_count"])

    def _on_rollout_start(self) -> None:
        if self.alpha_bs_end_steps is not None and self.alpha_bs_end_steps > self.start_steps:
            frac = min(1.0, max(0.0, (self.num_timesteps - self.start_steps) / (self.alpha_bs_end_steps - self.start_steps)))
            alpha_cur = self.alpha_bs_start + (self.alpha_bs_end - self.alpha_bs_start) * frac
            if abs(alpha_cur - self._last_alpha) >= 0.01 or (frac >= 1.0 and self._last_alpha < 1.0):
                self._last_alpha = alpha_cur
                self.vec_norm.env_method("set_alpha_bs", float(alpha_cur))

        if not self._actor_unfrozen and self.actor_freeze_until is not None and self.num_timesteps >= self.actor_freeze_until:
            _set_actor_trainable(self.model, True)
            if self.main_lr_sched is not None:
                self.model.learning_rate = self.main_lr_sched
                self.model._setup_lr_schedule()
            self._actor_unfrozen = True
            self._rollout_dus.clear()
            self._rollout_peaks.clear()
            print(f"[UnfreezeActor @{self.num_timesteps:,}] Full Asymmetric Actor+Critic+gSDE active.")

        if self.use_lagrange and self._actor_unfrozen and len(self._rollout_dus) > 0:
            mean_du = float(np.mean(self._rollout_dus))
            mean_pk = float(np.mean(self._rollout_peaks)) if self._rollout_peaks else self.target_peak_cm
            self.lambda_bulge = float(np.clip(self.lambda_bulge + 0.015 * (mean_pk - self.target_peak_cm), 0.5, 1.4))
            self.lambda_du = float(np.clip(self.lambda_du + 0.6 * (mean_du - self.target_du), 0.6, 1.35))
            self.vec_norm.env_method("set_lagrange_multipliers", self.lambda_bulge, self.lambda_du)
            self._rollout_dus.clear()
            self._rollout_peaks.clear()

    def evaluate_and_maybe_save(self) -> Dict[str, float]:
        t0 = time.perf_counter()
        metrics = eval_pareto_32_parallel(self.model, self.vec_norm, self.eval_vec)
        dt_ev = time.perf_counter() - t0
        rank = self.pareto_rank(metrics, self.du_gate, self.max_cte_gate)
        cur_best = (int(self.pareto_state["tier"]), float(self.pareto_state["score"]))
        st_best = (int(self.stage_pareto_state["tier"]), float(self.stage_pareto_state["score"]))

        print(
            f"[ParetoEval @{self.num_timesteps:,} ({dt_ev:.2f}s)] rmse32={metrics['rmse_p_32_cm']:.3f} cm "
            f"(std={metrics['rmse_p_std_cm']:.3f}) | max={metrics['max_cte_32_cm']:.2f} "
            f"(std={metrics['max_cte_std_cm']:.2f}) | du32={metrics['mean_du_32']:.4f} "
            f"| oob={int(metrics['oob_count'])}/32 | tier={rank[0]} "
            f"(best_tier={cur_best[0]}, best={cur_best[1]:.3f})"
            + (f" | lam=({self.lambda_bulge:.2f},{self.lambda_du:.2f})" if self.use_lagrange else "")
        )
        if rank < st_best:
            self.stage_pareto_state["tier"] = rank[0]
            self.stage_pareto_state["score"] = rank[1]
            self.model.save(str(self.stage_best_zip))
            self.vec_norm.save(str(self.stage_best_norm))
            print(f"[StageBest] Saved {self.stage_best_zip.name} (tier={rank[0]}, score={rank[1]:.3f})")
        if rank < cur_best:
            self.pareto_state["tier"] = rank[0]
            self.pareto_state["score"] = rank[1]
            self.model.save(str(self.best_zip_path))
            self.vec_norm.save(str(self.best_norm_path))
            print(f"[ParetoBest] Saved {self.best_zip_path.name} (tier={rank[0]}, rmse32={metrics['rmse_p_32_cm']:.3f}, max={metrics['max_cte_32_cm']:.2f}, du={metrics['mean_du_32']:.4f})")
        return metrics

    def _on_step(self) -> bool:
        if self.use_lagrange:
            infos = self.locals.get("infos")
            dones = self.locals.get("dones")
            if infos is not None and dones is not None:
                for i, inf in enumerate(infos):
                    if "du_norm" in inf:
                        self._rollout_dus.append(float(inf["du_norm"]))
                    if dones[i] and "peak_ec_cm" in inf:
                        self._rollout_peaks.append(float(inf["peak_ec_cm"]))

        if self.num_timesteps - self._last_saved >= self.save_freq:
            self._last_saved = self.num_timesteps
            ckpt_p = self.ckpt_dir / f"ppo_tracking_{self.num_timesteps}_steps.zip"
            norm_p = self.ckpt_dir / f"vec_norm_{self.num_timesteps}_steps.pkl"
            self.model.save(str(ckpt_p))
            self.vec_norm.save(str(norm_p))
            if self.verbose:
                print(f"[Checkpoint] {ckpt_p.name}")

        if self.num_timesteps - self._last_eval >= self.eval_freq:
            self._last_eval = self.num_timesteps
            self.evaluate_and_maybe_save()
        return True


def make_vec_env(env_cfg: dict, stage_cfg: dict, n_envs: int, num_workers: int, seed: int) -> VecNormalize:
    env_fns = [CurriculumEnvFactory(env_cfg, stage_cfg, seed + i) for i in range(n_envs)]
    base_vec = FastSubprocVecEnv(env_fns, num_workers=num_workers)
    mon_vec = VecMonitor(base_vec)
    return VecNormalize(
        mon_vec,
        training=True,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )


def _find_latest_checkpoint(ckpt_dir: Path, min_steps: int, max_steps: int) -> Optional[Tuple[int, Path, Path]]:
    """Locate highest checkpoint in (min_steps, max_steps] with matching VecNormalize."""
    best_step = -1
    best_pair: Optional[Tuple[int, Path, Path]] = None
    pat = re.compile(r"ppo_tracking_(\d+)_steps\.zip$")
    for zp in ckpt_dir.glob("ppo_tracking_*_steps.zip"):
        m = pat.match(zp.name)
        if not m:
            continue
        steps = int(m.group(1))
        npkl = ckpt_dir / f"vec_norm_{steps}_steps.pkl"
        if min_steps < steps <= max_steps and npkl.exists() and steps > best_step:
            best_step = steps
            best_pair = (steps, zp, npkl)
    return best_pair


def main() -> None:
    parser = argparse.ArgumentParser(description="Curriculum PPO Trainer (30M->40M Hardening).")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "train_tracking.yaml"))
    parser.add_argument("--stages", nargs="+", default=["stage_40_1", "stage_40_2"])
    parser.add_argument("--init-zip", type=str, default=None)
    parser.add_argument("--init-norm", type=str, default=None)
    parser.add_argument("--best-tag", type=str, default="40M")
    parser.add_argument("--no-resume", action="store_true", help="Disable auto-resuming from latest checkpoint.")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg["environment"]
    ppo_base = cfg["ppo_base"]
    out_root = Path(cfg["output_root"])
    ckpt_dir = out_root / "checkpoints"
    tb_dir = out_root / f"tb_logs_{args.best_tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    device = str(ppo_base["device"])
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    n_envs = int(ppo_base["n_envs"])
    num_workers = int(ppo_base["num_workers"])
    seed = int(ppo_base["seed"])
    pareto_state: Dict[str, float] = {"tier": 99, "score": 1e9}

    best_zip_path = out_root / f"best_sub1cm_{args.best_tag}.zip"
    best_norm_path = out_root / f"vec_normalize_{args.best_tag}.pkl"

    # Reusable 16-worker parallel pool for <2s Pareto gate evaluation
    eval_vec = FastSubprocVecEnv([EvalEnvFactory(9900 + i) for i in range(16)], num_workers=16)

    if args.init_zip and args.init_norm:
        prev_zip = Path(args.init_zip)
        prev_norm = Path(args.init_norm)
    elif args.stages[0] == "stage1":
        prev_zip = out_root / "ppo_tracking_2.5M_baseline.zip"
        prev_norm = out_root / "vec_normalize_2.5M_baseline.pkl"
    elif args.stages[0] == "stage_a":
        prev_zip = out_root / "archive_18M" / "best_sub1cm_18M.zip"
        prev_norm = out_root / "archive_18M" / "vec_normalize_18M.pkl"
    elif args.stages[0] == "stage_omega_50m":
        prev_zip = out_root / "best_sub1cm_46M.zip"
        prev_norm = out_root / "vec_normalize_46M.pkl"
    elif args.stages[0] == "stage_omega_54m":
        prev_zip = out_root / "best_sub1cm_50M.zip"
        prev_norm = out_root / "vec_normalize_50M.pkl"
    elif args.stages[0] == "stage_omega_60m":
        prev_zip = out_root / "best_sub1cm_54M.zip"
        prev_norm = out_root / "vec_normalize_54M.pkl"
    elif args.stages[0] == "stage_mega_70m":
        prev_zip = out_root / "best_sub1cm_60M.zip"
        prev_norm = out_root / "vec_normalize_60M.pkl"
    elif args.stages[0] == "stage_polish_74m":
        prev_zip = out_root / "best_sub1cm_70M.zip"
        prev_norm = out_root / "vec_normalize_70M.pkl"
    elif args.stages[0].startswith("stage_omega"):
        prev_zip = out_root / "archive_40M" / "best_sub1cm_40M.zip"
        prev_norm = out_root / "archive_40M" / "vec_normalize_40M.pkl"
        if not prev_zip.exists():
            prev_zip = out_root / "best_sub1cm_40M.zip"
            prev_norm = out_root / "vec_normalize_40M.pkl"
    else:
        prev_zip = out_root / "archive_30M" / "best_sub1cm_30M.zip"
        prev_norm = out_root / "archive_30M" / "vec_normalize_30M.pkl"
        if not prev_zip.exists():
            prev_zip = out_root / "best_sub1cm_30M.zip"
            prev_norm = out_root / "vec_normalize_30M.pkl"

    # Preserve existing Pareto bar when resuming
    if (not args.no_resume) and best_zip_path.exists() and best_norm_path.exists():
        dv_tmp = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
        vn_tmp = VecNormalize.load(str(best_norm_path), dv_tmp)
        m_tmp = PPO.load(str(best_zip_path), device=device)
        m_prev = eval_pareto_32_parallel(m_tmp, vn_tmp, eval_vec)
        r_prev = ParetoScheduleAndEvalCallback.pareto_rank(m_prev, 0.038, 2.0)
        pareto_state["tier"] = r_prev[0]
        pareto_state["score"] = r_prev[1]
        dv_tmp.close()
        print(f"[ResumeParetoBar] {best_zip_path.name}: rmse32={m_prev['rmse_p_32_cm']:.3f} | du32={m_prev['mean_du_32']:.4f} | oob={int(m_prev['oob_count'])}/32 | tier={r_prev[0]} score={r_prev[1]:.3f}")

    total_t0 = time.perf_counter()

    try:
        for idx, stage_key in enumerate(args.stages):
            st = cfg["curriculum"][stage_key]
            start_steps = int(st["start_steps"])
            target_steps = int(st["target_steps"])
            stage_tag = str(st.get("stage_tag", args.best_tag))
            stage_best_zip = out_root / (f"best_sub1cm_{stage_tag}.zip" if stage_tag == args.best_tag else f"best_{stage_tag}.zip")
            stage_best_norm = out_root / f"vec_normalize_{stage_tag}.pkl"
            stage_pareto_state: Dict[str, float] = {"tier": 99, "score": 1e9}

            stage_zip = out_root / f"ppo_{st['name']}.zip"
            stage_norm = out_root / f"vec_{st['name']}.pkl"

            if not args.no_resume and stage_zip.exists() and stage_norm.exists():
                print(f"[SkipCompletedStage] {st['name']} already finished at {stage_zip.name}")
                prev_zip, prev_norm = stage_zip, stage_norm
                continue

            resumed_from: Optional[int] = None
            if not args.no_resume:
                latest = _find_latest_checkpoint(ckpt_dir, start_steps, target_steps)
                if latest is not None:
                    resumed_from, prev_zip, prev_norm = latest
                    print(f"[AutoResume] {st['name']} from step {resumed_from:,} ({prev_zip.name})")

            cur_steps = resumed_from if resumed_from is not None else start_steps
            delta_steps = max(0, target_steps - cur_steps)
            if delta_steps <= 0:
                continue

            print(f"\n==================== {st['name'].upper()} ({cur_steps:,} -> {target_steps:,}, +{delta_steps:,}) ====================")

            vec_env = make_vec_env(env_cfg, st, n_envs, num_workers, seed + idx * 100 + 900)
            if str(st.get("lr_schedule", "linear")) == "cosine":
                import math as _math
                _lr0, _lr1 = float(st["lr_start"]), float(st["lr_end"])
                _s0, _s1 = int(start_steps), int(target_steps)
                _span = max(1, _s1 - _s0)
                def lr_sched(progress_remaining: float, _lr0=_lr0, _lr1=_lr1, _s1=_s1, _s0=_s0, _span=_span) -> float:
                    cur = float(_s1) * (1.0 - float(progress_remaining))
                    frac = min(1.0, max(0.0, (cur - float(_s0)) / float(_span)))
                    return float(_lr1 + 0.5 * (_lr0 - _lr1) * (1.0 + _math.cos(_math.pi * frac)))
            else:
                lr_sched = linear_schedule(
                    float(st["lr_start"]),
                    float(st["lr_end"]),
                    start_steps=start_steps,
                    target_steps=target_steps,
                )
            freeze_until = st.get("actor_freeze_until", None)
            init_lr = float(st["actor_freeze_lr"]) if (freeze_until is not None and cur_steps < int(freeze_until)) else lr_sched

            if stage_key == "stage1" and resumed_from is None:
                model = build_warm_started_ppo(
                    vec_env=vec_env, old_zip=prev_zip, old_norm_pkl=prev_norm,
                    learning_rate=init_lr, ent_coef=float(st["ent_coef"]), device=device, seed=seed,
                    n_steps=int(ppo_base["n_steps"]), batch_size=int(ppo_base["batch_size"]),
                    n_epochs=int(ppo_base["n_epochs"]), gamma=float(ppo_base["gamma"]),
                    gae_lambda=float(ppo_base["gae_lambda"]), clip_range=float(ppo_base["clip_range"]),
                    vf_coef=float(ppo_base["vf_coef"]), max_grad_norm=float(ppo_base["max_grad_norm"]),
                    tensorboard_log=str(tb_dir),
                )
            elif stage_key == "stage_a" and resumed_from is None:
                model = build_warm_started_ppo_24to26(
                    vec_env=vec_env, old_zip=prev_zip, old_norm_pkl=prev_norm,
                    learning_rate=init_lr, ent_coef=float(st["ent_coef"]), device=device, seed=seed,
                    n_steps=int(ppo_base["n_steps"]), batch_size=int(ppo_base["batch_size"]),
                    n_epochs=int(ppo_base["n_epochs"]), gamma=float(ppo_base["gamma"]),
                    gae_lambda=float(ppo_base["gae_lambda"]), clip_range=float(ppo_base["clip_range"]),
                    vf_coef=float(ppo_base["vf_coef"]), max_grad_norm=float(ppo_base["max_grad_norm"]),
                    tensorboard_log=str(tb_dir),
                )
                if freeze_until is not None:
                    _set_actor_trainable(model, False)
            elif stage_key == "stage_omega_1" and resumed_from is None:
                model = build_warm_started_omega_ppo(
                    vec_env=vec_env, old_zip=prev_zip, old_norm_pkl=prev_norm,
                    learning_rate=init_lr, ent_coef=float(st["ent_coef"]), device=device, seed=seed,
                    n_steps=int(ppo_base["n_steps"]), batch_size=int(ppo_base["batch_size"]),
                    n_epochs=int(ppo_base["n_epochs"]), gamma=float(ppo_base["gamma"]),
                    gae_lambda=float(ppo_base["gae_lambda"]), clip_range=float(ppo_base["clip_range"]),
                    vf_coef=float(ppo_base["vf_coef"]), max_grad_norm=float(ppo_base["max_grad_norm"]),
                    use_sde=bool(st.get("use_sde", True)), sde_sample_freq=int(st.get("sde_sample_freq", 4)),
                    tensorboard_log=str(tb_dir),
                )
                if freeze_until is not None:
                    _set_actor_trainable(model, False)
                    print(f"[FreezeActor @{cur_steps:,}] Freezing Actor 32D until {int(freeze_until):,} steps.")
            else:
                dummy_prev = DummyVecEnv([CurriculumEnvFactory(env_cfg, st, seed + 999)])
                old_vn = VecNormalize.load(str(prev_norm), dummy_prev)
                vec_env.obs_rms = old_vn.obs_rms
                if stage_key in ("stage_omega_50m", "stage_omega_60m") and resumed_from is None:
                    from stable_baselines3.common.running_mean_std import RunningMeanStd
                    vec_env.ret_rms = RunningMeanStd(shape=())
                    print(f"[{stage_key}] Preserved obs_rms; reset ret_rms for bounded [-1.5, +1.0] reward.")
                else:
                    vec_env.ret_rms = old_vn.ret_rms
                dummy_prev.close()
                if bool(st.get("freeze_obs_rms", False)):
                    vec_env.training = False
                    print(f"[{stage_key}] Froze 52D VecNormalize stats from {prev_norm.name} (norm_obs=True, training=False).")

                custom_objs = {
                    "learning_rate": init_lr,
                    "ent_coef": float(st["ent_coef"]),
                    "tensorboard_log": str(tb_dir),
                }
                if "clip_range" in st:
                    custom_objs["clip_range"] = FloatSchedule(float(st["clip_range"]))
                if "target_kl" in st:
                    custom_objs["target_kl"] = float(st["target_kl"])

                model = PPO.load(
                    str(prev_zip),
                    env=vec_env,
                    device=device,
                    custom_objects=custom_objs,
                )
                model.ent_coef = float(st["ent_coef"])
                model.learning_rate = init_lr
                model._setup_lr_schedule()
                if "clip_range" in st:
                    model.clip_range = FloatSchedule(float(st["clip_range"]))
                if "target_kl" in st:
                    model.target_kl = float(st["target_kl"])
                if "log_std_init" in st and resumed_from is None and hasattr(model.policy, "log_std"):
                    with torch.no_grad():
                        model.policy.log_std.fill_(float(st["log_std_init"]))
                    print(f"[{stage_key}] Set gSDE log_std = {float(st['log_std_init']):.2f}")

            model.num_timesteps = cur_steps

            cb = ParetoScheduleAndEvalCallback(
                save_freq=int(st.get("save_freq", 750000)),
                eval_freq=int(st.get("eval_freq", 500000)),
                ckpt_dir=ckpt_dir,
                best_zip_path=best_zip_path,
                best_norm_path=best_norm_path,
                stage_best_zip=stage_best_zip,
                stage_best_norm=stage_best_norm,
                vec_norm=vec_env,
                eval_vec=eval_vec,
                pareto_state=pareto_state,
                stage_pareto_state=stage_pareto_state,
                initial_timesteps=cur_steps,
                du_gate=float(st.get("du_gate", 0.038)),
                max_cte_gate=float(st.get("max_cte_gate", 2.0)),
                use_lagrange=bool(st.get("use_lagrange", False)),
                actor_freeze_until=int(freeze_until) if freeze_until is not None else None,
                main_lr_sched=lr_sched,
                alpha_bs_start=float(st.get("alpha_bs_start", 1.0)),
                alpha_bs_end=float(st.get("alpha_bs_end", 1.0)),
                alpha_bs_end_steps=int(st["alpha_bs_end_steps"]) if "alpha_bs_end_steps" in st else None,
                verbose=1,
            )

            t_st = time.perf_counter()
            model.learn(total_timesteps=delta_steps, callback=CallbackList([cb]), reset_num_timesteps=False, progress_bar=False)
            dt_st = time.perf_counter() - t_st

            model.save(str(stage_zip))
            vec_env.save(str(stage_norm))
            if stage_key in ("stage_mega_70m", "stage_polish_74m"):
                tag_fin = "70M" if stage_key == "stage_mega_70m" else "74M"
                model.save(str(out_root / f"ppo_tracking_{tag_fin}_final.zip"))
                if not best_norm_path.exists():
                    vec_env.save(str(best_norm_path))

            metrics = cb.evaluate_and_maybe_save()
            print(
                f"[StageDone {st['name']}] {dt_st:.1f}s ({delta_steps / max(dt_st, 1e-3):.0f} fps) | "
                f"rmse32={metrics['rmse_p_32_cm']:.3f} cm (std={metrics['rmse_p_std_cm']:.3f}) | "
                f"du32={metrics['mean_du_32']:.4f} | oob={int(metrics['oob_count'])}/32"
            )

            prev_zip = stage_zip
            prev_norm = stage_norm
            vec_env.close()

        final_zip = out_root / f"ppo_tracking_{args.best_tag}_final.zip"
        final_norm = out_root / f"vec_normalize_{args.best_tag}_final.pkl"
        shutil.copy2(prev_zip, final_zip)
        shutil.copy2(prev_norm, final_norm)
        print(f"\n[CurriculumComplete] Total elapsed: {time.perf_counter() - total_t0:.1f}s | Best Pareto: tier={pareto_state['tier']}, score={pareto_state['score']:.3f}")
    finally:
        eval_vec.close()


if __name__ == "__main__":
    main()
