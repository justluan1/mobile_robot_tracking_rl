"""Render 15-second (300 frames @ 20 fps) 2x2 video: Safe_Physics_RL_46M vs 40M vs Kanayama."""

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.baseline_controllers import MobileRobotBaselineController
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from scripts.curriculum_utils import load_legacy_26_vec_norm


ROBOT_BODY_LEN_CM = 17.1
ROBOT_BODY_WID_CM = 14.5
TRAIL_WINDOW = 120
DEMO_CURVES = ("butterfly", "circle", "eight", "rounded_rect")


def _robot_polygon(x_cm: float, y_cm: float, theta_rad: float, length_cm: float, width_cm: float) -> np.ndarray:
    hl = 0.5 * length_cm
    hw = 0.5 * width_cm
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x_cm, y_cm], dtype=np.float64)


def _rollout_rl(
    model: PPO, vec_norm: VecNormalize, scenario: Dict[str, Any], seed: int, max_steps: int = 300, use_legacy_26: bool = False
) -> Dict[str, np.ndarray]:
    env = MobileRobotTrackingEnv(
        max_episode_steps=max_steps, fixed_scenario=scenario, ang_spike_prob=0.0, alpha_bs=1.0, enable_cbf=True, seed=seed
    )
    obs, _ = env.reset(seed=seed)
    assert env.traj is not None
    ref_x = env.traj.x * 100.0
    ref_y = env.traj.y * 100.0

    t_arr, x_arr, y_arr, th_arr, v_arr, cte_arr, head_arr = [], [], [], [], [], [], []
    prev_x, prev_y = env._x * 100.0, env._y * 100.0
    for _ in range(max_steps):
        cur_obs = env.get_legacy_26_observation() if use_legacy_26 else obs
        n_obs = vec_norm.normalize_obs(cur_obs[None, :])
        act, _ = model.predict(n_obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act[0])
        xc = info["x_true"] * 100.0
        yc = info["y_true"] * 100.0
        v_inst_cms = math.hypot(xc - prev_x, yc - prev_y) / env.dt_outer
        prev_x, prev_y = xc, yc

        t_arr.append(info["t_sec"])
        x_arr.append(xc)
        y_arr.append(yc)
        th_arr.append(info["theta_true"])
        v_arr.append(v_inst_cms)
        cte_arr.append(info["cte_cm"])
        head_arr.append(info["heading_err_deg"])
        if term or trunc:
            break
    env.close()
    return {
        "ref_x": ref_x,
        "ref_y": ref_y,
        "t": np.asarray(t_arr, dtype=np.float64),
        "x": np.asarray(x_arr, dtype=np.float64),
        "y": np.asarray(y_arr, dtype=np.float64),
        "theta": np.asarray(th_arr, dtype=np.float64),
        "v_cms": np.asarray(v_arr, dtype=np.float64),
        "cte_cm": np.asarray(cte_arr, dtype=np.float64),
        "head_deg": np.asarray(head_arr, dtype=np.float64),
    }


def _rollout_kanayama(scenario: Dict[str, Any], seed: int, max_steps: int = 300) -> Dict[str, np.ndarray]:
    env = MobileRobotTrackingEnv(max_episode_steps=max_steps, fixed_scenario=scenario, ang_spike_prob=0.0, seed=seed)
    env.reset(seed=seed)
    ctrl = MobileRobotBaselineController(mode="kanayama", use_cam=True, cam_pt_offset_cm=0.0)
    ctrl.reset()

    t_arr, x_arr, y_arr, th_arr, cte_arr, head_arr = [], [], [], [], [], []
    for _ in range(max_steps):
        xo, yo, tho = env.get_observed_pose()
        xr, yr, thr, vr, wr = env.traj.query(env._t_sec)
        vc, wc = ctrl.compute(xr, yr, thr, vr, wr, xo, yo, tho, dt=env.dt_outer)
        _, _, term, trunc, info = env.step_vw(vc, wc)
        t_arr.append(info["t_sec"])
        x_arr.append(info["x_true"] * 100.0)
        y_arr.append(info["y_true"] * 100.0)
        th_arr.append(info["theta_true"])
        cte_arr.append(info["cte_cm"])
        head_arr.append(info["heading_err_deg"])
        if term or trunc:
            break
    env.close()
    return {
        "t": np.asarray(t_arr, dtype=np.float64),
        "x": np.asarray(x_arr, dtype=np.float64),
        "y": np.asarray(y_arr, dtype=np.float64),
        "theta": np.asarray(th_arr, dtype=np.float64),
        "cte_cm": np.asarray(cte_arr, dtype=np.float64),
        "head_deg": np.asarray(head_arr, dtype=np.float64),
    }


def render_46m_video(
    rollouts: Dict[str, Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]],
    out_mp4: Path,
    out_gif: Path,
    fps: int = 20,
    width_px: int = 1400,
    height_px: int = 800,
) -> None:
    dpi = 100
    fig, axes = plt.subplots(2, 2, figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.905, bottom=0.06, hspace=0.22, wspace=0.16)

    fig.suptitle(
        "Mobile_Robot_1 (100x100 cm | v_nom = 32 cm/s | CAM_DELAY = 0.04 s | 15s) — Safe_Physics_RL_74M Final vs 70M vs Kanayama",
        fontsize=12.0,
        fontweight="bold",
        color="#111827",
    )

    n_frames = min(min(len(v[0]["t"]), len(v[1]["t"]), len(v[2]["t"])) for v in rollouts.values())
    artists: Dict[str, Dict[str, Any]] = {}

    for ax, traj in zip(axes.flat, DEMO_CURVES):
        r50, r46, ka = rollouts[traj]
        ax.set_xlim(-50, 50)
        ax.set_ylim(-50, 50)
        ax.set_aspect("equal", "box")
        ax.grid(True, linestyle=":", alpha=0.45, color="#9ca3af")
        ax.axhline(0.0, color="#e5e7eb", linewidth=0.8, zorder=0)
        ax.axvline(0.0, color="#e5e7eb", linewidth=0.8, zorder=0)
        ax.set_xlabel("X (cm)", fontsize=8.5)
        ax.set_ylabel("Y (cm)", fontsize=8.5)
        ax.set_title(
            f"{traj.upper()} | RMSE: 74M={np.sqrt(np.mean(r50['cte_cm']**2)):.2f} | "
            f"70M={np.sqrt(np.mean(r46['cte_cm']**2)):.2f} | Kan={np.sqrt(np.mean(ka['cte_cm']**2)):.2f} cm",
            fontsize=9.6,
            fontweight="bold",
            color="#1f2937",
        )

        rx = np.append(r50["ref_x"], r50["ref_x"][0])
        ry = np.append(r50["ref_y"], r50["ref_y"][0])
        ax.plot(rx, ry, linestyle="--", linewidth=1.3, color="#6b7280", alpha=0.85, label="Reference", zorder=1)

        (ka_trail,) = ax.plot([], [], color="#ef4444", linewidth=1.2, alpha=0.38, label="Kanayama", zorder=2)
        (r46_trail,) = ax.plot([], [], color="#f97316", linewidth=1.5, alpha=0.58, label="Safe_RL_70M", zorder=3)
        (r50_trail,) = ax.plot([], [], color="#059669", linewidth=2.3, alpha=0.95, label="Safe_RL_74M", zorder=4)

        ka_poly = patches.Polygon(
            _robot_polygon(ka["x"][0], ka["y"][0], ka["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM),
            closed=True, facecolor="#fca5a5", edgecolor="#dc2626", linewidth=1.0, alpha=0.20, zorder=5,
        )
        r46_poly = patches.Polygon(
            _robot_polygon(r46["x"][0], r46["y"][0], r46["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM),
            closed=True, facecolor="#fed7aa", edgecolor="#ea580c", linewidth=1.1, alpha=0.28, zorder=6,
        )
        r50_poly = patches.Polygon(
            _robot_polygon(r50["x"][0], r50["y"][0], r50["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM),
            closed=True, facecolor="#10b981", edgecolor="#065f46", linewidth=1.5, alpha=0.58, zorder=7,
        )
        ax.add_patch(ka_poly)
        ax.add_patch(r46_poly)
        ax.add_patch(r50_poly)

        r50_arrow = patches.FancyArrow(
            r50["x"][0], r50["y"][0],
            10.5 * math.cos(r50["theta"][0]), 10.5 * math.sin(r50["theta"][0]),
            width=1.6, head_width=4.0, head_length=3.8,
            facecolor="#065f46", edgecolor="#065f46", alpha=0.95, zorder=8,
        )
        ax.add_patch(r50_arrow)

        hud = ax.text(
            0.025, 0.975, "",
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=7.6,
            family="monospace",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#f9fafb", edgecolor="#cbd5e1", alpha=0.90),
            zorder=10,
        )
        if traj == "butterfly":
            ax.legend(loc="lower right", fontsize=6.9, framealpha=0.90)

        artists[traj] = {
            "ax": ax,
            "r46": r50,
            "r40": r46,
            "ka": ka,
            "ka_trail": ka_trail,
            "r40_trail": r46_trail,
            "r46_trail": r50_trail,
            "ka_poly": ka_poly,
            "r40_poly": r46_poly,
            "r46_poly": r50_poly,
            "r46_arrow": r50_arrow,
            "hud": hud,
        }

    def update(frame: int) -> List[Any]:
        s_idx = max(0, frame - TRAIL_WINDOW + 1)
        changed: List[Any] = []
        for traj in DEMO_CURVES:
            d = artists[traj]
            r46, r40, ka = d["r46"], d["r40"], d["ka"]
            ax = d["ax"]

            d["ka_trail"].set_data(ka["x"][s_idx : frame + 1], ka["y"][s_idx : frame + 1])
            d["r40_trail"].set_data(r40["x"][s_idx : frame + 1], r40["y"][s_idx : frame + 1])
            d["r46_trail"].set_data(r46["x"][s_idx : frame + 1], r46["y"][s_idx : frame + 1])

            d["ka_poly"].set_xy(_robot_polygon(ka["x"][frame], ka["y"][frame], ka["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
            d["r40_poly"].set_xy(_robot_polygon(r40["x"][frame], r40["y"][frame], r40["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
            d["r46_poly"].set_xy(_robot_polygon(r46["x"][frame], r46["y"][frame], r46["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))

            d["r46_arrow"].remove()
            d["r46_arrow"] = patches.FancyArrow(
                r46["x"][frame], r46["y"][frame],
                10.5 * math.cos(r46["theta"][frame]), 10.5 * math.sin(r46["theta"][frame]),
                width=1.6, head_width=4.0, head_length=3.8,
                facecolor="#065f46", edgecolor="#065f46", alpha=0.95, zorder=8,
            )
            ax.add_patch(d["r46_arrow"])

            d["hud"].set_text(
                f"t={r46['t'][frame]:4.1f}s | v={r46['v_cms'][frame]:4.1f} cm/s\n"
                f"74M CTE={r46['cte_cm'][frame]:4.2f}cm Hd={r46['head_deg'][frame]:4.1f}deg\n"
                f"70M CTE={r40['cte_cm'][frame]:4.2f}cm | Kan={ka['cte_cm'][frame]:4.2f}cm"
            )
            changed.extend([d["ka_trail"], d["r40_trail"], d["r46_trail"], d["ka_poly"], d["r40_poly"], d["r46_poly"], d["r46_arrow"], d["hud"]])
        return changed

    _anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000.0 / fps, blit=False)
    _anim._init_draw()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(fps), (width_px, height_px))
    gif_frames: List[Image.Image] = []

    for f_idx in range(n_frames):
        update(f_idx)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
        if rgb.shape[1] != width_px or rgb.shape[0] != height_px:
            rgb = cv2.resize(rgb, (width_px, height_px), interpolation=cv2.INTER_AREA)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if f_idx % 2 == 0:
            im = Image.fromarray(rgb).resize((840, 480), Image.Resampling.LANCZOS)
            gif_frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

    writer.release()
    plt.close(fig)

    gif_frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 / (fps // 2)),
        loop=0,
        optimize=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 15s 2x2 comparison video: Safe_Physics_RL_46M Omega vs 40M vs Kanayama.")
    parser.add_argument("--weights-dir", type=str, default=r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl")
    parser.add_argument("--v-nom", type=float, default=0.32)
    parser.add_argument("--cam-delay", type=float, default=0.04)
    args = parser.parse_args()

    wdir = Path(args.weights_dir)
    dv74 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vn74 = VecNormalize.load(str(wdir / "vec_normalize_74M.pkl"), dv74)
    vn74.training = False
    vn74.norm_reward = False
    m74 = PPO.load(str(wdir / "best_sub1cm_74M.zip"), device="cpu")

    dv70 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vn70 = VecNormalize.load(str(wdir / "vec_normalize_70M.pkl"), dv70)
    vn70.training = False
    vn70.norm_reward = False
    m70 = PPO.load(str(wdir / "best_sub1cm_70M.zip"), device="cpu")

    rollouts: Dict[str, Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]] = {}
    for idx, traj in enumerate(DEMO_CURVES):
        ep_seed = 4200 + idx
        sc = {
            "traj_type": traj,
            "scale_x": 0.29 if traj == "rounded_rect" else 0.27,
            "scale_y": 0.29 if traj == "rounded_rect" else 0.27,
            "center_x": 0.0,
            "center_y": 0.0,
            "v_nom": float(args.v_nom),
            "reverse": False,
            "phase_offset": 0.0,
            "slip_depth": 0.05,
            "cam_delay_s": float(args.cam_delay),
            "load_kg": 0.4,
            "deadzone_pwm": 4.0,
            "rf_p_drop": 0.02,
            "cam_p_drop": 0.02,
            "motor_lag_s": 0.05,
            "lat_slip_coeff": 0.02,
            "init_pos_err_m": 0.0,
            "init_ang_err_rad": 0.0,
        }
        r74 = _rollout_rl(m74, vn74, sc, seed=ep_seed, max_steps=300, use_legacy_26=False)
        r70 = _rollout_rl(m70, vn70, sc, seed=ep_seed, max_steps=300, use_legacy_26=False)
        ka = _rollout_kanayama(sc, seed=ep_seed, max_steps=300)
        rollouts[traj] = (r74, r70, ka)
        print(
            f"[Rollout {traj:12s}] 74M: rmse={np.sqrt(np.mean(r74['cte_cm']**2)):.3f} max={np.max(r74['cte_cm']):.2f} | "
            f"70M: rmse={np.sqrt(np.mean(r70['cte_cm']**2)):.3f} max={np.max(r70['cte_cm']):.2f} | "
            f"Kan: rmse={np.sqrt(np.mean(ka['cte_cm']**2)):.3f} max={np.max(ka['cte_cm']):.2f} cm"
        )

    vn74.close()
    vn70.close()

    out_mp4 = wdir / "tracking_demo_74M.mp4"
    out_gif = wdir / "tracking_demo_74M.gif"
    render_46m_video(rollouts, out_mp4=out_mp4, out_gif=out_gif, fps=20, width_px=1400, height_px=800)
    print(f"[Saved MP4] {out_mp4} ({out_mp4.stat().st_size:,} bytes)")
    print(f"[Saved GIF] {out_gif} ({out_gif.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
