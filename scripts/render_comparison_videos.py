"""Render 4 synchronized 2-panel comparison MP4 videos (20 FPS) into outputs/videos/.

Compares:
  1. Base Law Only (act = [0, 0])  — dashed red
  2. 74M (archive_74M)            — solid blue
  3. 88M_Best (archive_88M)       — bold solid green

Does NOT modify any tracked codebase modules.
"""

import importlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import envs.mobile_robot_tracking_env as env_mod
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv

_unseen_mod = importlib.import_module("scripts.eval_unseen_9_trajectories")
UnseenReferenceTrajectory = _unseen_mod.UnseenReferenceTrajectory

_rv_mod = importlib.import_module("scripts.04_render_tracking_video")
ROBOT_BODY_LEN_CM = _rv_mod.ROBOT_BODY_LEN_CM
ROBOT_BODY_WID_CM = _rv_mod.ROBOT_BODY_WID_CM
_robot_polygon = _rv_mod._robot_polygon


def rollout_controller(
    scenario: Dict[str, Any],
    model: Optional[PPO],
    vec_norm: Optional[VecNormalize],
    seed: int,
    max_steps: int,
    ang_spike_prob: float = 0.0,
) -> Dict[str, Any]:
    """Run one deterministic episode and record full trajectory + blackout + OOB telemetry."""
    orig_ref = env_mod.ReferenceTrajectory
    env_mod.ReferenceTrajectory = UnseenReferenceTrajectory
    try:
        env = MobileRobotTrackingEnv(
            max_episode_steps=max_steps,
            fixed_scenario=scenario,
            ang_spike_prob=ang_spike_prob,
            alpha_bs=1.0,
            enable_cbf=True,
            seed=seed,
        )
        obs, _ = env.reset(seed=seed)
        assert env.traj is not None
        ref_x = env.traj.x * 100.0
        ref_y = env.traj.y * 100.0

        t_arr, x_arr, y_arr, th_arr, cte_arr, blk_arr, oob_arr = [], [], [], [], [], [], []
        for _ in range(max_steps):
            if model is None or vec_norm is None:
                act = np.zeros(2, dtype=np.float32)
            else:
                n_obs = vec_norm.normalize_obs(obs[None, :])
                act_p, _ = model.predict(n_obs, deterministic=True)
                act = act_p[0]
            obs, _, term, trunc, info = env.step(act)
            t_arr.append(float(info["t_sec"]))
            x_arr.append(float(info["x_true"]) * 100.0)
            y_arr.append(float(info["y_true"]) * 100.0)
            th_arr.append(float(info["theta_true"]))
            cte_arr.append(float(info["cte_cm"]))
            blk_arr.append(bool(info.get("cam_blackout", False)))
            oob_arr.append(bool(info.get("out_of_bounds", False)))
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
    }


def _pad_rollout(r: Dict[str, Any], n_frames: int) -> Dict[str, Any]:
    """Pad shorter (early-OOB) rollout by holding its final pose so all 3 stay synchronized."""
    cur = len(r["t"])
    if cur >= n_frames:
        return r
    pad = n_frames - cur
    t_pad = r["t"][-1] + np.arange(1, pad + 1, dtype=np.float64) * 0.05
    return {
        "ref_x": r["ref_x"],
        "ref_y": r["ref_y"],
        "t": np.concatenate([r["t"], t_pad]),
        "x": np.concatenate([r["x"], np.full(pad, r["x"][-1])]),
        "y": np.concatenate([r["y"], np.full(pad, r["y"][-1])]),
        "theta": np.concatenate([r["theta"], np.full(pad, r["theta"][-1])]),
        "cte_cm": np.concatenate([r["cte_cm"], np.full(pad, r["cte_cm"][-1])]),
        "blackout": np.concatenate([r["blackout"], np.full(pad, False, dtype=bool)]),
        "oob": np.concatenate([r["oob"], np.full(pad, bool(r["oob"][-1]), dtype=bool)]),
        "oob_step": cur - 1 if bool(np.any(r["oob"])) else None,
        "orig_cte": r["cte_cm"],
    }


def render_2panel_video(
    title: str,
    r_base: Dict[str, Any],
    r_74: Dict[str, Any],
    r_88: Dict[str, Any],
    out_mp4: Path,
    zoom_xlim: Optional[Tuple[float, float]] = None,
    zoom_ylim: Optional[Tuple[float, float]] = None,
    fps: int = 20,
    width_px: int = 1400,
    height_px: int = 680,
) -> None:
    """Render synchronized 2-panel (Top-Down 2D + Real-Time CTE) MP4 video at 20 FPS."""
    n_frames = max(len(r_base["t"]), len(r_74["t"]), len(r_88["t"]))
    rb = _pad_rollout(r_base, n_frames)
    r7 = _pad_rollout(r_74, n_frames)
    r8 = _pad_rollout(r_88, n_frames)

    if "orig_cte" not in rb:
        rb["orig_cte"] = rb["cte_cm"]
        rb["oob_step"] = None
    if "orig_cte" not in r7:
        r7["orig_cte"] = r7["cte_cm"]
        r7["oob_step"] = None
    if "orig_cte" not in r8:
        r8["orig_cte"] = r8["cte_cm"]
        r8["oob_step"] = None

    dpi = 100
    fig, (ax_map, ax_cte) = plt.subplots(1, 2, figsize=(width_px / dpi, height_px / dpi), dpi=dpi, gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.88, bottom=0.09, wspace=0.18)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#111827")

    # ---- Left Panel: 2D Top-Down ----
    ax_map.set_xlim(-52, 52)
    ax_map.set_ylim(-52, 52)
    ax_map.set_aspect("equal", "box")
    ax_map.grid(True, linestyle=":", alpha=0.45, color="#9ca3af")
    ax_map.set_xlabel("X (cm)", fontsize=9.5)
    ax_map.set_ylabel("Y (cm)", fontsize=9.5)
    ax_map.set_title("2D Top-Down Trajectory & Robot Pose", fontsize=10.5, fontweight="bold", color="#1f2937")

    # Arena safe boundary & wall
    ax_map.add_patch(patches.Rectangle((-50, -50), 100, 100, fill=False, edgecolor="#111827", linewidth=1.4, zorder=0))
    ax_map.add_patch(patches.Rectangle((-49, -49), 98, 98, fill=False, edgecolor="#ef4444", linestyle=":", linewidth=1.0, alpha=0.65, label="OOB Limit (±49 cm)", zorder=0))

    rx = np.append(r8["ref_x"], r8["ref_x"][0])
    ry = np.append(r8["ref_y"], r8["ref_y"][0])
    ax_map.plot(rx, ry, linestyle="--", linewidth=1.3, color="#6b7280", alpha=0.85, label="Reference", zorder=1)

    (b_trail,) = ax_map.plot([], [], color="#dc2626", linestyle="--", linewidth=1.6, alpha=0.75, label="Base Law (act=0)", zorder=2)
    (m74_trail,) = ax_map.plot([], [], color="#2563eb", linestyle="-", linewidth=1.8, alpha=0.82, label="74M (Active)", zorder=3)
    (m88_trail,) = ax_map.plot([], [], color="#059669", linestyle="-", linewidth=2.6, alpha=0.96, label="88M_Best", zorder=4)

    b_poly = patches.Polygon(_robot_polygon(rb["x"][0], rb["y"][0], rb["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#fecaca", edgecolor="#dc2626", linewidth=1.0, alpha=0.35, zorder=5)
    m74_poly = patches.Polygon(_robot_polygon(r7["x"][0], r7["y"][0], r7["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#bfdbfe", edgecolor="#2563eb", linewidth=1.2, alpha=0.42, zorder=6)
    m88_poly = patches.Polygon(_robot_polygon(r8["x"][0], r8["y"][0], r8["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#10b981", edgecolor="#065f46", linewidth=1.5, alpha=0.62, zorder=7)
    ax_map.add_patch(b_poly)
    ax_map.add_patch(m74_poly)
    ax_map.add_patch(m88_poly)

    b_arrow = patches.FancyArrow(rb["x"][0], rb["y"][0], 8.0 * math.cos(rb["theta"][0]), 8.0 * math.sin(rb["theta"][0]), width=1.1, head_width=3.0, head_length=2.8, facecolor="#dc2626", edgecolor="#dc2626", alpha=0.75, zorder=8)
    m74_arrow = patches.FancyArrow(r7["x"][0], r7["y"][0], 8.5 * math.cos(r7["theta"][0]), 8.5 * math.sin(r7["theta"][0]), width=1.2, head_width=3.2, head_length=3.0, facecolor="#2563eb", edgecolor="#2563eb", alpha=0.85, zorder=8)
    m88_arrow = patches.FancyArrow(r8["x"][0], r8["y"][0], 9.5 * math.cos(r8["theta"][0]), 9.5 * math.sin(r8["theta"][0]), width=1.4, head_width=3.6, head_length=3.4, facecolor="#065f46", edgecolor="#065f46", alpha=0.98, zorder=9)
    ax_map.add_patch(b_arrow)
    ax_map.add_patch(m74_arrow)
    ax_map.add_patch(m88_arrow)

    hud_map = ax_map.text(
        0.02, 0.98, "", transform=ax_map.transAxes, va="top", ha="left",
        fontsize=8.3, family="monospace", color="#111827",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor="#cbd5e1", alpha=0.92),
        zorder=11,
    )
    blk_banner = ax_map.text(
        0.50, 0.92, "!! CAMERA BLACKOUT !!", transform=ax_map.transAxes, va="top", ha="center",
        fontsize=11.0, fontweight="bold", color="#ffffff",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#dc2626", edgecolor="#7f1d1d", alpha=0.95),
        visible=False, zorder=12,
    )
    ax_map.legend(loc="lower left", fontsize=7.8, framealpha=0.92, ncol=2)

    # Optional inset zoom for Eight apex
    ax_ins = None
    ins_b = ins_74 = ins_88 = ins_poly = ins_arr = None
    if zoom_xlim is not None and zoom_ylim is not None:
        ax_map.add_patch(patches.Rectangle((zoom_xlim[0], zoom_ylim[0]), zoom_xlim[1] - zoom_xlim[0], zoom_ylim[1] - zoom_ylim[0], fill=False, edgecolor="#f59e0b", linestyle="-.", linewidth=1.3, zorder=10))
        ax_ins = inset_axes(ax_map, width="36%", height="36%", loc="upper right", borderpad=1.0)
        ax_ins.set_xlim(*zoom_xlim)
        ax_ins.set_ylim(*zoom_ylim)
        ax_ins.set_aspect("equal", "box")
        ax_ins.grid(True, linestyle=":", alpha=0.4)
        ax_ins.set_xticks([])
        ax_ins.set_yticks([])
        ax_ins.set_title("Apex Zoom (R=5.3 cm)", fontsize=7.8, fontweight="bold", color="#b45309", pad=2)
        ax_ins.plot(rx, ry, linestyle="--", linewidth=1.2, color="#6b7280", alpha=0.9)
        (ins_b,) = ax_ins.plot([], [], color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.8)
        (ins_74,) = ax_ins.plot([], [], color="#2563eb", linestyle="-", linewidth=1.7, alpha=0.85)
        (ins_88,) = ax_ins.plot([], [], color="#059669", linestyle="-", linewidth=2.4, alpha=0.98)
        ins_poly = patches.Polygon(_robot_polygon(r8["x"][0], r8["y"][0], r8["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#10b981", edgecolor="#065f46", linewidth=1.3, alpha=0.55, zorder=7)
        ax_ins.add_patch(ins_poly)
        ins_arr = patches.FancyArrow(r8["x"][0], r8["y"][0], 7.0 * math.cos(r8["theta"][0]), 7.0 * math.sin(r8["theta"][0]), width=1.0, head_width=2.6, head_length=2.4, facecolor="#065f46", edgecolor="#065f46", alpha=0.95, zorder=8)
        ax_ins.add_patch(ins_arr)

    # ---- Right Panel: Real-time CTE(t) ----
    t_all = r8["t"]
    ax_cte.set_xlim(0.0, float(t_all[-1]) + 0.1)
    y_max = max(2.2, min(18.0, max(float(np.max(rb["orig_cte"])), float(np.max(r7["orig_cte"])), float(np.max(r8["orig_cte"]))) * 1.12))
    ax_cte.set_ylim(0.0, y_max)
    ax_cte.grid(True, linestyle=":", alpha=0.5, color="#9ca3af")
    ax_cte.set_xlabel("Time t (s)", fontsize=9.5)
    ax_cte.set_ylabel("Cross-Track Error CTE (cm)", fontsize=9.5)
    ax_cte.set_title("Real-Time Tracking Error CTE(t)", fontsize=10.5, fontweight="bold", color="#1f2937")
    ax_cte.axhline(1.0, color="#10b981", linestyle="--", linewidth=1.3, alpha=0.85, label="Sub-1cm Target (1.0 cm)")

    # Shade Camera Blackout intervals
    blk_mask = r8["blackout"] | r7["blackout"]
    in_blk = False
    b_start = 0.0
    blk_labeled = False
    for idx_t, is_b in enumerate(blk_mask):
        if is_b and not in_blk:
            in_blk = True
            b_start = float(t_all[idx_t])
        elif (not is_b) and in_blk:
            in_blk = False
            ax_cte.axvspan(b_start, float(t_all[idx_t]), color="#fca5a5", alpha=0.35, label=None if blk_labeled else "Camera Blackout")
            blk_labeled = True
    if in_blk:
        ax_cte.axvspan(b_start, float(t_all[-1]), color="#fca5a5", alpha=0.35, label=None if blk_labeled else "Camera Blackout")

    (c_base,) = ax_cte.plot([], [], color="#dc2626", linestyle="--", linewidth=1.6, label="Base Law")
    (c_74,) = ax_cte.plot([], [], color="#2563eb", linestyle="-", linewidth=1.8, label="74M")
    (c_88,) = ax_cte.plot([], [], color="#059669", linestyle="-", linewidth=2.4, label="88M_Best")
    t_cursor = ax_cte.axvline(0.0, color="#374151", linestyle=":", linewidth=1.1, alpha=0.7)

    rmse_b = float(np.sqrt(np.mean(rb["orig_cte"] ** 2)))
    rmse_7 = float(np.sqrt(np.mean(r7["orig_cte"] ** 2)))
    rmse_8 = float(np.sqrt(np.mean(r8["orig_cte"] ** 2)))
    stats_box = (
        f"Summary (Full Ep):\n"
        f"Base: RMSE={rmse_b:.2f} | Max={np.max(rb['orig_cte']):.2f} cm" + (" [OOB]" if rb["oob_step"] is not None else "") + "\n"
        f"74M : RMSE={rmse_7:.2f} | Max={np.max(r7['orig_cte']):.2f} cm" + (" [OOB]" if r7["oob_step"] is not None else "") + "\n"
        f"88M : RMSE={rmse_8:.2f} | Max={np.max(r8['orig_cte']):.2f} cm" + (" [OOB]" if r8["oob_step"] is not None else "")
    )
    ax_cte.text(
        0.98, 0.98, stats_box, transform=ax_cte.transAxes, va="top", ha="right",
        fontsize=8.0, family="monospace", color="#111827",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor="#cbd5e1", alpha=0.92),
        zorder=10,
    )
    ax_cte.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    state_refs = {"b_arr": b_arrow, "m74_arr": m74_arrow, "m88_arr": m88_arrow, "ins_arr": ins_arr}

    def update(frame: int) -> List[Any]:
        s0 = max(0, frame - 110)
        b_end = frame + 1 if rb["oob_step"] is None else min(frame + 1, rb["oob_step"] + 1)
        b_trail.set_data(rb["x"][max(0, b_end - 110) : b_end], rb["y"][max(0, b_end - 110) : b_end])
        m74_trail.set_data(r7["x"][s0 : frame + 1], r7["y"][s0 : frame + 1])
        m88_trail.set_data(r8["x"][s0 : frame + 1], r8["y"][s0 : frame + 1])

        bf = min(frame, b_end - 1)
        b_poly.set_xy(_robot_polygon(rb["x"][bf], rb["y"][bf], rb["theta"][bf], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
        m74_poly.set_xy(_robot_polygon(r7["x"][frame], r7["y"][frame], r7["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
        m88_poly.set_xy(_robot_polygon(r8["x"][frame], r8["y"][frame], r8["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))

        state_refs["b_arr"].remove()
        state_refs["m74_arr"].remove()
        state_refs["m88_arr"].remove()
        state_refs["b_arr"] = patches.FancyArrow(rb["x"][bf], rb["y"][bf], 8.0 * math.cos(rb["theta"][bf]), 8.0 * math.sin(rb["theta"][bf]), width=1.1, head_width=3.0, head_length=2.8, facecolor="#dc2626", edgecolor="#dc2626", alpha=0.75, zorder=8)
        state_refs["m74_arr"] = patches.FancyArrow(r7["x"][frame], r7["y"][frame], 8.5 * math.cos(r7["theta"][frame]), 8.5 * math.sin(r7["theta"][frame]), width=1.2, head_width=3.2, head_length=3.0, facecolor="#2563eb", edgecolor="#2563eb", alpha=0.85, zorder=8)
        state_refs["m88_arr"] = patches.FancyArrow(r8["x"][frame], r8["y"][frame], 9.5 * math.cos(r8["theta"][frame]), 9.5 * math.sin(r8["theta"][frame]), width=1.4, head_width=3.6, head_length=3.4, facecolor="#065f46", edgecolor="#065f46", alpha=0.98, zorder=9)
        ax_map.add_patch(state_refs["b_arr"])
        ax_map.add_patch(state_refs["m74_arr"])
        ax_map.add_patch(state_refs["m88_arr"])

        oob_tag = " [OOB!]" if (rb["oob_step"] is not None and frame >= rb["oob_step"]) else ""
        hud_map.set_text(
            f"t = {r8['t'][frame]:5.2f} s\n"
            f"Base CTE = {rb['cte_cm'][bf]:5.2f} cm{oob_tag}\n"
            f"74M  CTE = {r7['cte_cm'][frame]:5.2f} cm\n"
            f"88M  CTE = {r8['cte_cm'][frame]:5.2f} cm"
        )
        is_blk = bool(r8["blackout"][frame] or r7["blackout"][frame])
        blk_banner.set_visible(is_blk and (frame % 2 == 0))

        if ax_ins is not None and ins_b is not None:
            ins_b.set_data(rb["x"][max(0, b_end - 80) : b_end], rb["y"][max(0, b_end - 80) : b_end])
            ins_74.set_data(r7["x"][max(0, frame - 80) : frame + 1], r7["y"][max(0, frame - 80) : frame + 1])
            ins_88.set_data(r8["x"][max(0, frame - 80) : frame + 1], r8["y"][max(0, frame - 80) : frame + 1])
            ins_poly.set_xy(_robot_polygon(r8["x"][frame], r8["y"][frame], r8["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
            if state_refs["ins_arr"] is not None:
                state_refs["ins_arr"].remove()
            state_refs["ins_arr"] = patches.FancyArrow(r8["x"][frame], r8["y"][frame], 7.0 * math.cos(r8["theta"][frame]), 7.0 * math.sin(r8["theta"][frame]), width=1.0, head_width=2.6, head_length=2.4, facecolor="#065f46", edgecolor="#065f46", alpha=0.95, zorder=8)
            ax_ins.add_patch(state_refs["ins_arr"])

        c_base.set_data(rb["t"][:b_end], rb["cte_cm"][:b_end])
        c_74.set_data(r7["t"][: frame + 1], r7["cte_cm"][: frame + 1])
        c_88.set_data(r8["t"][: frame + 1], r8["cte_cm"][: frame + 1])
        t_cursor.set_xdata([float(r8["t"][frame]), float(r8["t"][frame])])
        return []

    _anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000.0 / fps, blit=False)
    _anim._init_draw()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(fps), (width_px, height_px))
    for f_idx in range(n_frames):
        update(f_idx)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
        if rgb.shape[1] != width_px or rgb.shape[0] != height_px:
            rgb = cv2.resize(rgb, (width_px, height_px), interpolation=cv2.INTER_AREA)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()
    plt.close(fig)


def main() -> None:
    w_dir = Path(r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl")
    out_dir = PROJECT_ROOT / "outputs" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    specs = [
        (
            "01_rounded_rect_standard.mp4",
            "01. Rounded_Rect (Standard: 32 cm/s, 40 ms delay) — Base Law vs 74M vs 88M_Best",
            {
                "traj_type": "rounded_rect", "scale_x": 0.29, "scale_y": 0.29, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4203, 300, 0.0, None, None,
        ),
        (
            "02_eight_apex_zoom.mp4",
            "02. Eight (Standard: 32 cm/s, 40 ms delay, Apex R=5.3 cm Zoom) — Base Law vs 74M vs 88M_Best",
            {
                "traj_type": "eight", "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4202, 300, 0.0, (12.0, 34.0), (-11.0, 11.0),
        ),
        (
            "03_spiral_unseen_stress.mp4",
            "03. Spiral_Smooth (Unseen + Stress: 2x250 ms Camera Blackout & Slip) — Base Law vs 74M vs 88M_Best",
            {
                "traj_type": "Spiral_Smooth", "scale_x": 0.28, "scale_y": 0.28, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.08, "cam_delay_s": 0.04,
                "load_kg": 0.5, "deadzone_pwm": 4.0, "rf_p_drop": 0.04, "cam_p_drop": 0.03,
                "motor_lag_s": 0.07, "lat_slip_coeff": 0.03,
                "forced_blackout_steps": (90, 210), "forced_blackout_dur_s": 0.25,
                "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            5202, 350, 0.015, None, None,
        ),
        (
            "04_asym_clover_unseen.mp4",
            "04. Asym_Clover (Unseen Zero-Shot: 3 Asymmetric Lobes, 32 cm/s) — Base Law vs 74M vs 88M_Best",
            {
                "traj_type": "Asym_Clover", "scale_x": 0.28, "scale_y": 0.28, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            5107, 350, 0.0, None, None,
        ),
    ]

    for fname, title, sc, sd, n_steps, spike_p, zxlim, zylim in specs:
        rb = rollout_controller(sc, None, None, seed=sd, max_steps=n_steps, ang_spike_prob=spike_p)
        r7 = rollout_controller(sc, m74, vn74, seed=sd, max_steps=n_steps, ang_spike_prob=spike_p)
        r8 = rollout_controller(sc, m88, vn88, seed=sd, max_steps=n_steps, ang_spike_prob=spike_p)
        out_p = out_dir / fname
        render_2panel_video(title, rb, r7, r8, out_p, zoom_xlim=zxlim, zoom_ylim=zylim, fps=20)
        print(
            f"[Rendered] {fname} ({out_p.stat().st_size:,} bytes) | "
            f"Base={np.sqrt(np.mean(rb['cte_cm']**2)):.2f}(oob={int(np.any(rb['oob']))}) | "
            f"74M={np.sqrt(np.mean(r7['cte_cm']**2)):.2f} | "
            f"88M={np.sqrt(np.mean(r8['cte_cm']**2)):.2f} cm"
        )

    dv74.close()
    dv88.close()


if __name__ == "__main__":
    main()
