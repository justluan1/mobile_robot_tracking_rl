"""Render 4 separate 15.0s (300 frames @ 20 FPS, 1600x900) Dark-Tech comparison MP4s.

Compares:
  - 95M (38D Wheel-FF, #00E676 solid)
  - Base Law Only (act = [0, 0], #FF5252 dashed)

Outputs to outputs/videos/:
  1. 01_eight_15s.mp4
  2. 02_butterfly_15s.mp4
  3. 03_rounded_rect_15s.mp4
  4. 04_spiral_unseen_stress_15s.mp4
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
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import envs.mobile_robot_tracking_env as env_mod
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from models.physics_residual_core import HALF_AXLE_M

_u9 = importlib.import_module("scripts.eval_unseen_9_trajectories")
UnseenReferenceTrajectory = _u9.UnseenReferenceTrajectory

_rv = importlib.import_module("scripts.04_render_tracking_video")
ROBOT_BODY_LEN_CM = _rv.ROBOT_BODY_LEN_CM
ROBOT_BODY_WID_CM = _rv.ROBOT_BODY_WID_CM
_robot_polygon = _rv._robot_polygon


def _wheel_polygons(x_cm: float, y_cm: float, theta_rad: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return left & right wheel polygons in cm for differential-drive robot visualization."""
    wl, ww = 6.2, 2.4
    hy = 0.5 * ROBOT_BODY_WID_CM + 0.6
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    base = np.array([[-0.5 * wl, -0.5 * ww], [0.5 * wl, -0.5 * ww], [0.5 * wl, 0.5 * ww], [-0.5 * wl, 0.5 * ww]])
    left = (base + np.array([0.0, hy])) @ rot.T + np.array([x_cm, y_cm])
    right = (base + np.array([0.0, -hy])) @ rot.T + np.array([x_cm, y_cm])
    return left, right


def rollout_15s(
    scenario: Dict[str, Any],
    model: Optional[PPO],
    vec_norm: Optional[VecNormalize],
    seed: int,
    ang_spike_prob: float = 0.0,
) -> Dict[str, Any]:
    """Run 300-step (15.0s) episode and log pose, CTE, blackout, and wheel velocities."""
    orig_ref = env_mod.ReferenceTrajectory
    env_mod.ReferenceTrajectory = UnseenReferenceTrajectory
    try:
        env = MobileRobotTrackingEnv(
            max_episode_steps=300,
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

        t_arr, x_arr, y_arr, th_arr, cte_arr = [], [], [], [], []
        blk_arr, oob_arr = [], []
        vl_ref_arr, vr_ref_arr, vl_act_arr, vr_act_arr = [], [], [], []

        for _ in range(300):
            if model is None or vec_norm is None:
                act = np.zeros(2, dtype=np.float32)
            else:
                n_obs = vec_norm.normalize_obs(obs[None, :])
                act_p, _ = model.predict(n_obs, deterministic=True)
                act = act_p[0]

            s_akf = env.core.s_prev if env.core.s_prev is not None else 0.0
            vl_r, vr_r, _, _ = env.core.compute_wheel_velocity_profile(env.traj, env.core.t_ref, s_akf, dt=env.dt_outer)

            obs, _, term, trunc, info = env.step(act)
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
        "ref_x": ref_x, "ref_y": ref_y,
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


def _pad_to_300(r: Dict[str, Any]) -> Dict[str, Any]:
    cur = len(r["t"])
    out = dict(r)
    out["orig_len"] = cur
    out["oob_hit"] = bool(np.any(r["oob"]))
    if cur >= 300:
        return out
    pad = 300 - cur
    out["t"] = np.concatenate([r["t"], r["t"][-1] + np.arange(1, pad + 1) * 0.05])
    for k in ("x", "y", "theta", "cte_cm", "vl_ref", "vr_ref", "vl_act", "vr_act"):
        out[k] = np.concatenate([r[k], np.full(pad, r[k][-1])])
    out["blackout"] = np.concatenate([r["blackout"], np.full(pad, False, dtype=bool)])
    out["oob"] = np.concatenate([r["oob"], np.full(pad, bool(r["oob"][-1]), dtype=bool)])
    return out


def render_dark_tech_15s(
    title: str,
    r_base: Dict[str, Any],
    r_95: Dict[str, Any],
    out_mp4: Path,
    fps: int = 20,
    width_px: int = 1600,
    height_px: int = 900,
) -> None:
    rb = _pad_to_300(r_base)
    r9 = _pad_to_300(r_95)
    n_frames = 300

    bg_fig = "#0B0F19"
    bg_ax = "#111827"
    grid_c = "#1F2937"
    txt_c = "#F9FAFB"
    sub_c = "#9CA3AF"
    c_95 = "#00E676"
    c_base = "#FF5252"

    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor=bg_fig)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0], left=0.045, right=0.975, top=0.905, bottom=0.075, wspace=0.18, hspace=0.28)
    fig.suptitle(title, fontsize=14.0, fontweight="bold", color=txt_c)

    ax_map = fig.add_subplot(gs[:, 0], facecolor=bg_ax)
    ax_cte = fig.add_subplot(gs[0, 1], facecolor=bg_ax)
    ax_whl = fig.add_subplot(gs[1, 1], facecolor=bg_ax)

    for ax in (ax_map, ax_cte, ax_whl):
        for sp in ax.spines.values():
            sp.set_color("#374151")
        ax.tick_params(colors=sub_c, labelsize=9.0)
        ax.grid(True, linestyle=":", alpha=0.6, color=grid_c)

    # ---- Left Panel: 2D Top-Down ----
    ax_map.set_xlim(-52, 52)
    ax_map.set_ylim(-52, 52)
    ax_map.set_aspect("equal", "box")
    ax_map.set_xlabel("X (cm)", fontsize=10.0, color=sub_c)
    ax_map.set_ylabel("Y (cm)", fontsize=10.0, color=sub_c)
    ax_map.set_title("2D Top-Down Trajectory & Differential-Drive Pose", fontsize=11.0, fontweight="bold", color=txt_c)

    ax_map.add_patch(patches.Rectangle((-50, -50), 100, 100, fill=False, edgecolor="#4B5563", linewidth=1.4))
    ax_map.add_patch(patches.Rectangle((-49, -49), 98, 98, fill=False, edgecolor="#EF4444", linestyle=":", linewidth=1.1, alpha=0.65, label="OOB Limit (±49 cm)"))
    ax_map.add_patch(patches.Rectangle((-42.5, -42.5), 85, 85, fill=False, edgecolor="#F59E0B", linestyle="--", linewidth=0.9, alpha=0.45, label="CBF Safe Corridor"))

    rx = np.append(r9["ref_x"], r9["ref_x"][0])
    ry = np.append(r9["ref_y"], r9["ref_y"][0])
    ax_map.plot(rx, ry, linestyle="--", linewidth=1.4, color="#9CA3AF", alpha=0.75, label="Reference", zorder=1)

    (b_trail,) = ax_map.plot([], [], color=c_base, linestyle="--", linewidth=1.8, alpha=0.80, label="Base Law (act=0)", zorder=2)
    (m_trail,) = ax_map.plot([], [], color=c_95, linestyle="-", linewidth=2.6, alpha=0.96, label="95M (38D Wheel-FF)", zorder=3)

    b_poly = patches.Polygon(_robot_polygon(rb["x"][0], rb["y"][0], rb["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#7F1D1D", edgecolor=c_base, linewidth=1.1, alpha=0.42, zorder=4)
    m_poly = patches.Polygon(_robot_polygon(r9["x"][0], r9["y"][0], r9["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#065F46", edgecolor=c_95, linewidth=1.6, alpha=0.70, zorder=5)
    lw0, rw0 = _wheel_polygons(r9["x"][0], r9["y"][0], r9["theta"][0])
    m_wl = patches.Polygon(lw0, closed=True, facecolor="#D1FAE5", edgecolor=c_95, linewidth=0.9, zorder=6)
    m_wr = patches.Polygon(rw0, closed=True, facecolor="#D1FAE5", edgecolor=c_95, linewidth=0.9, zorder=6)
    ax_map.add_patch(b_poly)
    ax_map.add_patch(m_poly)
    ax_map.add_patch(m_wl)
    ax_map.add_patch(m_wr)

    b_arr = patches.FancyArrow(rb["x"][0], rb["y"][0], 8.0 * math.cos(rb["theta"][0]), 8.0 * math.sin(rb["theta"][0]), width=1.1, head_width=3.0, head_length=2.8, facecolor=c_base, edgecolor=c_base, alpha=0.80, zorder=7)
    m_arr = patches.FancyArrow(r9["x"][0], r9["y"][0], 9.5 * math.cos(r9["theta"][0]), 9.5 * math.sin(r9["theta"][0]), width=1.4, head_width=3.6, head_length=3.4, facecolor=c_95, edgecolor=c_95, alpha=0.98, zorder=8)
    ax_map.add_patch(b_arr)
    ax_map.add_patch(m_arr)

    hud_map = ax_map.text(
        0.02, 0.98, "", transform=ax_map.transAxes, va="top", ha="left",
        fontsize=9.0, family="monospace", color=txt_c,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1F2937", edgecolor="#374151", alpha=0.92),
        zorder=11,
    )
    blk_banner = ax_map.text(
        0.50, 0.93, "!! CAMERA BLACKOUT (250ms) !!", transform=ax_map.transAxes, va="top", ha="center",
        fontsize=11.5, fontweight="bold", color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#DC2626", edgecolor="#FCA5A5", alpha=0.96),
        visible=False, zorder=12,
    )
    ax_map.legend(loc="lower left", fontsize=8.3, facecolor="#1F2937", edgecolor="#374151", labelcolor=txt_c, ncol=2)

    # ---- Top-Right Panel: Real-Time CTE(t) ----
    ax_cte.set_xlim(0.0, 15.0)
    y_max = max(2.0, min(16.0, max(float(np.max(r_base["cte_cm"])), float(np.max(r_95["cte_cm"]))) * 1.12))
    ax_cte.set_ylim(0.0, y_max)
    ax_cte.set_xlabel("Time t (s)", fontsize=9.5, color=sub_c)
    ax_cte.set_ylabel("CTE (cm)", fontsize=9.5, color=sub_c)
    ax_cte.set_title("Cross-Track Error CTE(t) — Sub-1cm Target", fontsize=10.5, fontweight="bold", color=txt_c)
    ax_cte.axhline(1.0, color="#10B981", linestyle="--", linewidth=1.3, alpha=0.85, label="Sub-1cm Target (1.0 cm)")

    in_blk = False
    b_start = 0.0
    blk_labeled = False
    for idx_t, is_b in enumerate(r9["blackout"]):
        if is_b and not in_blk:
            in_blk = True
            b_start = float(r9["t"][idx_t])
        elif (not is_b) and in_blk:
            in_blk = False
            ax_cte.axvspan(b_start, float(r9["t"][idx_t]), color="#EF4444", alpha=0.25, label=None if blk_labeled else "Blackout")
            ax_whl.axvspan(b_start, float(r9["t"][idx_t]), color="#EF4444", alpha=0.25)
            blk_labeled = True
    if in_blk:
        ax_cte.axvspan(b_start, float(r9["t"][-1]), color="#EF4444", alpha=0.25, label=None if blk_labeled else "Blackout")
        ax_whl.axvspan(b_start, float(r9["t"][-1]), color="#EF4444", alpha=0.25)

    (c_base_ln,) = ax_cte.plot([], [], color=c_base, linestyle="--", linewidth=1.8, label="Base Law")
    (c_95_ln,) = ax_cte.plot([], [], color=c_95, linestyle="-", linewidth=2.3, label="95M")
    t_cur_cte = ax_cte.axvline(0.0, color="#E5E7EB", linestyle=":", linewidth=1.0, alpha=0.65)
    hud_cte = ax_cte.text(
        0.98, 0.96, "", transform=ax_cte.transAxes, va="top", ha="right",
        fontsize=8.5, family="monospace", color=txt_c,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#1F2937", edgecolor="#374151", alpha=0.90),
    )
    ax_cte.legend(loc="upper left", fontsize=8.0, facecolor="#1F2937", edgecolor="#374151", labelcolor=txt_c)

    # ---- Bottom-Right Panel: Wheel Velocities v_L, v_R ----
    ax_whl.set_xlim(0.0, 15.0)
    ax_whl.set_ylim(-25.0, 48.0)
    ax_whl.set_xlabel("Time t (s)", fontsize=9.5, color=sub_c)
    ax_whl.set_ylabel("Wheel Speed (cm/s)", fontsize=9.5, color=sub_c)
    ax_whl.set_title("95M Wheel-Velocity Tracking: Reference vs Actual (v_L, v_R)", fontsize=10.5, fontweight="bold", color=txt_c)
    ax_whl.axhline(0.0, color="#4B5563", linewidth=0.9)

    (wl_ref_ln,) = ax_whl.plot([], [], color="#38BDF8", linestyle="--", linewidth=1.4, alpha=0.85, label="v_L_ref")
    (wr_ref_ln,) = ax_whl.plot([], [], color="#FBBF24", linestyle="--", linewidth=1.4, alpha=0.85, label="v_R_ref")
    (wl_act_ln,) = ax_whl.plot([], [], color="#38BDF8", linestyle="-", linewidth=2.0, label="v_L_95M")
    (wr_act_ln,) = ax_whl.plot([], [], color="#FBBF24", linestyle="-", linewidth=2.0, label="v_R_95M")
    t_cur_whl = ax_whl.axvline(0.0, color="#E5E7EB", linestyle=":", linewidth=1.0, alpha=0.65)
    ax_whl.legend(loc="lower left", fontsize=8.0, facecolor="#1F2937", edgecolor="#374151", labelcolor=txt_c, ncol=4)

    refs = {"b_arr": b_arr, "m_arr": m_arr}

    def update(frame: int) -> List[Any]:
        b_end = min(frame + 1, rb["orig_len"])
        bf = b_end - 1
        s0 = max(0, frame - 100)
        bs0 = max(0, b_end - 100)

        b_trail.set_data(rb["x"][bs0:b_end], rb["y"][bs0:b_end])
        m_trail.set_data(r9["x"][s0 : frame + 1], r9["y"][s0 : frame + 1])

        b_poly.set_xy(_robot_polygon(rb["x"][bf], rb["y"][bf], rb["theta"][bf], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
        m_poly.set_xy(_robot_polygon(r9["x"][frame], r9["y"][frame], r9["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
        lw, rw = _wheel_polygons(r9["x"][frame], r9["y"][frame], r9["theta"][frame])
        m_wl.set_xy(lw)
        m_wr.set_xy(rw)

        refs["b_arr"].remove()
        refs["m_arr"].remove()
        refs["b_arr"] = patches.FancyArrow(rb["x"][bf], rb["y"][bf], 8.0 * math.cos(rb["theta"][bf]), 8.0 * math.sin(rb["theta"][bf]), width=1.1, head_width=3.0, head_length=2.8, facecolor=c_base, edgecolor=c_base, alpha=0.80, zorder=7)
        refs["m_arr"] = patches.FancyArrow(r9["x"][frame], r9["y"][frame], 9.5 * math.cos(r9["theta"][frame]), 9.5 * math.sin(r9["theta"][frame]), width=1.4, head_width=3.6, head_length=3.4, facecolor=c_95, edgecolor=c_95, alpha=0.98, zorder=8)
        ax_map.add_patch(refs["b_arr"])
        ax_map.add_patch(refs["m_arr"])

        oob_tag = " [OOB!]" if (rb["oob_hit"] and frame >= rb["orig_len"] - 1) else ""
        hud_map.set_text(
            f"t = {r9['t'][frame]:5.2f} / 15.00 s\n"
            f"Base CTE = {rb['cte_cm'][bf]:5.2f} cm{oob_tag}\n"
            f"95M  CTE = {r9['cte_cm'][frame]:5.2f} cm"
        )
        blk_banner.set_visible(bool(r9["blackout"][frame]) and (frame % 2 == 0))

        c_base_ln.set_data(rb["t"][:b_end], rb["cte_cm"][:b_end])
        c_95_ln.set_data(r9["t"][: frame + 1], r9["cte_cm"][: frame + 1])
        t_cur_cte.set_xdata([float(r9["t"][frame]), float(r9["t"][frame])])

        live_rmse_b = float(np.sqrt(np.mean(rb["cte_cm"][:b_end] ** 2)))
        live_rmse_9 = float(np.sqrt(np.mean(r9["cte_cm"][: frame + 1] ** 2)))
        hud_cte.set_text(
            f"Live RMSE:\n"
            f"Base: {live_rmse_b:.2f} cm (Cur {rb['cte_cm'][bf]:.2f})\n"
            f"95M : {live_rmse_9:.2f} cm (Cur {r9['cte_cm'][frame]:.2f})"
        )

        wl_ref_ln.set_data(r9["t"][: frame + 1], r9["vl_ref"][: frame + 1])
        wr_ref_ln.set_data(r9["t"][: frame + 1], r9["vr_ref"][: frame + 1])
        wl_act_ln.set_data(r9["t"][: frame + 1], r9["vl_act"][: frame + 1])
        wr_act_ln.set_data(r9["t"][: frame + 1], r9["vr_act"][: frame + 1])
        t_cur_whl.set_xdata([float(r9["t"][frame]), float(r9["t"][frame])])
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
    out_dir = PROJECT_ROOT / "outputs" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    dv95 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vn95 = VecNormalize.load(str(PROJECT_ROOT / "models" / "checkpoints" / "vec_normalize_95M.pkl"), dv95)
    vn95.training = False
    vn95.norm_reward = False
    m95 = PPO.load(str(PROJECT_ROOT / "models" / "checkpoints" / "best_sub1cm_95M.zip"), device="cpu")

    specs = [
        (
            "01_eight_15s.mp4",
            "01. Eight (Standard 32 cm/s, 40 ms delay, R_min = 5.3 cm) — 95M Wheel-FF vs Base Law",
            {
                "traj_type": "eight", "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4202, 0.0,
        ),
        (
            "02_butterfly_15s.mp4",
            "02. Butterfly (Standard 32 cm/s, 40 ms delay) — 95M Wheel-FF vs Base Law",
            {
                "traj_type": "butterfly", "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4200, 0.0,
        ),
        (
            "03_rounded_rect_15s.mp4",
            "03. Rounded_Rect (Standard 32 cm/s, 40 ms delay) — 95M Wheel-FF vs Base Law",
            {
                "traj_type": "rounded_rect", "scale_x": 0.29, "scale_y": 0.29, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4203, 0.0,
        ),
        (
            "04_spiral_unseen_stress_15s.mp4",
            "04. Spiral_Smooth (Unseen + Stress: 2x250 ms Camera Blackout & Slip) — 95M Wheel-FF vs Base Law",
            {
                "traj_type": "Spiral_Smooth", "scale_x": 0.28, "scale_y": 0.28, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.08, "cam_delay_s": 0.04,
                "load_kg": 0.5, "deadzone_pwm": 4.0, "rf_p_drop": 0.04, "cam_p_drop": 0.03,
                "motor_lag_s": 0.07, "lat_slip_coeff": 0.03,
                "forced_blackout_steps": (90, 210), "forced_blackout_dur_s": 0.25,
                "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            5202, 0.015,
        ),
    ]

    for fname, title, sc, sd, spk in specs:
        rb = rollout_15s(sc, None, None, seed=sd, ang_spike_prob=spk)
        r9 = rollout_15s(sc, m95, vn95, seed=sd, ang_spike_prob=spk)
        out_p = out_dir / fname
        render_dark_tech_15s(title, rb, r9, out_p, fps=20, width_px=1600, height_px=900)
        cap = cv2.VideoCapture(str(out_p))
        n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        print(
            f"[Rendered] {fname} ({out_p.stat().st_size:,} bytes, {n_f} frames @ {fps_v:.1f} fps = {n_f/fps_v:.1f}s) | "
            f"Base={np.sqrt(np.mean(rb['cte_cm']**2)):.3f} (oob={int(np.any(rb['oob']))}) | "
            f"95M={np.sqrt(np.mean(r9['cte_cm']**2)):.3f} cm"
        )

    dv95.close()


if __name__ == "__main__":
    main()
