"""Render 4 separate 15.0s (300 frames @ 20 FPS, 1560x800) light-theme comparison MP4s.

Visualizes the promoted 105M (R9_final) champion against 95M Wheel-FF and Base Law Only:
  - Base Law (act = [0, 0])       -- dashed red (#dc2626)
  - 95M (Wheel-FF baseline)       -- solid blue (#2563eb)
  - 105M (R9_final champion)      -- bold emerald green (#059669)

Panels (clean light academic theme):
  - Left:         2D Top-Down Trajectory & Robot Pose (with differential wheels & heading)
  - Top-Right:    Real-Time Tracking Error CTE(t) + Sub-1cm Target + Full-Ep Summary
  - Bottom-Right: 105M Wheel-Velocity Tracking Profile: Reference vs Actual (v_L, v_R)

Outputs to outputs/videos/:
  1. 01_eight_105m_15s.mp4
  2. 02_butterfly_105m_15s.mp4
  3. 03_rounded_rect_105m_15s.mp4
  4. 04_spiral_unseen_stress_105m_15s.mp4
"""

import importlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def _wheel_polygons(x_cm: float, y_cm: float, theta_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Return left & right wheel polygons (cm) for differential-drive robot visualization."""
    wl, ww = 6.2, 2.3
    hy = 0.5 * ROBOT_BODY_WID_CM + 0.55
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    base = np.array(
        [[-0.5 * wl, -0.5 * ww], [0.5 * wl, -0.5 * ww], [0.5 * wl, 0.5 * ww], [-0.5 * wl, 0.5 * ww]],
        dtype=np.float64,
    )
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
    """Run one deterministic 300-step (15.0s) episode and record pose, CTE, and wheel speeds."""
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
            vl_r, vr_r, _, _ = env.core.compute_wheel_velocity_profile(
                env.traj, env.core.t_ref, s_akf, dt=env.dt_outer
            )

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


def _pad_to_300(r: Dict[str, Any]) -> Dict[str, Any]:
    """Hold final pose if episode terminated early (OOB) so all curves stay synchronized."""
    cur = len(r["t"])
    out = dict(r)
    out["orig_len"] = cur
    out["orig_cte"] = r["cte_cm"]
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


def render_light_15s_video(
    title: str,
    r_base: Dict[str, Any],
    r_95: Dict[str, Any],
    r_105: Dict[str, Any],
    out_mp4: Path,
    fps: int = 20,
    width_px: int = 1560,
    height_px: int = 800,
    preview_png: Optional[Path] = None,
    label_a: str = "95M (Wheel-FF)",
    label_b: str = "105M (R9_final)",
    short_a: str = "95M",
    short_b: str = "105M",
) -> None:
    """Render synchronized light-theme 3-panel (2D map + CTE + Wheel Velocities) 15s MP4."""
    rb = _pad_to_300(r_base)
    r9 = _pad_to_300(r_95)
    r10 = _pad_to_300(r_105)
    n_frames = 300

    c_base = "#dc2626"
    c_95 = "#2563eb"
    c_105 = "#059669"

    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#ffffff")
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.08, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.052, right=0.978, top=0.895, bottom=0.075,
        wspace=0.18, hspace=0.31,
    )
    fig.suptitle(title, fontsize=13.0, fontweight="bold", color="#111827")

    ax_map = fig.add_subplot(gs[:, 0], facecolor="#ffffff")
    ax_cte = fig.add_subplot(gs[0, 1], facecolor="#ffffff")
    ax_whl = fig.add_subplot(gs[1, 1], facecolor="#ffffff")

    # ---- Left Panel: 2D Top-Down Trajectory & Robot Pose ----
    ax_map.set_xlim(-52, 52)
    ax_map.set_ylim(-52, 52)
    ax_map.set_aspect("equal", "box")
    ax_map.grid(True, linestyle=":", alpha=0.45, color="#9ca3af")
    ax_map.set_xlabel("X (cm)", fontsize=9.5, color="#1f2937")
    ax_map.set_ylabel("Y (cm)", fontsize=9.5, color="#1f2937")
    ax_map.set_title("2D Top-Down Trajectory & Robot Pose", fontsize=10.8, fontweight="bold", color="#1f2937")

    ax_map.add_patch(patches.Rectangle((-50, -50), 100, 100, fill=False, edgecolor="#111827", linewidth=1.4, zorder=0))
    ax_map.add_patch(
        patches.Rectangle(
            (-49, -49), 98, 98, fill=False, edgecolor="#ef4444", linestyle=":", linewidth=1.0, alpha=0.65,
            label="OOB Limit (±49 cm)", zorder=0,
        )
    )

    rx = np.append(r10["ref_x"], r10["ref_x"][0])
    ry = np.append(r10["ref_y"], r10["ref_y"][0])
    ax_map.plot(rx, ry, linestyle="--", linewidth=1.3, color="#6b7280", alpha=0.85, label="Reference", zorder=1)

    (b_trail,) = ax_map.plot([], [], color=c_base, linestyle="--", linewidth=1.6, alpha=0.78, label="Base Law (act=0)", zorder=2)
    (m95_trail,) = ax_map.plot([], [], color=c_95, linestyle="-", linewidth=1.8, alpha=0.82, label=label_a, zorder=3)
    (m105_trail,) = ax_map.plot([], [], color=c_105, linestyle="-", linewidth=2.6, alpha=0.96, label=label_b, zorder=4)

    b_poly = patches.Polygon(_robot_polygon(rb["x"][0], rb["y"][0], rb["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#fecaca", edgecolor=c_base, linewidth=1.0, alpha=0.35, zorder=5)
    m95_poly = patches.Polygon(_robot_polygon(r9["x"][0], r9["y"][0], r9["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#bfdbfe", edgecolor=c_95, linewidth=1.2, alpha=0.40, zorder=6)
    m105_poly = patches.Polygon(_robot_polygon(r10["x"][0], r10["y"][0], r10["theta"][0], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM), closed=True, facecolor="#10b981", edgecolor="#065f46", linewidth=1.5, alpha=0.62, zorder=7)
    lw0, rw0 = _wheel_polygons(r10["x"][0], r10["y"][0], r10["theta"][0])
    m105_wl = patches.Polygon(lw0, closed=True, facecolor="#064e3b", edgecolor="#064e3b", linewidth=0.8, alpha=0.90, zorder=8)
    m105_wr = patches.Polygon(rw0, closed=True, facecolor="#064e3b", edgecolor="#064e3b", linewidth=0.8, alpha=0.90, zorder=8)
    ax_map.add_patch(b_poly)
    ax_map.add_patch(m95_poly)
    ax_map.add_patch(m105_poly)
    ax_map.add_patch(m105_wl)
    ax_map.add_patch(m105_wr)

    b_arr = patches.FancyArrow(rb["x"][0], rb["y"][0], 8.0 * math.cos(rb["theta"][0]), 8.0 * math.sin(rb["theta"][0]), width=1.1, head_width=3.0, head_length=2.8, facecolor=c_base, edgecolor=c_base, alpha=0.75, zorder=9)
    m95_arr = patches.FancyArrow(r9["x"][0], r9["y"][0], 8.5 * math.cos(r9["theta"][0]), 8.5 * math.sin(r9["theta"][0]), width=1.2, head_width=3.2, head_length=3.0, facecolor=c_95, edgecolor=c_95, alpha=0.85, zorder=9)
    m105_arr = patches.FancyArrow(r10["x"][0], r10["y"][0], 9.5 * math.cos(r10["theta"][0]), 9.5 * math.sin(r10["theta"][0]), width=1.4, head_width=3.6, head_length=3.4, facecolor="#065f46", edgecolor="#065f46", alpha=0.98, zorder=10)
    ax_map.add_patch(b_arr)
    ax_map.add_patch(m95_arr)
    ax_map.add_patch(m105_arr)

    hud_map = ax_map.text(
        0.02, 0.98, "", transform=ax_map.transAxes, va="top", ha="left",
        fontsize=8.3, family="monospace", color="#111827",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor="#cbd5e1", alpha=0.92),
        zorder=11,
    )
    blk_banner = ax_map.text(
        0.50, 0.92, "!! CAMERA BLACKOUT (250ms) !!", transform=ax_map.transAxes, va="top", ha="center",
        fontsize=10.8, fontweight="bold", color="#ffffff",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#dc2626", edgecolor="#7f1d1d", alpha=0.95),
        visible=False, zorder=12,
    )
    ax_map.legend(loc="lower left", fontsize=7.8, framealpha=0.92, ncol=2)

    # ---- Top-Right Panel: Real-Time Tracking Error CTE(t) ----
    ax_cte.set_xlim(0.0, 15.0)
    y_max = max(2.2, min(18.0, max(float(np.max(rb["orig_cte"])), float(np.max(r9["orig_cte"])), float(np.max(r10["orig_cte"]))) * 1.15))
    ax_cte.set_ylim(0.0, y_max)
    ax_cte.grid(True, linestyle=":", alpha=0.5, color="#9ca3af")
    ax_cte.set_xlabel("Time t (s)", fontsize=9.2, color="#1f2937")
    ax_cte.set_ylabel("CTE (cm)", fontsize=9.2, color="#1f2937")
    ax_cte.set_title("Real-Time Tracking Error CTE(t)", fontsize=10.5, fontweight="bold", color="#1f2937")
    ax_cte.axhline(1.0, color="#10b981", linestyle="--", linewidth=1.3, alpha=0.85, label="Sub-1cm Target (1.0 cm)")

    blk_mask = r10["blackout"] | r9["blackout"]
    in_blk = False
    b_start = 0.0
    blk_labeled = False
    for idx_t, is_b in enumerate(blk_mask):
        if is_b and not in_blk:
            in_blk = True
            b_start = float(r10["t"][idx_t])
        elif (not is_b) and in_blk:
            in_blk = False
            ax_cte.axvspan(b_start, float(r10["t"][idx_t]), color="#fca5a5", alpha=0.35, label=None if blk_labeled else "Blackout")
            ax_whl.axvspan(b_start, float(r10["t"][idx_t]), color="#fca5a5", alpha=0.35)
            blk_labeled = True
    if in_blk:
        ax_cte.axvspan(b_start, float(r10["t"][-1]), color="#fca5a5", alpha=0.35, label=None if blk_labeled else "Blackout")
        ax_whl.axvspan(b_start, float(r10["t"][-1]), color="#fca5a5", alpha=0.35)

    (c_base_ln,) = ax_cte.plot([], [], color=c_base, linestyle="--", linewidth=1.6, label="Base Law")
    (c_95_ln,) = ax_cte.plot([], [], color=c_95, linestyle="-", linewidth=1.8, label=short_a)
    (c_105_ln,) = ax_cte.plot([], [], color=c_105, linestyle="-", linewidth=2.4, label=short_b)
    t_cur_cte = ax_cte.axvline(0.0, color="#374151", linestyle=":", linewidth=1.1, alpha=0.7)

    rmse_b = float(np.sqrt(np.mean(rb["orig_cte"] ** 2)))
    rmse_9 = float(np.sqrt(np.mean(r9["orig_cte"] ** 2)))
    rmse_10 = float(np.sqrt(np.mean(r10["orig_cte"] ** 2)))
    stats_box = (
        f"Summary (Full Ep):\n"
        f"Base: RMSE={rmse_b:.2f} | Max={np.max(rb['orig_cte']):.2f} cm" + (" [OOB]" if rb["oob_hit"] else "") + "\n"
        f"{short_a:4s}: RMSE={rmse_9:.2f} | Max={np.max(r9['orig_cte']):.2f} cm" + (" [OOB]" if r9["oob_hit"] else "") + "\n"
        f"{short_b:4s}: RMSE={rmse_10:.2f} | Max={np.max(r10['orig_cte']):.2f} cm" + (" [OOB]" if r10["oob_hit"] else "")
    )
    ax_cte.text(
        0.98, 0.96, stats_box, transform=ax_cte.transAxes, va="top", ha="right",
        fontsize=7.9, family="monospace", color="#111827",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f9fafb", edgecolor="#cbd5e1", alpha=0.92),
        zorder=10,
    )
    ax_cte.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    # ---- Bottom-Right Panel: Wheel Velocities v_L, v_R ----
    ax_whl.set_xlim(0.0, 15.0)
    w_min = min(-18.0, float(min(np.min(r10["vl_ref"]), np.min(r10["vr_ref"]), np.min(r10["vl_act"]), np.min(r10["vr_act"]))) - 5.0)
    w_max = max(46.0, float(max(np.max(r10["vl_ref"]), np.max(r10["vr_ref"]), np.max(r10["vl_act"]), np.max(r10["vr_act"]))) + 6.0)
    ax_whl.set_ylim(w_min, w_max)
    ax_whl.grid(True, linestyle=":", alpha=0.5, color="#9ca3af")
    ax_whl.set_xlabel("Time t (s)", fontsize=9.2, color="#1f2937")
    ax_whl.set_ylabel("Wheel Speed (cm/s)", fontsize=9.2, color="#1f2937")
    ax_whl.set_title(f"{short_b} Wheel-Velocity Profile: Reference vs Actual (v_L, v_R)", fontsize=10.5, fontweight="bold", color="#1f2937")
    ax_whl.axhline(0.0, color="#9ca3af", linewidth=0.9)

    (wl_ref_ln,) = ax_whl.plot([], [], color="#0284c7", linestyle="--", linewidth=1.4, alpha=0.80, label="v_L_ref")
    (wr_ref_ln,) = ax_whl.plot([], [], color="#d97706", linestyle="--", linewidth=1.4, alpha=0.80, label="v_R_ref")
    (wl_act_ln,) = ax_whl.plot([], [], color="#0284c7", linestyle="-", linewidth=2.1, label=f"v_L_{short_b}")
    (wr_act_ln,) = ax_whl.plot([], [], color="#d97706", linestyle="-", linewidth=2.1, label=f"v_R_{short_b}")
    t_cur_whl = ax_whl.axvline(0.0, color="#374151", linestyle=":", linewidth=1.1, alpha=0.7)

    whl_rmse = float(np.sqrt(0.5 * np.mean((r10["vl_act"] - r10["vl_ref"]) ** 2 + (r10["vr_act"] - r10["vr_ref"]) ** 2)))
    hud_whl = ax_whl.text(
        0.98, 0.96, "", transform=ax_whl.transAxes, va="top", ha="right",
        fontsize=7.9, family="monospace", color="#111827",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f9fafb", edgecolor="#cbd5e1", alpha=0.92),
        zorder=10,
    )
    ax_whl.legend(loc="lower left", fontsize=7.8, framealpha=0.92, ncol=4)

    refs = {"b_arr": b_arr, "m95_arr": m95_arr, "m105_arr": m105_arr}

    def update(frame: int) -> List[Any]:
        s0 = max(0, frame - 110)
        b_end = min(frame + 1, rb["orig_len"])
        bf = b_end - 1

        b_trail.set_data(rb["x"][max(0, b_end - 110) : b_end], rb["y"][max(0, b_end - 110) : b_end])
        m95_trail.set_data(r9["x"][s0 : frame + 1], r9["y"][s0 : frame + 1])
        m105_trail.set_data(r10["x"][s0 : frame + 1], r10["y"][s0 : frame + 1])

        b_poly.set_xy(_robot_polygon(rb["x"][bf], rb["y"][bf], rb["theta"][bf], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
        m95_poly.set_xy(_robot_polygon(r9["x"][frame], r9["y"][frame], r9["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
        m105_poly.set_xy(_robot_polygon(r10["x"][frame], r10["y"][frame], r10["theta"][frame], ROBOT_BODY_LEN_CM, ROBOT_BODY_WID_CM))
        lw, rw = _wheel_polygons(r10["x"][frame], r10["y"][frame], r10["theta"][frame])
        m105_wl.set_xy(lw)
        m105_wr.set_xy(rw)

        refs["b_arr"].remove()
        refs["m95_arr"].remove()
        refs["m105_arr"].remove()
        refs["b_arr"] = patches.FancyArrow(rb["x"][bf], rb["y"][bf], 8.0 * math.cos(rb["theta"][bf]), 8.0 * math.sin(rb["theta"][bf]), width=1.1, head_width=3.0, head_length=2.8, facecolor=c_base, edgecolor=c_base, alpha=0.75, zorder=9)
        refs["m95_arr"] = patches.FancyArrow(r9["x"][frame], r9["y"][frame], 8.5 * math.cos(r9["theta"][frame]), 8.5 * math.sin(r9["theta"][frame]), width=1.2, head_width=3.2, head_length=3.0, facecolor=c_95, edgecolor=c_95, alpha=0.85, zorder=9)
        refs["m105_arr"] = patches.FancyArrow(r10["x"][frame], r10["y"][frame], 9.5 * math.cos(r10["theta"][frame]), 9.5 * math.sin(r10["theta"][frame]), width=1.4, head_width=3.6, head_length=3.4, facecolor="#065f46", edgecolor="#065f46", alpha=0.98, zorder=10)
        ax_map.add_patch(refs["b_arr"])
        ax_map.add_patch(refs["m95_arr"])
        ax_map.add_patch(refs["m105_arr"])

        oob_tag = " [OOB!]" if (rb["oob_hit"] and frame >= rb["orig_len"] - 1) else ""
        hud_map.set_text(
            f"t = {r10['t'][frame]:5.2f} / 15.00 s\n"
            f"Base CTE = {rb['cte_cm'][bf]:5.2f} cm{oob_tag}\n"
            f"{short_a:4s} CTE = {r9['cte_cm'][frame]:5.2f} cm\n"
            f"{short_b:4s} CTE = {r10['cte_cm'][frame]:5.2f} cm"
        )
        blk_banner.set_visible(bool(r10["blackout"][frame]) and (frame % 2 == 0))

        c_base_ln.set_data(rb["t"][:b_end], rb["cte_cm"][:b_end])
        c_95_ln.set_data(r9["t"][: frame + 1], r9["cte_cm"][: frame + 1])
        c_105_ln.set_data(r10["t"][: frame + 1], r10["cte_cm"][: frame + 1])
        t_cur_cte.set_xdata([float(r10["t"][frame]), float(r10["t"][frame])])

        wl_ref_ln.set_data(r10["t"][: frame + 1], r10["vl_ref"][: frame + 1])
        wr_ref_ln.set_data(r10["t"][: frame + 1], r10["vr_ref"][: frame + 1])
        wl_act_ln.set_data(r10["t"][: frame + 1], r10["vl_act"][: frame + 1])
        wr_act_ln.set_data(r10["t"][: frame + 1], r10["vr_act"][: frame + 1])
        t_cur_whl.set_xdata([float(r10["t"][frame]), float(r10["t"][frame])])
        hud_whl.set_text(
            f"WheelRMSE: {whl_rmse:4.2f} cm/s\n"
            f"v_L: {r10['vl_act'][frame]:5.1f} (ref {r10['vl_ref'][frame]:4.1f})\n"
            f"v_R: {r10['vr_act'][frame]:5.1f} (ref {r10['vr_ref'][frame]:4.1f})"
        )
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
        if preview_png is not None and f_idx == 75:
            fig.savefig(str(preview_png), dpi=dpi)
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

    dv105 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vn105 = VecNormalize.load(str(PROJECT_ROOT / "models" / "checkpoints" / "vec_normalize_105M.pkl"), dv105)
    vn105.training = False
    vn105.norm_reward = False
    m105 = PPO.load(str(PROJECT_ROOT / "models" / "checkpoints" / "best_sub1cm_105M.zip"), device="cpu")

    specs = [
        (
            "01_eight_105m_15s.mp4",
            "01. Eight (Standard: 32 cm/s, 40 ms delay, R_min = 5.3 cm) — Base Law vs 95M vs 105M (R9_final)",
            {
                "traj_type": "eight", "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4202, 0.0,
        ),
        (
            "02_butterfly_105m_15s.mp4",
            "02. Butterfly (Standard: 32 cm/s, 40 ms delay) — Base Law vs 95M vs 105M (R9_final)",
            {
                "traj_type": "butterfly", "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4200, 0.0,
        ),
        (
            "03_rounded_rect_105m_15s.mp4",
            "03. Rounded_Rect (Standard: 32 cm/s, 40 ms delay) — Base Law vs 95M vs 105M (R9_final)",
            {
                "traj_type": "rounded_rect", "scale_x": 0.29, "scale_y": 0.29, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4203, 0.0,
        ),
        (
            "04_spiral_unseen_stress_105m_15s.mp4",
            "04. Spiral_Smooth (Unseen + Stress: 2x250 ms Blackout & Slip) — Base Law vs 95M vs 105M (R9_final)",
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

    preview_dir = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\cbcaf606-68df-4326-beca-5e1ae73cb88e\scratch")
    preview_dir.mkdir(parents=True, exist_ok=True)

    for idx_v, (fname, title, sc, sd, spk) in enumerate(specs):
        rb = rollout_15s(sc, None, None, seed=sd, ang_spike_prob=spk)
        r9 = rollout_15s(sc, m95, vn95, seed=sd, ang_spike_prob=spk)
        r10 = rollout_15s(sc, m105, vn105, seed=sd, ang_spike_prob=spk)
        out_p = out_dir / fname
        prev_p = preview_dir / f"preview_105m_{idx_v}.png" if idx_v in (0, 2) else None
        render_light_15s_video(title, rb, r9, r10, out_p, fps=20, width_px=1560, height_px=800, preview_png=prev_p)
        cap = cv2.VideoCapture(str(out_p))
        n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        whl_r = float(np.sqrt(0.5 * np.mean((r10["vl_act"] - r10["vl_ref"]) ** 2 + (r10["vr_act"] - r10["vr_ref"]) ** 2)))
        print(
            f"[Rendered] {fname} ({out_p.stat().st_size:,} bytes, {n_f} frames @ {fps_v:.1f} fps = {n_f/fps_v:.1f}s) | "
            f"Base={np.sqrt(np.mean(rb['cte_cm']**2)):.3f} (oob={int(np.any(rb['oob']))}) | "
            f"95M={np.sqrt(np.mean(r9['cte_cm']**2)):.3f} | "
            f"105M={np.sqrt(np.mean(r10['cte_cm']**2)):.3f} cm (WheelRMSE={whl_r:.2f} cm/s)"
        )

    dv95.close()
    dv105.close()


if __name__ == "__main__":
    main()
