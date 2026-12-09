"""Render 2x2 15s parallel demo GIF (Circle, Butterfly, Rounded_Rect, Spiral_Smooth) for v3.0 README.

Compares:
  - Base Law (act = [0, 0])         -- dashed red (#dc2626)
  - MM2M (v2.0)                     -- solid blue (#2563eb)
  - v3.0 (MM2M + 4-Layer Enhancer)  -- bold emerald green (#059669)
"""

import importlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.onnx_controller import OnnxTrackingController

_ev = importlib.import_module("scripts.eval_mm2m_parallel_4layers")
_r105 = importlib.import_module("scripts.render_105m_videos")


def _panel_metrics(r: Dict[str, Any]) -> tuple[float, float, float]:
    cte = r["cte_cm"]
    return (
        float(np.sqrt(np.mean(cte ** 2))),
        float(np.percentile(cte, 95)),
        float(np.max(cte)),
    )


def main() -> None:
    onnx_path = PROJECT_ROOT / "models" / "tracking_policy.onnx"
    out_gif = PROJECT_ROOT / "assets" / "tracking_demo_v3.gif"
    out_gif.parent.mkdir(parents=True, exist_ok=True)

    ctrl_v2 = OnnxTrackingController(onnx_path, enhancer_config=None)
    ctrl_v3 = OnnxTrackingController(onnx_path)  # v3.0 default: 4-Layer Enhancer ON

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

    panels = [
        ("Circle (slip=0.04, dz=4.0)", {**base_sc, "traj_type": "circle", "scale_x": 0.27, "scale_y": 0.27}, 4201, 0.0),
        ("Butterfly (slip=0.04, dz=4.0)", {**base_sc, "traj_type": "butterfly", "scale_x": 0.27, "scale_y": 0.27}, 4200, 0.0),
        ("Rounded_Rect (slip=0.04, dz=4.0)", {**base_sc, "traj_type": "rounded_rect", "scale_x": 0.29, "scale_y": 0.29}, 4203, 0.0),
        ("Spiral_Smooth (2x250ms Blackout)", {**base_sc, "traj_type": "Spiral_Smooth", "scale_x": 0.28, "scale_y": 0.28, "forced_blackout_steps": (90, 210), "forced_blackout_dur_s": 0.25}, 5202, 0.015),
    ]

    rollouts: List[Dict[str, Any]] = []
    for title, sc, sd, spk in panels:
        rb = _ev.rollout_onnx(sc, None, steps=300, seed=sd, ang_spike_prob=spk)
        rv2 = _ev.rollout_onnx(sc, ctrl_v2, steps=300, seed=sd, ang_spike_prob=spk)
        rv3 = _ev.rollout_onnx(sc, ctrl_v3, steps=300, seed=sd, ang_spike_prob=spk)
        rollouts.append({"title": title, "rb": rb, "rv2": rv2, "rv3": rv3})
        m_b, m_2, m_3 = _panel_metrics(rb), _panel_metrics(rv2), _panel_metrics(rv3)
        print(
            f"[15s] {title:34s} | Base={m_b[0]:.3f} | MM2M={m_2[0]:.3f} (Max={m_2[2]:.2f}) | "
            f"v3.0={m_3[0]:.3f} (P95={m_3[1]:.2f}, Max={m_3[2]:.2f})",
            flush=True,
        )

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cbd5e1"})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.8), dpi=100, facecolor="#ffffff")
    fig.suptitle(
        "Mobile Robot Tracking RL v3.0 (MM2M + 4-Layer Parallel Enhancer) — 15s Live Comparison",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    artists = []
    for idx, (ax, item) in enumerate(zip(axes.flat, rollouts)):
        rb, rv2, rv3 = item["rb"], item["rv2"], item["rv3"]
        ax.set_facecolor("#f8fafc")
        ax.set_xlim(-51, 51)
        ax.set_ylim(-51, 51)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", color="#cbd5e1", alpha=0.8)
        ax.set_title(item["title"], fontsize=10, fontweight="bold", color="#1e293b", pad=5)
        if idx >= 2:
            ax.set_xlabel("X (cm)", fontsize=8.5, color="#475569")
        if idx % 2 == 0:
            ax.set_ylabel("Y (cm)", fontsize=8.5, color="#475569")

        # Arena OOB box
        ax.add_patch(patches.Rectangle((-49, -49), 98, 98, fill=False, edgecolor="#fca5a5", linestyle=":", linewidth=1.1))
        ax.plot(rb["ref_x"], rb["ref_y"], "--", color="#64748b", linewidth=1.2, alpha=0.8, label="Reference")

        line_b, = ax.plot([], [], "--", color="#dc2626", linewidth=1.2, alpha=0.75, label="Base Law")
        line_2, = ax.plot([], [], "-", color="#2563eb", linewidth=1.5, alpha=0.80, label="MM2M (v2.0)")
        line_3, = ax.plot([], [], "-", color="#059669", linewidth=2.2, alpha=0.95, label="v3.0 (MM2M+4L)")

        body_3 = patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#10b981", edgecolor="#065f46", alpha=0.55, linewidth=1.2, zorder=6)
        wl_3 = patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#064e3b", edgecolor="#022c22", alpha=0.9, zorder=7)
        wr_3 = patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#064e3b", edgecolor="#022c22", alpha=0.9, zorder=7)
        ax.add_patch(body_3)
        ax.add_patch(wl_3)
        ax.add_patch(wr_3)

        txt = ax.text(
            0.03, 0.96, "", transform=ax.transAxes, va="top", ha="left", fontsize=7.8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.9),
        )
        if idx == 0:
            ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92, ncol=2)

        artists.append((rb, rv2, rv3, line_b, line_2, line_3, body_3, wl_3, wr_3, txt))

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])

    frames: List[Image.Image] = []
    # Sample every 2 steps (10 FPS -> 150 frames for 15.0s) for crisp & compact GitHub GIF
    step_indices = list(range(0, 300, 2)) + [299]
    for k in step_indices:
        for rb, rv2, rv3, line_b, line_2, line_3, body_3, wl_3, wr_3, txt in artists:
            s0 = max(0, k - 120)
            line_b.set_data(rb["x"][s0 : k + 1], rb["y"][s0 : k + 1])
            line_2.set_data(rv2["x"][s0 : k + 1], rv2["y"][s0 : k + 1])
            line_3.set_data(rv3["x"][s0 : k + 1], rv3["y"][s0 : k + 1])

            x3, y3, th3 = rv3["x"][k], rv3["y"][k], rv3["theta"][k]
            body_3.set_xy(_r105._robot_polygon(x3, y3, th3, _r105.ROBOT_BODY_LEN_CM, _r105.ROBOT_BODY_WID_CM))
            lp, rp = _r105._wheel_polygons(x3, y3, th3)
            wl_3.set_xy(lp)
            wr_3.set_xy(rp)

            t_s = rv3["t"][k]
            rmse_2 = float(np.sqrt(np.mean(rv2["cte_cm"][: k + 1] ** 2)))
            rmse_3 = float(np.sqrt(np.mean(rv3["cte_cm"][: k + 1] ** 2)))
            blk = " [BLK]" if rv3["blackout"][k] else ""
            txt.set_text(f"t={t_s:4.1f}s{blk}\nMM2M={rmse_2:.2f}cm | v3={rmse_3:.2f}cm")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(Image.fromarray(buf).quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    plt.close(fig)
    frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=True,
    )
    print(f"[Saved GIF] {out_gif} ({out_gif.stat().st_size / (1024*1024):.2f} MB, {len(frames)} frames)", flush=True)


if __name__ == "__main__":
    main()
