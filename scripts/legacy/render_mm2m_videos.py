"""Render 4 separate 15.0s (300 frames @ 20 FPS, 1560x800) light-theme comparison MP4s.

Compares:
  - Base Law (act = [0, 0])         -- dashed red (#dc2626)
  - 105M (R9_final)                -- solid blue (#2563eb)
  - MM2M (+2M Pointwise Minimax)   -- bold emerald green (#059669)

Outputs to outputs/videos/:
  1. 01_eight_mm2m_15s.mp4
  2. 02_butterfly_mm2m_15s.mp4
  3. 03_rounded_rect_mm2m_15s.mp4
  4. 04_spiral_unseen_stress_mm2m_15s.mp4
"""

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv

_r105 = importlib.import_module("scripts.render_105m_videos")


def main() -> None:
    out_dir = PROJECT_ROOT / "outputs" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    dv105 = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vn105 = VecNormalize.load(str(PROJECT_ROOT / "models" / "checkpoints" / "vec_normalize_105M.pkl"), dv105)
    vn105.training = False
    vn105.norm_reward = False
    m105 = PPO.load(str(PROJECT_ROOT / "models" / "checkpoints" / "best_sub1cm_105M.zip"), device="cpu")

    dvmm = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vnmm = VecNormalize.load(str(PROJECT_ROOT / "models" / "checkpoints" / "vec_normalize_MM2M.pkl"), dvmm)
    vnmm.training = False
    vnmm.norm_reward = False
    mmm = PPO.load(str(PROJECT_ROOT / "models" / "checkpoints" / "best_sub1cm_MM2M.zip"), device="cpu")

    specs = [
        (
            "01_eight_mm2m_15s.mp4",
            "01. Eight (Standard: 32 cm/s, 40 ms delay, R_min = 5.3 cm) — Base Law vs 105M (R9) vs MM2M (+2M Minimax)",
            {
                "traj_type": "eight", "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4202, 0.0,
        ),
        (
            "02_butterfly_mm2m_15s.mp4",
            "02. Butterfly (Standard: 32 cm/s, 40 ms delay) — Base Law vs 105M (R9) vs MM2M (+2M Minimax)",
            {
                "traj_type": "butterfly", "scale_x": 0.27, "scale_y": 0.27, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4200, 0.0,
        ),
        (
            "03_rounded_rect_mm2m_15s.mp4",
            "03. Rounded_Rect (Standard: 32 cm/s, 40 ms delay) — Base Law vs 105M (R9) vs MM2M (+2M Minimax)",
            {
                "traj_type": "rounded_rect", "scale_x": 0.29, "scale_y": 0.29, "center_x": 0.0, "center_y": 0.0,
                "v_nom": 0.32, "reverse": False, "phase_offset": 0.0, "slip_depth": 0.05, "cam_delay_s": 0.04,
                "load_kg": 0.4, "deadzone_pwm": 4.0, "rf_p_drop": 0.02, "cam_p_drop": 0.02,
                "motor_lag_s": 0.05, "lat_slip_coeff": 0.02, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0,
            },
            4203, 0.0,
        ),
        (
            "04_spiral_unseen_stress_mm2m_15s.mp4",
            "04. Spiral_Smooth (Unseen + Stress: 2x250 ms Blackout & Slip) — Base Law vs 105M (R9) vs MM2M (+2M Minimax)",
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
        rb = _r105.rollout_15s(sc, None, None, seed=sd, ang_spike_prob=spk)
        r105 = _r105.rollout_15s(sc, m105, vn105, seed=sd, ang_spike_prob=spk)
        rmm = _r105.rollout_15s(sc, mmm, vnmm, seed=sd, ang_spike_prob=spk)
        out_p = out_dir / fname
        _r105.render_light_15s_video(
            title, rb, r105, rmm, out_p, fps=20, width_px=1560, height_px=800,
            label_a="105M (R9_final)", label_b="MM2M (+2M Minimax)", short_a="105M", short_b="MM2M",
        )
        cap = cv2.VideoCapture(str(out_p))
        n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        whl_r = float(np.sqrt(0.5 * np.mean((rmm["vl_act"] - rmm["vl_ref"]) ** 2 + (rmm["vr_act"] - rmm["vr_ref"]) ** 2)))
        print(
            f"[Rendered] {fname} ({out_p.stat().st_size:,} bytes, {n_f} frames @ {fps_v:.1f} fps = {n_f/fps_v:.1f}s) | "
            f"Base={np.sqrt(np.mean(rb['cte_cm']**2)):.3f} (oob={int(np.any(rb['oob']))}) | "
            f"105M={np.sqrt(np.mean(r105['cte_cm']**2)):.3f} | "
            f"MM2M={np.sqrt(np.mean(rmm['cte_cm']**2)):.3f} cm (P95={np.percentile(rmm['cte_cm'], 95):.2f}, Max={np.max(rmm['cte_cm']):.2f}, WheelRMSE={whl_r:.2f})"
        )

    dv105.close()
    dvmm.close()


if __name__ == "__main__":
    main()
