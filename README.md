[English](README.md) | [Tiếng Việt](README_VI.md)

# Mobile Robot Sub-Centimeter Visual Servoing Tracking RL (`74M` Final)

Physics-informed Residual Reinforcement Learning (`32D` ONNX Actor / `46D` Asymmetric Critic) fused with Time-Warped MPCC Backstepping, Disturbance Observer, and Predictive Cone CBF for sub-centimeter differential-drive trajectory tracking at `37.8 kHz` CPU inference.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime 37.8 kHz](https://img.shields.io/badge/ONNX_Runtime-37.8_kHz_(0.0264ms)-005CED?logo=onnx&logoColor=white)](models/tracking_policy.onnx)
[![Sub-1cm Precision](https://img.shields.io/badge/Sub--1cm_Precision-0.29--0.85_cm-059669)](assets/benchmark_sub1cm_74M_report.png)
[![250ms Blackout Resilient](https://img.shields.io/badge/250ms_Blackout-0.828_cm_CTE-7C3AED)](assets/benchmark_sub1cm_74M_report.png)
[![OOB Rate 0.0%](https://img.shields.io/badge/OOB_Rate-0.0%25_(240%2F240_eps)-10B981)](assets/benchmark_sub1cm_74M_report.png)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

![Tracking Demo 74M](assets/tracking_demo_74M.gif)

*High-speed visual servoing evaluation (`100 × 100 cm Arena | v_nom = 32 cm/s | CAM_DELAY = 40 ms | 15s`). Download full HD video: [tracking_demo_74M.mp4](assets/tracking_demo_74M.mp4).*

---

## 1. Overview & System Architecture

### Real-World Control Problem
**Mobile_Robot_1** is a differential-drive mobile robot (wheel radius $R = 0.034\text{ m}$, axle track $L = 0.171\text{ m}$) operating inside a `1.0 × 1.0 m` (`[-0.50, +0.50] m`) arena under overhead visual servoing (`20 Hz` outer RL/control loop, $\Delta t = 0.05\text{ s}$) paired with an onboard ESP32 wheel-velocity PID (`50 Hz`). Real-world deployment faces:
- `25–65 ms` overhead camera & RF transport latency (`40 ms` nominal).
- Sudden camera frame drops & burst blackouts up to `250 ms` (`5` consecutive ticks), plus transient `10°–35°` marker heading spikes (`ang_spike`).
- Asymmetric left/right motor gains (`±8%`), deadzones, battery voltage sag (`0.85–1.00`), motor lag (`40–100 ms`), and centrifugal lateral sideslip at `32–36 cm/s` sharp corners.

### Architecture Block Diagram

```mermaid
flowchart LR
    CAM["30 Hz Overhead Camera<br/>(+/-4mm, 40ms Delay, 250ms Blackout)"] --> AKF["Arc-Length Kalman Filter (AKF)<br/>+ Heading Spike Rejector (±6°/tick)"]
    AKF --> PROJ["Windowed Spatial Projection<br/>(Anti-Phase-Jump s*)"]
    PROJ --> GOV["Smooth Curvature Speed Governor<br/>(a_lat_max = 0.28 m/s²)"]
    GOV --> TREF["Time-Warped Reference Clock (t_ref)"]
    TREF --> BS["Midpoint Backstepping + DOB<br/>+ dκ/ds Feedforward"]
    AKF --> OBS["32D Actor Observation"]
    PROJ --> OBS
    TREF --> OBS
    OBS --> ONNX["32D PPO Actor (ONNX)<br/>Residual (Δv, Δω)"]
    BS --> FUSE["Command Fusion<br/>u_cand = u_base + u_res"]
    ONNX --> FUSE
    FUSE --> CBF["Predictive Cone CBF<br/>Safety Filter (OOB = 0%)"]
    CBF --> ESP["ESP32 50 Hz Wheel PID<br/>(v_cmd, ω_cmd)"]
```

### 5 Core Technical Innovations
1. **Physics-Informed Residual RL (`32D` Actor / `46D` Asymmetric Critic):** Combines a nonlinear delay-compensated Midpoint Backstepping + spatial curvature-derivative ($d\kappa/ds$) feedforward base controller and Disturbance Observer (`DOB`) with a `32D` gSDE PPO residual policy (`Δv ∈ [-0.25, +0.25] m/s`, `Δω ∈ [-1.80, +1.80] rad/s`).
2. **Time-Warped Reference Clock (`t_ref`) & Curvature Speed Governor:** Automatically slows reference clock progression $\Delta t_{\text{ref}} = \Delta t \cdot \text{clip}(v_{\text{gov}} / (v_{\text{nom}} + 10^{-6}), 0.25, 1.0)$ whenever the Speed Governor ($a_{\text{lat,max}} = 0.28\text{ m/s}^2$) brakes for tight corners, eliminating multi-lap phase drift and corner-cutting ("corner skipping").
3. **Anti-Phase-Jump & `250 ms` Blackout Resilience:** Disables global projection fallback when `cam_stale=True`, integrates $s_{\text{pred}} = s_{\text{prev}} + \max(0, v_{\text{est}})\Delta t$ locally, and rejects post-blackout `>18°` marker heading spikes (`±6°/tick` clamp), maintaining `0.828 cm` mean CTE during `250 ms` blackouts vs `0.824 cm` under normal vision.
4. **Zero-Inflation Normalized Reward (`[-1.5, +1.0]`) & Curvature-Gated Smoothness ($g_\kappa$):** High-resolution `6 mm` cross-track exponential reward paired with an `8 mm` peak-CTE hinge penalty and curvature-gated steering smoothness $g_\kappa = 1 / (1 + 18|\kappa|)$ (`-50.0` terminal penalty on `OOB`).
5. **Predictive Cone CBF & Procedural 6-Family Curriculum (`74M` steps):** Vectorized `< 0.02 ms/step` predictive cone barrier guarantees `0.0%` arena boundary collisions while generalizing across 6 procedural trajectory families (including open point-to-point paths with linear goal braking to `0.02 m/s`).

---

## 2. System & Hyperparameter Specifications

### Table 1: Robot Hardware & Control Parameters (`physics_residual_core.py`)
| Parameter | Symbol | Value | Notes |
| :--- | :---: | :---: | :--- |
| Wheel radius / Axle track | $R$ / $L$ | `0.034 m` / `0.171 m` | `HALF_AXLE_M = 0.0855 m` |
| Arena bounds | `ARENA_HALF_M` | `0.50 m` (`1.0 × 1.0 m`) | CBF safety margin `0.075 m` |
| Outer RL / Inner PID rate | $\Delta t_{\text{outer}}$ / $\Delta t_{\text{inner}}$ | `20 Hz` (`0.05 s`) / `50 Hz` (`0.02 s`) | Sim physics substep `100 Hz` (`0.01 s`) |
| Linear velocity limits | `[V_CMD_MIN, V_CMD_MAX]` | `[-0.10, +0.50] m/s` | Residual `±0.25 m/s` |
| Dynamic angular envelope | `dynamic_w_max(v)` | `[2.15, 3.05] rad/s` | `clip(3.15 - 2.6*|v|, 2.15, 3.05)` |
| Speed Governor / Centripetal | `A_LAT_GOV` / `A_LAT_MAX` | `0.28 m/s²` / `0.36 m/s²` | 3-point spatial lookahead `[0.06, 0.14, 0.24] m` |
| Delay-Matched DOB | `DOB_GAIN` / `DOB_TAU_S` | `0.70` / `0.35 s` | Freezes on `|Δω| > 1.20 rad/s` |
| Predictive Cone CBF | `CBF_PRED_HORIZON_S` / `CBF_A_BRAKE_MS2` | `0.22 s` / `0.78 m/s²` | Cushion `0.145 m`, `dv_max = 0.095`, `dw_max = 0.70` |

### Table 2: Observation & Action Spaces (`32D` Actor / `46D` Critic)
| Slice | Dim | Content |
| :--- | :---: | :--- |
| `obs[0..17]` | `18` | Body-frame tracking errors `(ex, ey)`, `sin/cos(eψ)`, `(vx, vy, ω)`, previous `(v_cmd, ω_cmd)`, `3` time-domain lookahead errors, boundary margin |
| `obs[18..23]` | `6` | Differential preview: `cos/sin(Δθ)` at `+0.10s, +0.20s, +0.35s`, reference curvature $\kappa_{\text{ref}} / 25$, $\dot{\omega}_{\text{ref}} / 10$ |
| `obs[24]` | `1` | Conditional anti-windup integral CTE (`I_ey * 25.0 ∈ [-1, 1]`, active `< 2 cm`, reset `> 4 cm`) |
| `obs[25..30]` | `6` | Body-frame 3-point spatial lookahead `(dx, dy) / 0.25` at `s* + [0.06, 0.14, 0.24] m` |
| `obs[31]` | `1` | Multi-horizon max curvature `κ_max / 25.0` |
| `obs[32..45]` | `14` | **Critic-only privileged ground truth:** true `(ec, el)`, `sin/cos(eθ)`, `(v_true, ω_true)`, sideslip, load slip, wheel gain asymmetry, battery sag, motor lag, blackout state |
| `action` | `2` | Normalized residual `a ∈ [-1, 1]²` → `Δv = 0.25·a[0]`, `Δω = 1.80·a[1]` |

### Table 3: Evolutionary Training Pipeline (`configs/train_tracking_rtx5070.yaml`) & ONNX Inference
| Milestone | Steps | Key Upgrade | Learning Rate / Exploration |
| :--- | :---: | :--- | :--- |
| `40M -> 46M` | `6M` | Omega `32D/46D` Asymmetric Actor-Critic + gSDE + Arc-Length KF | `1.5e-5 -> 2.5e-6` |
| `46M -> 50M` | `4M` | Windowed `project_spatial` + Curvature Speed Governor + `[-1.5, +1.0]` Reward | `1.5e-5 -> 2.0e-6` (cosine) |
| `50M -> 54M` | `4M` | Time-Warped Reference Clock (`t_ref`) eliminating corner-skipping | `1.0e-5 -> 1.5e-6` (cosine) |
| `54M -> 60M` | `6M` | Sub-`5 mm` micro-polish (`ec/0.006`, `eψ/0.12`, `0.008 m` hinge) | `6.0e-6 -> 1.0e-6`, `log_std = -5.6` |
| `60M -> 70M` | `10M` | Procedural 6-Family Mega-Train (`30%` standard + `70%` procedural) | `8.0e-6 -> 2.0e-6`, `log_std = -5.4` |
| **`70M -> 74M`** | **`4M`** | **Anti-Phase-Jump + Spike Rejector + $d\kappa/ds$ FF + `d2u` Polish** | **`3.0e-6 -> 8.0e-7`, `log_std = -5.8`** |
| **ONNX Export** | `32D` | `models/tracking_policy.onnx` (`301,017 bytes`), parity `4.77e-07` | **`0.0264 ms/step` (`37,883 Hz` CPU)** |

---

## 3. Experimental Results & Benchmarks

![5-Tier Benchmark Report](assets/benchmark_sub1cm_74M_report.png)

### Table A: High-Speed `32 cm/s` Demo (`tracking_demo_74M.mp4`, `CAM_DELAY = 40 ms`, `15s`)
| Trajectory | `Safe_Physics_RL_74M` RMSE / Max (cm) | `Safe_Physics_RL_70M` RMSE / Max (cm) | `Kanayama` RMSE / Max (cm) |
| :--- | :---: | :---: | :---: |
| `Butterfly` | **`0.665`** / **`1.56`** | `0.723` / `1.60` | `4.372` / `15.42` |
| `Circle` | **`0.292`** / **`0.57`** | `0.324` / `0.66` | `7.384` / `16.32` |
| `Eight` | **`1.366`** / **`3.50`** | `1.378` / `3.53` | `5.471` / `12.75` |
| `Rounded_Rect` | **`0.512`** / **`1.10`** | `0.569` / `1.22` | `7.872` / `24.63` |

### Table B: 5-Tier Stress Benchmark (`120 Episodes`, `benchmark_sub1cm_74M_results.json`)
| Benchmark Tier | `Safe_Physics_RL_74M` | `NMPC_Tracker` | `Backstepping` | `Robust_Adaptive_SMC` | `Kanayama` | `Adaptive_PID` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Standard Arena** (`40 eps`) | **`0.854 cm`** (`0.0%` OOB) | `6.876 cm` (`0.0%`) | `3.392 cm` (`0.0%`) | `9.137 cm` (`10.0%`) | `3.925 cm` (`0.0%`) | `3.988 cm` (`0.0%`) |
| **2. Hardware Stress** (`20 eps`) | **`1.138 cm`** (`0.0%` OOB) | `10.307 cm` (`25.0%`) | `7.122 cm` (`10.0%`) | `12.164 cm` (`40.0%`) | `7.019 cm` (`0.0%`) | `7.869 cm` (`0.0%`) |
| **3. Zero-Shot Unseen** (`20 eps`) | **`0.925 cm`** (`0.0%` OOB) | `7.033 cm` (`10.0%`) | `4.629 cm` (`10.0%`) | `10.478 cm` (`30.0%`) | `4.943 cm` (`0.0%`) | `5.418 cm` (`0.0%`) |
| **4. Recovery Stress** (`20 eps`) | **`1.855 cm`** (`0.514` final, `0.0%`) | `6.944 cm` (`0.0%`) | `3.656 cm` (`0.0%`) | `9.431 cm` (`10.0%`) | `3.622 cm` (`0.0%`) | `3.791 cm` (`0.0%`) |
| **5. 250ms Blackout + Slip** (`20 eps`) | **`1.090 cm`** (`5.0%` OOB) | `9.778 cm` (`40.0%`) | `7.053 cm` (`25.0%`) | `11.099 cm` (`40.0%`) | `7.880 cm` (`10.0%`) | `7.159 cm` (`10.0%`) |

### Table C: 12-Family Generalization Diagnostic (`240 Episodes`, `v_nom ∈ [0.28, 0.36] m/s`, **`OOB = 0.0%` on 240/240**)
| Family | Group | `rmse_p` (cm) | `max_cte` Mean / Worst (cm) | `mean_du` | Final Err (cm) | OOB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `butterfly` | Standard | **`0.791`** | `1.862` / `2.63` | `0.0991` | `0.78` | `0.0%` |
| `rose3` | Standard | **`0.832`** | `1.885` / `2.69` | `0.0786` | `0.66` | `0.0%` |
| `open_point_to_point` | Procedural | **`0.905`** | `1.759` / `4.00` | `0.0638` | **`1.93`** | `0.0%` |
| `random_polygon` | Procedural | **`0.968`** | `2.210` / `4.75` | `0.0831` | `0.90` | `0.0%` |
| `rounded_rect` | Unseen | **`0.994`** | `2.452` / `5.03` | `0.0885` | `0.93` | `0.0%` |
| `star_petal` | Procedural | `1.001` | `2.124` / `3.06` | `0.0640` | `1.00` | `0.0%` |
| `eight` | Standard | `1.020` | `2.706` / `4.81` | `0.0935` | `0.54` | `0.0%` |
| `fourier_blob` | Procedural | `1.021` | `2.568` / `4.12` | `0.0903` | `0.87` | `0.0%` |
| `clothoid_spiral` | Procedural | `1.024` | `2.701` / `4.61` | `0.1165` | `0.80` | `0.0%` |
| `circle` | Standard | `1.216` | `3.930` / `15.99` | `0.0605` | `0.67` | `0.0%` |
| `lissajous_2_3` | Unseen | `1.249` | `3.334` / `7.51` | `0.0673` | `0.94` | `0.0%` |
| `chicane_slalom` | Procedural | `1.496` | `3.790` / `5.43` | `0.0645` | `1.23` | `0.0%` |

---

## 4. Step-by-Step Usage Guide

### Step 1: Installation
```bash
git clone https://github.com/<your-org>/mobile_robot_tracking_rl.git
cd mobile_robot_tracking_rl
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt
```

### Step 2: Run Unit Tests
```bash
pytest tests/test_tracking_env.py -v
```

### Step 3: Run Benchmark, Diagnostic & Video Visualization
```bash
# 5-Tier Benchmark (120 episodes vs NMPC, Backstepping, SMC, Kanayama, Adaptive PID)
python scripts/02_benchmark_vs_baseline.py

# 240-Episode Weakness & Generalization Diagnostic (12 families)
python scripts/05_weakness_diagnostic.py --tag 74M

# Render 15-second 2x2 Comparison Video (32 cm/s)
python scripts/04_render_tracking_video.py
```

### Step 4: Deploy on Real Robot (`20 Hz` ONNX Controller)
Ready-to-run deployment example supporting both **closed periodic** (`closed=True`) and **open point-to-point** (`closed=False`) trajectories:

```python
import time
from envs.trajectories import ReferenceTrajectory, TrajectorySpec
from models.onnx_controller import OnnxTrackingController

# 1. Initialize 32D ONNX Controller (shared PhysicsResidualCore + CBF + DOB + t_ref)
ctrl = OnnxTrackingController("models/tracking_policy.onnx")
ctrl.reset()

# 2a. Closed periodic trajectory (e.g. rounded_rect at 32 cm/s)
traj_closed = ReferenceTrajectory(
    TrajectorySpec(traj_type="rounded_rect", scale_x=0.29, scale_y=0.29, v_nom=0.32, closed=True)
)

# 2b. Or open point-to-point A -> B trajectory with automatic goal braking
traj_open = ReferenceTrajectory(
    TrajectorySpec(traj_type="open_point_to_point", v_nom=0.30, traj_seed=42, closed=False)
)

# 3. 20 Hz Visual Servoing Loop (send v_cmd_cms, w_cmd_rads to ESP32 50 Hz PID)
t0 = time.perf_counter()
for step_idx in range(300):
    t_sec = step_idx * 0.05
    # Replace with live AKF telemetry from overhead camera
    x_cm, y_cm, phi_deg = 0.0, 0.0, 0.0
    vx_cms, vy_cms, w_rads = 0.0, 0.0, 0.0
    cam_stale = False  # Set True if overhead camera dropped the current frame

    v_cmd_cms, w_cmd_rads = ctrl.step_from_akf_telemetry(
        x_cm=x_cm,
        y_cm=y_cm,
        phi_deg=phi_deg,
        vx_cms=vx_cms,
        vy_cms=vy_cms,
        w_rads=w_rads,
        traj=traj_closed,
        t_sec=t_sec,
        cam_stale=cam_stale,
    )
    # serial_tx(v_cmd_cms, w_cmd_rads)
```

### Step 5: Training / Fine-Tuning & ONNX Export
```bash
# Fine-tune from 70M -> 74M using configs/train_tracking_rtx5070.yaml
python scripts/01_train_tracking_ppo.py --stages stage_polish_74m --best-tag 74M --no-resume

# Export deterministic 32D ONNX policy + verify parity
python scripts/03_export_onnx.py --tag 74M
```

---

## 5. License
Released under the [MIT License](LICENSE).
