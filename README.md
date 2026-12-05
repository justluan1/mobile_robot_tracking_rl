[English](README.md) | [Tiếng Việt](README_VI.md)

# Mobile Robot Visual Servoing Tracking RL

Differential-drive trajectory tracking combining a nonlinear physics controller (Midpoint Backstepping, $d\kappa/ds$ feedforward, Disturbance Observer, and Predictive Cone CBF) with a `32D` ONNX residual PPO policy (`46D` asymmetric critic during training).

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-25_passed-059669)](tests/test_tracking_env.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

![Tracking Demo](assets/tracking_demo_74M.gif)

*15 s rollout in a `100 × 100 cm` arena (`v_nom = 32 cm/s`, `CAM_DELAY = 40 ms`).*

---

## 1. Overview & Architecture

### Problem Setup
The target platform is a two-wheel differential-drive robot ($R = 0.034\text{ m}$, axle track $L = 0.171\text{ m}$) operating in a `1.0 × 1.0 m` (`[-0.50, +0.50] m`) arena. An overhead camera (`30 Hz`) drives a `20 Hz` outer control loop ($\Delta t = 0.05\text{ s}$) that sends `(v_cmd, ω_cmd)` setpoints to a `50 Hz` ESP32 wheel-velocity PID. The controller is designed to handle:
- `25–65 ms` transport & camera latency (`40 ms` nominal).
- Frame drops and burst camera blackouts up to `250 ms` (`5` consecutive ticks), along with transient `10°–35°` marker heading spikes.
- Left/right motor gain asymmetry (`±8%`), PWM deadzones, battery sag (`0.85–1.00`), motor lag (`40–100 ms`), and lateral sideslip on `32–36 cm/s` turns.

### Signal Flow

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

### Control Design
- **Residual RL (`32D` Actor / `46D` Critic):** Delay-compensated Midpoint Backstepping + spatial $d\kappa/ds$ feedforward + Disturbance Observer (`DOB`) provides the nominal command, while a `32D` gSDE PPO actor adds bounded corrections (`Δv ∈ [-0.25, +0.25] m/s`, `Δω ∈ [-1.80, +1.80] rad/s`).
- **Time-Warped Reference Clock (`t_ref`) & Speed Governor:** When the Curvature Speed Governor ($a_{\text{lat,max}} = 0.28\text{ m/s}^2$) slows the robot before tight corners, `t_ref` scales proportionally via $\Delta t_{\text{ref}} = \Delta t \cdot \text{clip}(v_{\text{gov}} / (v_{\text{nom}} + 10^{-6}), 0.25, 1.0)$, preventing phase lag accumulation and corner-cutting across multiple laps.
- **Anti-Phase-Jump & Blackout Handling:** During camera blackouts (`cam_stale=True`), global projection fallback is disabled and $s_{\text{pred}} = s_{\text{prev}} + \max(0, v_{\text{est}})\Delta t$ is searched locally. On camera recovery, `>18°` heading spikes are clamped to `±6°/tick`, keeping blackout CTE (`0.828 cm`) close to normal vision (`0.824 cm`).
- **Reward & Smoothness Shaping:** Bounded step reward in `[-1.5, +1.0]` (`-50.0` on OOB) using `6 mm` cross-track sensitivity, an `8 mm` peak-CTE hinge, and curvature-gated steering smoothness $g_\kappa = 1 / (1 + 18|\kappa|)$.
- **Predictive Cone CBF & Procedural Training:** Vectorized `< 0.02 ms/step` cone barrier prevents boundary violations, trained across both closed periodic curves and open point-to-point paths (`closed=False`, linear braking to `0.02 m/s` over the final `18 cm`).

---

## 2. Specifications

### Robot & Controller Parameters (`models/physics_residual_core.py`)
| Parameter | Symbol | Value | Notes |
| :--- | :---: | :---: | :--- |
| Wheel radius / Axle track | $R$ / $L$ | `0.034 m` / `0.171 m` | `HALF_AXLE_M = 0.0855 m` |
| Arena bounds | `ARENA_HALF_M` | `0.50 m` (`1.0 × 1.0 m`) | CBF safety margin `0.075 m` |
| Outer RL / Inner PID rate | $\Delta t_{\text{outer}}$ / $\Delta t_{\text{inner}}$ | `20 Hz` (`0.05 s`) / `50 Hz` (`0.02 s`) | Sim physics substep `100 Hz` (`0.01 s`) |
| Linear velocity limits | `[V_CMD_MIN, V_CMD_MAX]` | `[-0.10, +0.50] m/s` | Residual `±0.25 m/s` |
| Dynamic angular envelope | `dynamic_w_max(v)` | `[2.15, 3.05] rad/s` | `clip(3.15 - 2.6*|v|, 2.15, 3.05)` |
| Speed Governor / Centripetal | `A_LAT_GOV` / `A_LAT_MAX` | `0.28 m/s²` / `0.36 m/s²` | Spatial lookahead `[0.06, 0.14, 0.24] m` |
| Delay-Matched DOB | `DOB_GAIN` / `DOB_TAU_S` | `0.70` / `0.35 s` | Freezes on `|Δω| > 1.20 rad/s` |
| Predictive Cone CBF | `CBF_PRED_HORIZON_S` / `CBF_A_BRAKE_MS2` | `0.22 s` / `0.78 m/s²` | Cushion `0.145 m`, `dv_max = 0.095`, `dw_max = 0.70` |

<details>
<summary>Observation &amp; Action Spaces (32D Actor / 46D Critic) and Training Schedule</summary>

### Observation & Action Spaces (`32D` Actor / `46D` Critic)
| Slice | Dim | Content |
| :--- | :---: | :--- |
| `obs[0..17]` | `18` | Body-frame tracking errors `(ex, ey)`, `sin/cos(eψ)`, `(vx, vy, ω)`, previous `(v_cmd, ω_cmd)`, 3 time-domain lookahead errors, boundary margin |
| `obs[18..23]` | `6` | Differential preview: `cos/sin(Δθ)` at `+0.10s, +0.20s, +0.35s`, reference curvature $\kappa_{\text{ref}} / 25$, $\dot{\omega}_{\text{ref}} / 10$ |
| `obs[24]` | `1` | Conditional anti-windup integral CTE (`I_ey * 25.0 ∈ [-1, 1]`, active `< 2 cm`, reset `> 4 cm`) |
| `obs[25..30]` | `6` | Body-frame 3-point spatial lookahead `(dx, dy) / 0.25` at `s* + [0.06, 0.14, 0.24] m` |
| `obs[31]` | `1` | Multi-horizon max curvature `κ_max / 25.0` |
| `obs[32..45]` | `14` | Critic-only ground truth: true `(ec, el)`, `sin/cos(eθ)`, `(v_true, ω_true)`, sideslip, load slip, wheel gain asymmetry, battery sag, motor lag, blackout state |
| `action` | `2` | Normalized residual `a ∈ [-1, 1]²` → `Δv = 0.25·a[0]`, `Δω = 1.80·a[1]` |

### Training Schedule (`configs/train_tracking.yaml`) & ONNX Runtime
| Stage | Steps | Focus | Learning Rate |
| :--- | :---: | :--- | :--- |
| `40M -> 46M` | `6M` | `32D/46D` Asymmetric Actor-Critic + gSDE + Arc-Length KF | `1.5e-5 -> 2.5e-6` |
| `46M -> 50M` | `4M` | Windowed `project_spatial` + Curvature Speed Governor + `[-1.5, +1.0]` reward | `1.5e-5 -> 2.0e-6` (cosine) |
| `50M -> 54M` | `4M` | Time-Warped Reference Clock (`t_ref`) | `1.0e-5 -> 1.5e-6` (cosine) |
| `54M -> 60M` | `6M` | Fine-scale tracking reward (`ec/0.006`, `eψ/0.12`, `0.008 m` hinge) | `6.0e-6 -> 1.0e-6`, `log_std = -5.6` |
| `60M -> 70M` | `10M` | Procedural 6-family curriculum (`30%` standard + `70%` procedural) | `8.0e-6 -> 2.0e-6`, `log_std = -5.4` |
| `70M -> 74M` | `4M` | Anti-Phase-Jump + Spike Rejector + $d\kappa/ds$ FF + `d2u` polish | `3.0e-6 -> 8.0e-7`, `log_std = -5.8` |
| ONNX Export | `32D` | `models/tracking_policy.onnx` (`301,017 bytes`), parity `4.77e-07` | `0.0264 ms/step` (`37,883 Hz` CPU) |

</details>

---

## 3. Benchmark Results

![5-Tier Benchmark Report](assets/benchmark_sub1cm_74M_report.png)

### High-Speed `32 cm/s` Rollout (`CAM_DELAY = 40 ms`, `15 s`)
| Trajectory | RL Policy (74M) RMSE / Max (cm) | RL Policy (70M) RMSE / Max (cm) | Kanayama RMSE / Max (cm) |
| :--- | :---: | :---: | :---: |
| `Butterfly` | **0.665** / **1.56** | 0.723 / 1.60 | 4.372 / 15.42 |
| `Circle` | **0.292** / **0.57** | 0.324 / 0.66 | 7.384 / 16.32 |
| `Eight` | **1.366** / **3.50** | 1.378 / 3.53 | 5.471 / 12.75 |
| `Rounded_Rect` | **0.512** / **1.10** | 0.569 / 1.22 | 7.872 / 24.63 |

### 5-Tier Stress Benchmark (`120 Episodes`)
| Benchmark Tier | RL Policy (74M) | NMPC | Backstepping | Adaptive SMC | Kanayama | Adaptive PID |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Standard Arena (`40 eps`) | **0.854 cm** (`0.0%` OOB) | 6.876 cm (`0.0%`) | 3.392 cm (`0.0%`) | 9.137 cm (`10.0%`) | 3.925 cm (`0.0%`) | 3.988 cm (`0.0%`) |
| 2. Hardware Stress (`20 eps`) | **1.138 cm** (`0.0%` OOB) | 10.307 cm (`25.0%`) | 7.122 cm (`10.0%`) | 12.164 cm (`40.0%`) | 7.019 cm (`0.0%`) | 7.869 cm (`0.0%`) |
| 3. Zero-Shot Unseen (`20 eps`) | **0.925 cm** (`0.0%` OOB) | 7.033 cm (`10.0%`) | 4.629 cm (`10.0%`) | 10.478 cm (`30.0%`) | 4.943 cm (`0.0%`) | 5.418 cm (`0.0%`) |
| 4. Recovery Stress (`20 eps`) | **1.855 cm** (`0.514` final, `0.0%`) | 6.944 cm (`0.0%`) | 3.656 cm (`0.0%`) | 9.431 cm (`10.0%`) | 3.622 cm (`0.0%`) | 3.791 cm (`0.0%`) |
| 5. 250ms Blackout + Slip (`20 eps`) | **1.090 cm** (`5.0%` OOB) | 9.778 cm (`40.0%`) | 7.053 cm (`25.0%`) | 11.099 cm (`40.0%`) | 7.880 cm (`10.0%`) | 7.159 cm (`10.0%`) |

### 12-Family Generalization Diagnostic (`240 Episodes`, `v_nom ∈ [0.28, 0.36] m/s`, `OOB = 0.0%`)
| Family | Group | `rmse_p` (cm) | `max_cte` Mean / Worst (cm) | `mean_du` | Final Err (cm) | OOB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `butterfly` | Standard | 0.791 | 1.862 / 2.63 | 0.0991 | 0.78 | 0.0% |
| `rose3` | Standard | 0.832 | 1.885 / 2.69 | 0.0786 | 0.66 | 0.0% |
| `open_point_to_point` | Procedural | 0.905 | 1.759 / 4.00 | 0.0638 | 1.93 | 0.0% |
| `random_polygon` | Procedural | 0.968 | 2.210 / 4.75 | 0.0831 | 0.90 | 0.0% |
| `rounded_rect` | Unseen | 0.994 | 2.452 / 5.03 | 0.0885 | 0.93 | 0.0% |
| `star_petal` | Procedural | 1.001 | 2.124 / 3.06 | 0.0640 | 1.00 | 0.0% |
| `eight` | Standard | 1.020 | 2.706 / 4.81 | 0.0935 | 0.54 | 0.0% |
| `fourier_blob` | Procedural | 1.021 | 2.568 / 4.12 | 0.0903 | 0.87 | 0.0% |
| `clothoid_spiral` | Procedural | 1.024 | 2.701 / 4.61 | 0.1165 | 0.80 | 0.0% |
| `circle` | Standard | 1.216 | 3.930 / 15.99 | 0.0605 | 0.67 | 0.0% |
| `lissajous_2_3` | Unseen | 1.249 | 3.334 / 7.51 | 0.0673 | 0.94 | 0.0% |
| `chicane_slalom` | Procedural | 1.496 | 3.790 / 5.43 | 0.0645 | 1.23 | 0.0% |

---

## 4. Usage

### 1. Installation
```bash
git clone https://github.com/justluan1/mobile_robot_tracking_rl.git
cd mobile_robot_tracking_rl
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt
```

### 2. Run Tests
```bash
pytest tests/test_tracking_env.py -v
```

### 3. Benchmark, Diagnostic & Demo Render
```bash
# 5-tier benchmark against classical baselines
python scripts/02_benchmark_vs_baseline.py

# 240-episode generalization diagnostic across 12 trajectory families
python scripts/05_weakness_diagnostic.py --tag 74M

# Render 15 s 2x2 comparison video (32 cm/s)
python scripts/04_render_tracking_video.py
```

### 4. Robot Deployment (`20 Hz` ONNX Controller)
```python
from envs.trajectories import ReferenceTrajectory, TrajectorySpec
from models.onnx_controller import OnnxTrackingController

ctrl = OnnxTrackingController("models/tracking_policy.onnx")
ctrl.reset()

# Closed periodic path (use closed=False + traj_type="open_point_to_point" for A -> B paths)
traj = ReferenceTrajectory(
    TrajectorySpec(traj_type="rounded_rect", scale_x=0.29, scale_y=0.29, v_nom=0.32, closed=True)
)

for step_idx in range(300):
    t_sec = step_idx * 0.05
    # Feed live AKF telemetry (cm, deg, cm/s, rad/s)
    x_cm, y_cm, phi_deg = 0.0, 0.0, 0.0
    vx_cms, vy_cms, w_rads = 0.0, 0.0, 0.0
    cam_stale = False  # True if camera frame was dropped

    v_cmd_cms, w_cmd_rads = ctrl.step_from_akf_telemetry(
        x_cm=x_cm,
        y_cm=y_cm,
        phi_deg=phi_deg,
        vx_cms=vx_cms,
        vy_cms=vy_cms,
        w_rads=w_rads,
        traj=traj,
        t_sec=t_sec,
        cam_stale=cam_stale,
    )
    # Send (v_cmd_cms, w_cmd_rads) to ESP32 50 Hz PID
```

### 5. Training & ONNX Export
```bash
# Fine-tune using configs/train_tracking.yaml
python scripts/01_train_tracking_ppo.py --stages stage_polish_74m --best-tag 74M --no-resume

# Export 32D ONNX policy and verify SB3 vs ORT parity
python scripts/03_export_onnx.py --tag 74M
```

---

## 5. Repository Structure

```text
mobile_robot_tracking_rl/
├── assets/                 # Demo GIF/MP4 and benchmark plots
├── configs/                # Training curriculum config (train_tracking.yaml)
├── controllers/            # Classical baselines (NMPC, Backstepping, SMC)
├── envs/                   # Gym environment, 6-family procedural trajectories, AKF
├── firmware_patch/         # ESP32 50 Hz PID interface notes/patches
├── models/                 # ONNX policy, shared physics core, checkpoints/
├── scripts/                # Train, benchmark, ONNX export, video render, diagnostic
└── tests/                  # Unit and parity tests (pytest)
```

---

## 6. Limitations

- **High-speed blackout + sideslip corner cases:** Tier 5 (`250 ms` blackout + sideslip) still exhibits `5.0%` OOB (`1/20` episodes) under simultaneous extreme slip and delayed frames, while the 240-episode diagnostic achieved `0.0%` OOB (`240/240`).
- **Rapid S-bend reversals & curvature transitions:** `chicane_slalom` (`1.496 cm` RMSE) and `clothoid_spiral` (`mean_du = 0.1165`) remain the hardest procedural families due to `40 ms` camera latency and `40–100 ms` motor lag.

---

## 7. Citation & License

If you use this codebase in your research, please cite:

```bibtex
@misc{mobile_robot_tracking_rl_2026,
  title  = {Mobile Robot Visual Servoing Tracking RL: Time-Warped MPCC Backstepping with Residual PPO and Predictive Cone CBF},
  author = {Mobile Robot Tracking RL Contributors},
  year   = {2026},
  url    = {https://github.com/<your-org>/mobile_robot_tracking_rl}
}
```

Released under the [MIT License](LICENSE).
