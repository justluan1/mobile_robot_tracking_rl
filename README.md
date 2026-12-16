# Mobile Robot Visual Servoing Tracking RL (`v3.0`)

[![CI](https://github.com/justluan1/mobile_robot_tracking_rl/actions/workflows/ci.yml/badge.svg)](https://github.com/justluan1/mobile_robot_tracking_rl/actions/workflows/ci.yml)

> Language: **English** | [Tiếng Việt](README_VI.md)

Trajectory tracking controller for a two-wheel differential-drive mini-robot (`R = 0.034 m`, `L = 0.171 m`) operating in a `1.0 × 1.0 m` arena under `20 Hz` outer-loop visual servoing. **`v3.0`** pairs the `38D` `MM2M` residual PPO policy (`52D` asymmetric critic during training) and nonlinear physics baseline (Midpoint Backstepping, $d\kappa/ds$ feedforward, Delay-Matched DOB, Predictive Cone CBF) with a **zero-training 4-Layer Parallel Control Enhancer** designed for real-world Sim-to-Real deployment without modifying robot hardware or retraining RL weights.

![Tracking Demo v3.0](assets/tracking_demo_v3.gif)

## What Is New in `v3.0` (`MM2M` + 4-Layer Parallel Enhancer)

Building directly on the `v2.0` (`MM2M` — `38D` wheel-velocity feedforward + Pointwise Minimax) policy, `v3.0` adds a modular `20 Hz` post-fusion wrapper ([parallel_enhancer.py](models/parallel_enhancer.py)) placed **upstream of the Predictive Cone CBF safety shield**:

1. **Spatial ILC (`s`-indexed Iterative Learning Control):** Records repetitive cross-track (`e_c`) and heading (`e_θ`) errors along closed trajectories (`1.5 cm` bins) with a `4 mm` camera-noise deadzone and phase-lead lookup (`2` bins), compensating recurring floor friction, motor asymmetry, and delay without altering RL inputs (`|Δv| ≤ 2.5 cm/s`, `|Δω| ≤ 0.35 rad/s`).
2. **Online Steering-Gain Calibration ($\hat{g}_\omega$):** Estimates actual yaw response from `AKF` vs delayed `w_cmd` (`[0.82, 1.25]`) with a `0.12` deadband so it stays idle under nominal conditions and never fights the built-in `DOB`, only compensating when real-floor understeer/slip exceeds 12%.
3. **Curvature-Adaptive EMA:** Smooths high-frequency micro-jitter on straightaways (`α = 0.78`) while opening to full bandwidth (`α → 1.0`) during corners or tracking corrections.
4. **Inner-Wheel Anti-Stiction Shaping:** When turning tightly (`|ω| ≥ 1.65 rad/s`) and the inner wheel drops into static PWM deadzone (`|v_in| < 1.8 cm/s`), nudges `v` gently (`≤ 1.8 cm/s`) to keep the inner wheel rolling without changing ESP32 firmware.

Each layer has an independent on/off toggle in `ParallelEnhancerConfig` (all enabled by default in `OnnxTrackingController`; pass `enhancer_config=None` to run pure `v2.0` `MM2M`).

## Architecture Overview

```mermaid
flowchart LR
    CAM["30 Hz Overhead Camera<br/>(±4mm, 40ms Delay, 250ms Blackout)"] --> AKF["Arc-Length Kalman Filter (AKF)<br/>+ Heading Spike Rejector (±6°/tick)"]
    AKF --> PROJ["Windowed Spatial Projection<br/>(Anti-Phase-Jump s*)"]
    PROJ --> GOV["Curvature Speed Governor<br/>(a_lat_max = 0.28 m/s²)"]
    GOV --> WPROF["Wheel-Velocity Profile<br/>(v_L_ref, v_R_ref @ t, t+Δt, t+2Δt)"]
    GOV --> TREF["Time-Warped Reference Clock (t_ref)"]
    TREF --> BS["Midpoint Backstepping + DOB<br/>+ dκ/ds Feedforward"]
    AKF --> OBS["38D Actor Observation"]
    PROJ --> OBS
    WPROF --> OBS
    OBS --> ONNX["38D MM2M PPO Actor (ONNX)<br/>Residual (Δv, Δω)"]
    BS --> FUSE["Command Fusion<br/>u_cand = u_base + u_res"]
    ONNX --> FUSE
    FUSE --> ENH["4-Layer Parallel Enhancer<br/>(ILC → GainCal → Adaptive EMA → Anti-Stiction)"]
    ENH --> CBF["Predictive Cone CBF<br/>Safety Shield"]
    CBF --> ESP["ESP32 50 Hz Wheel PID<br/>(STARTVW: v_cmd, ω_cmd)"]
```

## Benchmark Comparison (`Base Law` vs `MM2M v2.0` vs `v3.0`)

### 45s Realistic Floor & Deadzone Benchmark (`v_nom = 32 cm/s`, `lat_slip = 0.04`, `deadzone_pwm = 4.0`, `40 ms` delay)

Evaluated over 900 closed-loop steps (`scripts/eval_mm2m_parallel_4layers.py`, `OOB = 0/6` for all controllers):

| Trajectory | Base Law RMSE (cm) | `MM2M` `v2.0` RMSE / Max (cm) | **`v3.0` (`MM2M + 4L`) RMSE / Max (cm)** | `v3.0` `P95` (cm) | `v3.0` `WheelRMSE` (cm/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Circle` | `4.111` | `0.221` / `0.72` | **`0.211`** / **`0.53`** | `0.43` | `2.57` |
| `Butterfly` | `3.261` | `0.492` / **`1.47`** | **`0.490`** / `1.49` | **`1.00`** | `17.57` |
| `Rounded_Rect` | `7.322` | **`0.563`** / `2.18` | `0.598` / **`2.13`** | `1.26` | `9.58` |
| `Eight` ($R_{\min} = 5.3\text{ cm}$) | `1.468` | `0.667` / `2.00` | **`0.647`** / **`1.95`** | **`1.61`** | `11.69` |
| `Chicane_Slalom` | `3.807` | `1.355` / `3.73` | **`1.306`** / `3.73` | **`3.01`** | `9.29` |
| `Spiral_Smooth` (`2×250 ms` Blackout + Spikes) | `2.187` | `0.428` / `1.02` | **`0.419`** / `1.02` | `0.79` | `8.22` |

### Zero-Shot Generalization on 9 Unseen Trajectories (`MM2M` Base Policy)

Evaluated under `v_nom = 0.32 m/s`, `cam_delay_s = 0.04 s`, `max_episode_steps = 350`, `ang_spike_prob = 0.0` (`scripts/eval_unseen_9_trajectories.py`):
- **Mean across 9 unseen trajectories:** `CTE RMSE = 0.959 cm`, `Mean Max = 2.19 cm`, `Mean WheelRMSE = 9.34 cm/s`
- Highlights: `Spiral_Smooth = 0.503 cm`, `Slalom_Sin = 1.157 cm`, `Double_Chicane = 1.230 cm (Max 2.21 cm)`, `Lissajous_2x3 = 1.503 cm`

### ONNX Runtime Verification (`models/tracking_policy.onnx`)

- Input / Output: `raw_obs` (`38D` float32, fused `VecNormalize` stats) → `residual_action` (`2D` float32)
- Parity `max |SB3 - ORT|`: **`5.96e-07`**
- Single-step ONNX CPU latency: **`0.0379 ms/step`** (**`26.4 kHz`**)

## Sim-to-Real Deployment Guide (Real Mini-Robot Hardware)

This repository includes the complete hardware, firmware, and `20 Hz` deployment stack for `Mobile_Robot_1` (`R = 0.034 m`, `L = 0.171 m`, `50 Hz` ESP32 PID + `30 Hz` overhead camera):

- **Mechanical CAD & BOM:** [`hardware/BOM_AND_PINOUT.md`](hardware/BOM_AND_PINOUT.md) and `.STEP` files in [`hardware/cad/`](hardware/cad/).
- **Ready-to-Flash ESP32 Firmware:** [`firmware/`](firmware/) (`Master_RF1`, `Master_WiFi`, `Slave_RF`, `Slave_WiFi`) pre-patched with `STARTVW`, `ID 8 VwPacket`, and `VW_WATCHDOG_MS = 300` (see [`firmware_patch/README_PATCH.md`](firmware_patch/README_PATCH.md) for protocol details).
- **Camera & `20 Hz` Runner:** [`deploy/camera_bridge.py`](deploy/camera_bridge.py) (`LensUndistort`, `ArenaHomography`, `AdaptiveKalman6D`) and [`deploy/run_sim2real.py`](deploy/run_sim2real.py) (`--dry-run`, `Serial`, or `UDP`).
- **Step-by-Step Bring-Up Guide:** [`docs/SIM2REAL_GUIDE.md`](docs/SIM2REAL_GUIDE.md).

```bash
# Verify full 20 Hz deployment stack offline (--dry-run)
python deploy/run_sim2real.py --dry-run --traj rounded_rect --steps 300

# Run live on ESP32 via USB Serial (COM3) or Wi-Fi UDP
python deploy/run_sim2real.py --transport serial --port COM3 --traj circle --duration 30
```

## Directory Structure

```text
mobile_robot_tracking_rl/
├── assets/                 # 2x2 15s v3.0 demo GIF
├── configs/                # Curriculum & fine-tuning config (train_tracking.yaml)
├── controllers/            # Classical baselines (NMPC, Backstepping, SMC, PID)
├── envs/                   # Gym environment, AKF, analytical & procedural trajectories
├── firmware_patch/         # ESP32 50 Hz PID STARTVW interface notes
├── models/                 # Physics core, 4-layer enhancer, ONNX controller, tracking_policy.onnx, checkpoints/
├── scripts/                # Training, benchmarks, ONNX export, unseen eval, video/GIF renderers
└── tests/                  # pytest suite (env, CBF, 4-layer enhancer, weight surgery, ONNX parity)
```

## Setup and Commands

```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt

# Unit & parity tests
pytest tests/test_tracking_env.py -q

# Benchmark & render 45s comparison videos (Base Law vs MM2M v2.0 vs v3.0)
python scripts/eval_mm2m_parallel_4layers.py

# Render 2x2 15s README demo GIF
python scripts/render_v3_demo_gif.py
```

## License

Released under the [MIT License](LICENSE).
