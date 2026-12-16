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

## Benchmark Comparison (`Classical Baselines` vs `MM2M v2.0` vs `v3.0`)

### 1. Classical Controllers vs `v3.0` (45s / 900 steps, `v_nom = 32 cm/s`, `lat_slip = 0.04`, `deadzone_pwm = 4.0`, `40 ms` delay)

Reproducible via `python scripts/eval_baselines_and_ablation.py` (all controllers evaluated under identical `AKF`, camera delay, packet drops, and `Predictive Cone CBF` shield):

| Trajectory | `Kanayama` RMSE (Max) | `Backstepping` RMSE (Max) | `Adaptive SMC` RMSE (Max) | `NMPC` (`H=8`) RMSE (Max) | `Base Law` RMSE (Max) | `MM2M` `v2.0` RMSE (Max) | **`v3.0` (`MM2M+4L`) RMSE (Max)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Circle` | `7.387` (`16.59`) | `1.881` (`6.84`) | `3.469` (`9.09`) | `5.740` (`12.95`) | `4.111` (`9.67`) | `0.221` (`0.72`) | **`0.211`** (**`0.53`**) |
| `Butterfly` | `5.257` (`17.38`) | `5.799` (`23.56`) | `11.654` (`24.99`) | `9.968` (`24.23`) | `3.261` (`11.30`) | `0.492` (**`1.47`**) | **`0.490`** (`1.49`) |
| `Rounded_Rect` | `8.265` (`24.34`) | `9.198` (`24.86`) | `10.885` (`24.90`) | `8.936` (`24.84`) | `7.322` (`23.02`) | **`0.563`** (`2.18`) | `0.598` (**`2.13`**) |
| `Eight` ($R_{\min}=5.3\text{ cm}$) | `6.720` (`17.79`) | `6.494` (`16.82`) | `9.448` (`24.92`) | `8.865` (`24.05`) | `1.468` (`5.07`) | `0.667` (`2.00`) | **`0.647`** (**`1.95`**) |
| `Chicane` | `7.628` (`24.98`) | `12.715` (`29.58`) | `19.092` (`39.76`) | `15.814` (`36.11`, `oob=1`) | `3.807` (`12.22`) | `1.355` (`3.73`) | **`1.306`** (**`3.73`**) |
| `Spiral_Stress` (`2×250 ms` Blackout) | `2.514` (`9.33`) | `0.925` (`1.83`) | `6.176` (`13.04`) | `7.603` (`17.10`) | `2.187` (`7.01`) | `0.428` (`1.02`) | **`0.419`** (**`1.02`**) |

- **Compute Speed:** `v3.0` ONNX inference runs in **`0.0379 ms/step`** (`26.4 kHz`) — **~90× faster** than `NMPC` (`3.429 ms/step`) while achieving **10×–25× lower tracking RMSE** and `0/6 OOB` (`NMPC` hits `1/6 OOB` on `Chicane`).

### 2. 4-Layer Enhancer Ablation Study (Nominal vs High-Slip Floor Stress)

Each layer toggled independently on top of `MM2M v2.0` (`45s / 900 steps`, `OOB = 0` across all variants):

| Trajectory (`lat_slip=0.04, dz=4.0`) | `v2.0` | `+ILC` | `+GainCal` | `+EMA` | `+AntiStic` | **`Full v3.0`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Circle` | `0.221` (`0.72`) | `0.227` (`0.72`) | **`0.206`** (`0.54`) | `0.221` (`0.72`) | `0.221` (`0.72`) | `0.211` (**`0.53`**) |
| `Butterfly` | `0.492` (`1.47`) | **`0.483`** (`1.46`) | `0.508` (`1.54`) | `0.492` (`1.47`) | `0.488` (`1.47`) | `0.490` (`1.49`) |
| `Rounded_Rect` | `0.563` (`2.18`) | `0.596` (`2.29`) | `0.561` (`2.18`) | **`0.543`** (**`1.68`**) | `0.563` (`2.18`) | `0.598` (`2.13`) |
| `Eight` | `0.667` (`2.00`) | `0.654` (`1.91`) | `0.659` (`2.05`) | `0.667` (`1.99`) | `0.667` (`2.00`) | **`0.647`** (`1.95`) |
| `Chicane` | `1.355` (`3.73`) | **`1.305`** (`3.73`) | `1.353` (`3.73`) | `1.355` (`3.73`) | `1.355` (`3.73`) | `1.306` (`3.73`) |
| `Spiral_Stress` | `0.428` (`1.02`) | `0.435` (`1.04`) | **`0.406`** (**`0.98`**) | `0.428` (`1.02`) | `0.428` (`1.02`) | `0.419` (`1.02`) |

Under **High-Slip Floor Stress (`lat_slip = 0.18, dz = 5.0`)**, `OnlineSteeringGainCalibrator` (`+GainCal` / `Full v3.0`) reduces severe understeer on tight curves (`Eight`: `1.439 -> 1.351 cm`, `Butterfly`: `1.224 -> 1.194 cm`, `Spiral_Stress`: `1.652 -> 1.634 cm`) with `OOB = 0`. See [`docs/CONTROL_THEORY.md`](docs/CONTROL_THEORY.md) for closed-form CBF feasibility and time-scale separation details.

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
- **Step-by-Step Bring-Up Guide:** [`docs/SIM2REAL_GUIDE.md`](docs/SIM2REAL_GUIDE.md) and [`docs/CONTROL_THEORY.md`](docs/CONTROL_THEORY.md).
- **Real Hardware Test Video:** [VisionBot Test 1 — Real-World Arena Validation (YouTube)](https://www.youtube.com/watch?v=KUKsDp1LQ6E).

```bash
# Verify full 20 Hz deployment stack offline (--dry-run)
python deploy/run_sim2real.py --dry-run --traj rounded_rect --steps 300

# Run live on ESP32 via USB Serial (COM3) or Wi-Fi UDP
python deploy/run_sim2real.py --transport serial --port COM3 --traj circle --duration 30
```

## Directory Structure

```text
mobile_robot_tracking_rl/
├── .github/workflows/      # Multi-OS CI (lint, hygiene, pytest matrix, ONNX & dry-run smoke)
├── assets/                 # 2x2 15s v3.0 demo GIF
├── configs/                # Curriculum & fine-tuning config (train_tracking.yaml)
├── controllers/            # Classical baselines (NMPC, Backstepping, SMC, PID)
├── deploy/                 # 30 Hz camera/AKF bridge (camera_bridge.py) & 20 Hz runner (run_sim2real.py)
├── docs/                   # Sim-to-Real bring-up guide & control theory / CBF proofs
├── envs/                   # Gym environment, AKF, analytical & procedural trajectories
├── firmware/               # Ready-to-flash ESP32 sketches (Master/Slave RF & Wi-Fi w/ STARTVW)
├── firmware_patch/         # Patch diffs and STARTVW protocol documentation
├── hardware/               # CAD (.STEP) files, BOM, and ESP32 GPIO pinout
├── models/                 # Physics core, 4-layer enhancer, ONNX controller, tracking_policy.onnx, checkpoints/
├── scripts/                # Training, NMPC/ablation benchmarks, ONNX export, video/GIF renderers
├── tests/                  # pytest suite (env, CBF, 4-layer enhancer, Sim-to-Real dry-run, ONNX parity)
├── Dockerfile              # Reproducible headless container for tests and dry-run
├── CITATION.cff            # Citation metadata
├── pyproject.toml          # Package & pytest configuration
└── requirements.txt        # Python dependencies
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

# Or run tests inside Docker
docker build -t mobile-robot-tracking-rl . && docker run --rm mobile-robot-tracking-rl
```

## License

Released under the [MIT License](LICENSE).
