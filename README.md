# Mobile Robot Visual Servoing Tracking RL

> Language: **English** | [Tiếng Việt](README_VI.md)

Trajectory tracking controller for a two-wheel differential-drive robot (`R = 0.034 m`, `L = 0.171 m`) operating in a `1.0 × 1.0 m` arena under `20 Hz` outer-loop visual servoing. The controller pairs a nonlinear physics baseline (Midpoint Backstepping, spatial $d\kappa/ds$ feedforward, Delay-Matched Disturbance Observer, and Predictive Cone CBF) with a `38D` residual PPO policy exported to ONNX (`52D` asymmetric critic during training).

![Tracking Demo](assets/tracking_demo_74M.gif)

## What This Repository Contains

- `envs/`: `MobileRobotTrackingEnv` (`100 Hz` physics substep, `20 Hz` RL step, `50 Hz` wheel PID model), Arc-Length Kalman Filter (`AKF`), and procedural/analytical trajectory generators (`trajectories.py`)
- `models/`: `PhysicsResidualCore` (`models/physics_residual_core.py`), `OnnxTrackingController` (`models/onnx_controller.py`), asymmetric policy definition, exported `tracking_policy.onnx` (`38D`), and checkpoint pair `models/checkpoints/best_sub1cm_MM2M.zip` + `vec_normalize_MM2M.pkl`
- `controllers/`: Classical baselines (`NMPC`, `Backstepping`, `Adaptive SMC`, `Kanayama`, `Adaptive PID`)
- `configs/`: Curriculum and fine-tuning config (`configs/train_tracking.yaml`)
- `scripts/`: PPO training (`01_train_tracking_ppo.py`), 5-tier benchmark (`02_benchmark_vs_baseline.py`), ONNX export (`03_export_onnx.py`), 9 unseen trajectories eval (`eval_unseen_9_trajectories.py`), and video renderers
- `tests/`: Unit, physics-parity, CBF, and ONNX closed-loop tests (`tests/test_tracking_env.py`)

## Latest Progress (`v2.0-wheel38-mm2m`)

- **32D → 38D Wheel-Velocity Feedforward (`95M`):** Added 6 actor observation dims (`obs[32:38]`) containing feasible reference wheel speeds `(v_L_ref, v_R_ref)` from `compute_governed_speed` at current time and two lookahead steps (`t + Δt`, `t + 2Δt`), transferred cleanly via weight surgery from `88M`.
- **10×1M Adaptive Refinement (`105M`):** Anchored residual actions to the ideal `(v_L_ref, v_R_ref)` wheel profile (`w_wheel_track`) alongside proportional spatial tracking gains, cutting `Circle` CTE to `0.249 cm` and `Eight` CTE to `0.875 cm`.
- **Pointwise Minimax + Wheel-Graph Hard Anchor (`MM2M`, `+2M` steps):** Removed the `exp(-(ec/0.015)^2)` attenuation floor in `r_wheel` (`wheel_ec_floor = 0.85`), widened spatial gradient support (`w_track_wide = 0.45`), and penalized inward corner-cutting (`corner_cut_mult = 1.80` when `ec_true * kappa_3pt < 0`).
- **ONNX 38D Deployment:** `models/tracking_policy.onnx` (`307,209 bytes`) matches SB3 within `max |SB3 - ORT| = 5.96e-07` at `0.0379 ms/step` (`26.4 kHz` single-thread CPU).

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
    OBS --> ONNX["38D PPO Actor (ONNX)<br/>Residual (Δv, Δω)"]
    BS --> FUSE["Command Fusion<br/>u_cand = u_base + u_res"]
    ONNX --> FUSE
    FUSE --> CBF["Predictive Cone CBF<br/>Safety Filter"]
    CBF --> ESP["ESP32 50 Hz Wheel PID<br/>(v_cmd, ω_cmd)"]
```

### Controller Parameters (`models/physics_residual_core.py`)

| Parameter | Value | Notes |
| :--- | :---: | :--- |
| Wheel radius / Axle track | `0.034 m` / `0.171 m` | `HALF_AXLE_M = 0.0855 m` |
| Arena bounds | `0.50 m` (`1.0 × 1.0 m`) | CBF margin `0.075 m` |
| Control rates | `20 Hz` RL / `50 Hz` PID | Physics substep `100 Hz` |
| Linear / angular limits | `[-0.10, +0.50] m/s` / `[2.15, 3.05] rad/s` | `dynamic_w_max(v)` |
| Speed governor | `A_LAT_GOV = 0.28 m/s²` | Lookahead `[0.06, 0.14, 0.24] m` |
| Delay-matched DOB | `DOB_GAIN = 0.70`, `DOB_TAU_S = 0.35 s` | Freezes on `\|Δω\| > 1.20 rad/s` |
| Predictive Cone CBF | `0.22 s` horizon, `0.78 m/s²` brake | Cushion `0.145 m`, `< 0.02 ms/step` |

## Benchmark Results (`MM2M` — 38D Wheel-FF + Pointwise Minimax)

### Standard Trajectories (`v_nom = 32 cm/s`, `CAM_DELAY = 40 ms`, `15 s`)

| Trajectory | CTE RMSE (cm) | P95 CTE (cm) | Max CTE (cm) | `> 1.0 cm` Rate | `WheelRMSE` (`P95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Circle` | **0.224** | 0.47 | 0.54 | 0.0% | 4.30 (`2.20`) cm/s |
| `Butterfly` | **0.372** | 0.70 | 1.41 | 3.7% | 8.55 (`12.36`) cm/s |
| `Rounded_Rect` | **0.438** | 0.85 | 1.03 | 1.3% | 7.48 (`12.69`) cm/s |
| `Eight` ($R_{\min} = 5.3\text{ cm}$) | **0.891** | 1.85 | 2.04 | 24.3% | 8.93 (`13.79`) cm/s |

### Zero-Shot Generalization on 9 Unseen Trajectories (`scripts/eval_unseen_9_trajectories.py`)

Evaluated under `v_nom = 0.32 m/s`, `cam_delay_s = 0.04 s`, `max_episode_steps = 350`, `ang_spike_prob = 0.0`:
- **Mean across 9 unseen trajectories (`MM2M`):** `CTE RMSE = 0.959 cm`, `Mean Max = 2.19 cm`, `Mean WheelRMSE = 9.34 cm/s`
- Highlights: `Spiral_Smooth = 0.503 cm`, `Slalom_Sin = 1.157 cm`, `Double_Chicane = 1.230 cm (Max 2.21 cm)`, `Lissajous_2x3 = 1.503 cm`

### ONNX Runtime Verification (`models/tracking_policy.onnx`)

- Input / Output: `raw_obs` (`38D` float32, fused VecNormalize stats) → `residual_action` (`2D` float32)
- Parity `max |SB3 - ORT|`: **`5.96e-07`**
- Single-step CPU latency: **`0.0379 ms/step`** (**`26.4 kHz`**)

## Directory Structure

```text
mobile_robot_tracking_rl/
├── assets/                 # Demo GIF and benchmark plots
├── configs/                # Curriculum & fine-tuning config (train_tracking.yaml)
├── controllers/            # Classical baselines (NMPC, Backstepping, SMC, PID)
├── envs/                   # Gym environment, AKF, analytical & procedural trajectories
├── firmware_patch/         # ESP32 50 Hz PID interface notes
├── models/                 # Physics core, ONNX controller, tracking_policy.onnx, checkpoints/
├── scripts/                # Training, benchmarks, ONNX export, unseen eval, video renderers
└── tests/                  # pytest suite (env, CBF, weight surgery, ONNX parity)
```

## Usage

### Setup and Tests

```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt

pytest tests/test_tracking_env.py -q
```

### Evaluation, ONNX Export, and Rendering

```bash
# Evaluate 9 unseen analytical trajectories
python scripts/eval_unseen_9_trajectories.py

# Export 38D ONNX policy from MM2M checkpoint and check parity
python scripts/03_export_onnx.py --tag MM2M

# Render 15s comparison videos (Base Law vs 105M vs MM2M) into outputs/videos/
python scripts/render_mm2m_videos.py
```

### Deployment Snippet (`20 Hz` ONNX Controller)

```python
from envs.trajectories import ReferenceTrajectory, TrajectorySpec
from models.onnx_controller import OnnxTrackingController

ctrl = OnnxTrackingController("models/tracking_policy.onnx")
ctrl.reset()

traj = ReferenceTrajectory(
    TrajectorySpec(traj_type="rounded_rect", scale_x=0.29, scale_y=0.29, v_nom=0.32, closed=True)
)

for step_idx in range(300):
    t_sec = step_idx * 0.05
    v_cmd_cms, w_cmd_rads = ctrl.step_from_akf_telemetry(
        x_cm=0.0, y_cm=0.0, phi_deg=0.0,
        vx_cms=0.0, vy_cms=0.0, w_rads=0.0,
        traj=traj, t_sec=t_sec, cam_stale=False,
    )
```

## Known Limitations

- **Extreme tight-apex deadzone (`Eight`, $R_{\min} = 5.3\text{ cm} < L/2$):** At the sharpest apex, inner wheel speed drops to `0.6–2.0 cm/s` inside `deadzone_pwm = 4.0`, limiting further reduction of the `~2.04 cm` peak CTE solely via reward shaping.
- **PARETO32 stress edge case (`idx=22`, `butterfly`):** `1/32` OOB persists late in the episode (`t=355`) under simultaneous `v_nom = 0.24 m/s`, `lat_slip = 0.05`, `motor_lag = 0.09 s`, `250 ms` forced blackout, and angular spikes.

## License

Released under the [MIT License](LICENSE).
