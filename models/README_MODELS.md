# Deployment Models & Checkpoints (`74M Final`)

This directory contains the deployment-ready `32D` ONNX actor, shared physics residual core, and `74M`-step PPO checkpoints for **Mobile_Robot_1**.

## Artifact Inventory & Checksums

| File | Role | Size (bytes) | MD5 | SHA256 |
| :--- | :--- | :---: | :--- | :--- |
| `tracking_policy.onnx` | Deterministic `32D -> 2D` ONNX Actor (includes `VecNormalize` stats) | `301,017` | `fae148b9285f062a80d0ff8d4168e1f0` | `561b77b0335a98fc99a20adda46b8eb61830e757874579219d59c5d3f08a9fc8` |
| `checkpoints/best_sub1cm_74M.zip` | Best Pareto SB3 PPO checkpoint (`74M` steps, `32D` Actor / `46D` Critic) | `1,903,089` | `c04cf12d48a9d2a28254921da24b1c5e` | `63664e946ef9e33b5d6978de4803df65bd8acc85e4fb1ec3238c14ea6332e84a` |
| `checkpoints/vec_normalize_74M.pkl` | `VecNormalize` observation/return running statistics (`74M`) | `11,857` | `57f64f9ae9e1f5ab1cf4d7f423cdc1a6` | `a67d1120fa2ee5dac343ac648cfba14dee11692f92c0d4c2904c61389fb33cbc` |

## Runtime & Parity Metrics (`74M Final`)
- **ONNX vs SB3 Deterministic Parity:** `max |SB3 - ORT| = 4.77e-07`
- **Single-Step CPU Latency (ONNX Runtime):** `0.0264 ms/step` (`37,883 Hz`)
- **Shared Core Modules:**
  - `physics_residual_core.py`: Midpoint Backstepping + $d\kappa/ds$ feedforward + Delay-Matched DOB + Smooth Curvature Speed Governor + Time-Warped Reference Clock (`t_ref`) + Anti-Phase-Jump `project_spatial_tracked()` + Predictive Cone CBF.
  - `onnx_controller.py`: Lightweight `20 Hz` deployment wrapper (`OnnxTrackingController`) with Arc-Length dead-reckoning fallback on stale camera frames (`cam_stale=True`).
