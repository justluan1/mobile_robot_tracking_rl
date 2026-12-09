# Deployment Models & Checkpoints (`v3.0`)

This directory contains the `38D` ONNX actor (`MM2M`), the zero-training 4-layer parallel enhancer, shared physics residual core, and PPO checkpoints for `Mobile_Robot_1`.

## Inventory & Checksums

| File | Role | Size (bytes) | MD5 | SHA256 |
| :--- | :--- | :---: | :--- | :--- |
| `tracking_policy.onnx` | Deterministic `38D -> 2D` ONNX Actor (`MM2M`, fused `VecNormalize` stats) | `307,209` | `bee3db6c29e9491f2365a10553fe1622` | `1a61ec85a3e91771f6c2afc535d81af01c6d5c171bec8bb80a7b261353bc3e3b` |
| `checkpoints/best_sub1cm_MM2M.zip` | Best Pareto SB3 PPO checkpoint (`38D` Actor / `52D` Critic) | `1,943,246` | `466e0b061a29d663feb6a6c6bfbce363` | `25382587453a80cf86286950d7b24314045cb94d83cc33bc3189a2025c636671` |
| `checkpoints/vec_normalize_MM2M.pkl` | `VecNormalize` running observation/return statistics | `13,165` | `34b98e88f73099b640fd45898216a466` | `a7a4775cdfae949feaf59e23d59fa39475abf3a69c656d94b7154a4e61b73e77` |

## Runtime, Parity & Architecture

- ONNX vs SB3 deterministic parity: `max |SB3 - ORT| = 5.96e-07`
- Single-step ONNX CPU latency: `0.0379 ms/step` (`26.4 kHz`)
- Modules:
  - `physics_residual_core.py`: Midpoint Backstepping, $d\kappa/ds$ feedforward, Delay-Matched DOB, Smooth Curvature Speed Governor, Time-Warped Reference Clock (`t_ref`), Anti-Phase-Jump `project_spatial_tracked()`, and Predictive Cone CBF.
  - `parallel_enhancer.py`: Zero-training 4-layer parallel enhancer (`SpatialILC`, `OnlineSteeringGainCalibrator`, `CurvatureAdaptiveEMA`, `InnerWheelAntiStiction`) sitting before Predictive Cone CBF.
  - `onnx_controller.py`: `20 Hz` deployment wrapper (`OnnxTrackingController`), enabling `ParallelEnhancerConfig()` by default in `v3.0` (pass `enhancer_config=None` for pure `v2.0` behavior).
