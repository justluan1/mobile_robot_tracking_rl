# Scripts Directory (`v3.0`)

## Ready-to-Run Scripts (Out-of-the-Box with `models/tracking_policy.onnx`)

- `eval_mm2m_parallel_4layers.py`: Benchmark and render 45s comparison videos (`Base Law` vs `MM2M v2.0` vs `v3.0 MM2M + 4-Layer`) into `outputs/videos/mm2m_4layer_45s/`.
- `render_v3_demo_gif.py`: Render the 2×2 15s demo GIF (`assets/tracking_demo_v3.gif`).
- `03_export_onnx.py`: Export `models/checkpoints/best_sub1cm_MM2M.zip` + `vec_normalize_MM2M.pkl` to `models/tracking_policy.onnx` and verify SB3/ORT parity (`python scripts/03_export_onnx.py --tag MM2M`).

## Training & Historical Evaluation Scripts

- `01_train_tracking_ppo.py`, `curriculum_utils.py`: PPO curriculum training pipeline.
- `02_benchmark_vs_baseline.py`, `04_render_tracking_video.py`, `05_weakness_diagnostic.py`, `eval_unseen_9_trajectories.py`, `render_105m_videos.py`: Historical evaluation and shared rendering helpers (require passing `--weights-dir` to archived training checkpoints if executed standalone).
- `legacy/`: Older standalone video comparison renderers (`render_15s_videos.py`, `render_comparison_videos.py`, `render_mm2m_videos.py`).
