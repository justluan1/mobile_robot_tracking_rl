# Điều khiển Bám Quỹ đạo Robot Vi sai (Physics-Informed Residual RL)

> Ngôn ngữ: [English](README.md) | **Tiếng Việt**

Hệ thống bám quỹ đạo cho robot vi sai hai bánh (`R = 0.034 m`, `L = 0.171 m`) chạy trong sân `1.0 × 1.0 m` ở tần số vòng ngoài `20 Hz`. Bộ điều khiển kết hợp nền vật lý phi tuyến (Midpoint Backstepping, feedforward $d\kappa/ds$, Bộ quan sát nhiễu `DOB`, và lá chắn `Predictive Cone CBF`) với mạng PPO phần dư `38D` xuất sang ONNX (`52D` asymmetric critic khi huấn luyện).

![Tracking Demo](assets/tracking_demo_74M.gif)

## Thành phần Chính

- `envs/`: Môi trường `MobileRobotTrackingEnv` (mô phỏng vật lý `100 Hz`, bước RL `20 Hz`, mô hình PID bánh xe `50 Hz`), Arc-Length Kalman Filter (`AKF`), và các bộ sinh quỹ đạo giải tích/thủ tục (`trajectories.py`)
- `models/`: Lõi điều khiển `PhysicsResidualCore` (`models/physics_residual_core.py`), `OnnxTrackingController` (`models/onnx_controller.py`), kiến trúc asymmetric actor-critic, mô hình `tracking_policy.onnx` (`38D`), cùng cặp checkpoint chuẩn `models/checkpoints/best_sub1cm_MM2M.zip` + `vec_normalize_MM2M.pkl`
- `controllers/`: Các bộ điều khiển kinh điển đối chứng (`NMPC`, `Backstepping`, `Adaptive SMC`, `Kanayama`, `Adaptive PID`)
- `configs/`: Cấu hình huấn luyện và tinh chỉnh (`configs/train_tracking.yaml`)
- `scripts/`: Huấn luyện PPO (`01_train_tracking_ppo.py`), benchmark 5 tầng (`02_benchmark_vs_baseline.py`), xuất ONNX (`03_export_onnx.py`), đánh giá 9 quỹ đạo lạ (`eval_unseen_9_trajectories.py`), và render video
- `tests/`: Bộ kiểm thử đơn vị, CBF, weight surgery và parity ONNX vòng kín (`tests/test_tracking_env.py`)

## Cập nhật Mới nhất (`v2.0-wheel38-mm2m`)

- **Nâng cấp `32D → 38D` Wheel-Velocity Feedforward (`95M`):** Bổ sung 6 chiều quan sát (`obs[32:38]`) cung cấp cặp vận tốc hai bánh khả thi `(v_L_ref, v_R_ref)` từ `compute_governed_speed` tại thời điểm hiện tại và 2 bước nhìn trước (`t + Δt`, `t + 2Δt`), kế thừa trọng số từ `88M` qua weight surgery.
- **Tinh chỉnh thích ứng `10×1M` (`105M`):** Neo phần dư hành động theo đồ thị vận tốc hai bánh lý tưởng (`w_wheel_track`) song song với tăng thưởng bám không gian, giảm CTE của `Circle` xuống `0.249 cm` và `Eight` xuống `0.875 cm`.
- **Pointwise Minimax + Wheel-Graph Hard Anchor (`MM2M`, `+2M` steps):** Loại bỏ vùng tắt dần `exp(-(ec/0.015)^2)` trong `r_wheel` (`wheel_ec_floor = 0.85`), bổ sung tầng gradient rộng (`w_track_wide = 0.45`), và phạt gấp `1.80x` hành vi cắt vào phía trong tâm cong (`ec_true * kappa_3pt < 0`).
- **ONNX `38D`:** `models/tracking_policy.onnx` (`307,209 bytes`) đạt sai số `max |SB3 - ORT| = 5.96e-07` và độ trễ `0.0379 ms/step` (`26.4 kHz` trên CPU đơn luồng).

## Kiến trúc & Thông số Kỹ thuật

```mermaid
flowchart LR
    CAM["Camera 30 Hz<br/>(±4mm, trễ 40ms, blackout 250ms)"] --> AKF["Arc-Length Kalman Filter (AKF)<br/>+ Lọc Gai Góc (±6°/nhịp)"]
    AKF --> PROJ["Chiếu Không gian Cửa sổ<br/>(Anti-Phase-Jump s*)"]
    PROJ --> GOV["Curvature Speed Governor<br/>(a_lat_max = 0.28 m/s²)"]
    GOV --> WPROF["Đồ thị Vận tốc Bánh xe<br/>(v_L_ref, v_R_ref @ t, t+Δt, t+2Δt)"]
    GOV --> TREF["Đồng hồ Tham chiếu t_ref"]
    TREF --> BS["Midpoint Backstepping + DOB<br/>+ Feedforward dκ/ds"]
    AKF --> OBS["Vector Quan sát Actor 38D"]
    PROJ --> OBS
    WPROF --> OBS
    OBS --> ONNX["38D PPO Actor (ONNX)<br/>Phần dư (Δv, Δω)"]
    BS --> FUSE["Hòa trộn Lệnh<br/>u_cand = u_base + u_res"]
    ONNX --> FUSE
    FUSE --> CBF["Predictive Cone CBF<br/>Bộ lọc An toàn"]
    CBF --> ESP["ESP32 PID 50 Hz<br/>(v_cmd, ω_cmd)"]
```

### Thông số Lõi Điều khiển (`models/physics_residual_core.py`)

| Thông số | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| Bán kính bánh / Bề rộng trục | `0.034 m` / `0.171 m` | `HALF_AXLE_M = 0.0855 m` |
| Giới hạn sân | `0.50 m` (`1.0 × 1.0 m`) | Lề an toàn CBF `0.075 m` |
| Tần số điều khiển | `20 Hz` RL / `50 Hz` PID | Bước vật lý `100 Hz` |
| Giới hạn vận tốc | `[-0.10, +0.50] m/s` / `[2.15, 3.05] rad/s` | `dynamic_w_max(v)` |
| Speed governor | `A_LAT_GOV = 0.28 m/s²` | Lookahead `[0.06, 0.14, 0.24] m` |
| Bộ quan sát nhiễu (`DOB`) | `DOB_GAIN = 0.70`, `DOB_TAU_S = 0.35 s` | Đóng băng khi `\|Δω\| > 1.20 rad/s` |
| Predictive Cone CBF | Tầm nhìn `0.22 s`, phanh `0.78 m/s²` | Đệm `0.145 m`, `< 0.02 ms/step` |

## Kết quả Đánh giá (`MM2M` — 38D Wheel-FF + Pointwise Minimax)

### 4 Quỹ đạo Chuẩn (`v_nom = 32 cm/s`, `CAM_DELAY = 40 ms`, `15 s`)

| Quỹ đạo | CTE RMSE (cm) | P95 CTE (cm) | Max CTE (cm) | Tỷ lệ `> 1.0 cm` | `WheelRMSE` (`P95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Circle` | **0.224** | 0.47 | 0.54 | 0.0% | 4.30 (`2.20`) cm/s |
| `Butterfly` | **0.372** | 0.70 | 1.41 | 3.7% | 8.55 (`12.36`) cm/s |
| `Rounded_Rect` | **0.438** | 0.85 | 1.03 | 1.3% | 7.48 (`12.69`) cm/s |
| `Eight` ($R_{\min} = 5.3\text{ cm}$) | **0.891** | 1.85 | 2.04 | 24.3% | 8.93 (`13.79`) cm/s |

### Tổng quát hóa Zero-Shot trên 9 Quỹ đạo Lạ (`scripts/eval_unseen_9_trajectories.py`)

Chạy ở điều kiện chuẩn `v_nom = 0.32 m/s`, `cam_delay_s = 0.04 s`, `max_episode_steps = 350`, `ang_spike_prob = 0.0`:
- **Trung bình 9 quỹ đạo lạ (`MM2M`):** `CTE RMSE = 0.959 cm`, `Mean Max = 2.19 cm`, `Mean WheelRMSE = 9.34 cm/s`
- Chi tiết tiêu biểu: `Spiral_Smooth = 0.503 cm`, `Slalom_Sin = 1.157 cm`, `Double_Chicane = 1.230 cm (Max 2.21 cm)`, `Lissajous_2x3 = 1.503 cm`

### Kiểm chứng ONNX (`models/tracking_policy.onnx`)

- Đầu vào / Đầu ra: `raw_obs` (`38D` float32, đã gộp thống kê VecNormalize) → `residual_action` (`2D` float32)
- Sai số `max |SB3 - ORT|`: **`5.96e-07`**
- Độ trễ CPU đơn bước: **`0.0379 ms/step`** (**`26.4 kHz`**)

## Hướng dẫn Sử dụng

```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt

# Chạy toàn bộ unit & parity tests
pytest tests/test_tracking_env.py -q

# Đánh giá tổng quát hóa trên 9 quỹ đạo lạ
python scripts/eval_unseen_9_trajectories.py

# Xuất ONNX 38D từ checkpoint MM2M
python scripts/03_export_onnx.py --tag MM2M

# Render bộ 4 video 15s đối chứng vào outputs/videos/
python scripts/render_mm2m_videos.py
```

## Giới hạn Hiện tại

- **Vùng chết PWM ở đỉnh cua siêu hẹp (`Eight`, $R_{\min} = 5.3\text{ cm} < L/2$):** Tại đỉnh cua gắt nhất, vận tốc bánh trong tụt xuống `0.6–2.0 cm/s` (lọt vào `deadzone_pwm = 4.0`), khiến việc giảm thêm đỉnh `~2.04 cm` chỉ bằng chỉnh hàm thưởng bị giới hạn bởi đáp ứng phần cứng.
- **Ca biên `PARETO32` (`idx=22`, `butterfly`):** Vẫn còn `1/32` OOB ở cuối tập (`t=355`) khi kết hợp đồng thời `v_nom = 0.24 m/s`, `lat_slip = 0.05`, `motor_lag = 0.09 s`, blackout cưỡng bức `250 ms` và gai nhiễu góc.

## Giấy phép

Phát hành theo [MIT License](LICENSE).
