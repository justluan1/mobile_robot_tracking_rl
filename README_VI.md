# Điều khiển Bám Quỹ đạo Robot Vi sai (`v3.0`)

[![CI](https://github.com/justluan1/mobile_robot_tracking_rl/actions/workflows/ci.yml/badge.svg)](https://github.com/justluan1/mobile_robot_tracking_rl/actions/workflows/ci.yml)

> Ngôn ngữ: [English](README.md) | **Tiếng Việt**

Hệ thống bám quỹ đạo cho robot vi sai hai bánh (`R = 0.034 m`, `L = 0.171 m`) chạy trong sân `1.0 × 1.0 m` ở tần số vòng ngoài `20 Hz`. Phiên bản **`v3.0`** kết hợp policy PPO phần dư `38D` (`MM2M`, `52D` asymmetric critic khi huấn luyện) và nền vật lý phi tuyến (`Midpoint Backstepping`, feedforward $d\kappa/ds$, bộ quan sát nhiễu `DOB`, lá chắn `Predictive Cone CBF`) cùng **Bộ Nâng cấp Song song 4 Tầng (Zero-Training)** để chạy thực tế (Sim-to-Real) mà không cần train lại weights hay sửa phần cứng xe.

![Tracking Demo v3.0](assets/tracking_demo_v3.gif)

## Điểm mới của `v3.0` (`MM2M` + 4-Layer Parallel Enhancer)

Kế thừa trực tiếp nền `v2.0` (`MM2M` — `38D` feedforward vận tốc bánh xe + Pointwise Minimax), `v3.0` bổ sung lớp điều khiển song song `20 Hz` ([parallel_enhancer.py](models/parallel_enhancer.py)) đặt **ngay trước lá chắn an toàn `Predictive Cone CBF`**:

1. **Spatial ILC (`s`-indexed):** Ghi lại sai số lặp theo cung đường `s` (`1.5 cm/bin`) cho các quỹ đạo kín, có deadzone `4 mm` tránh học nhiễu camera và nhìn trước `2` bin, giúp tự bù ma sát sàn thật, lệch hai động cơ và độ trễ hệ thống (`|Δv| ≤ 2.5 cm/s`, `|Δω| ≤ 0.35 rad/s`).
2. **Online Steering-Gain Calibration ($\hat{g}_\omega$):** Ước lượng độ hụt lực xoay thực tế từ `AKF` so với lệnh `ω_cmd` trễ, kèm deadband `0.12` để không xung đột với `DOB` sẵn có và chỉ bù khi sàn thực bị trượt/lệch > 12%.
3. **Curvature-Adaptive EMA:** Làm mượt lệnh trên đoạn thẳng (`α = 0.78`) để êm bánh răng, đồng thời mở băng thông về `1.0` ngay khi vào cua hoặc cần sửa sai số.
4. **Inner-Wheel Anti-Stiction Shaping:** Khi vào cua siêu gắt (`|ω| ≥ 1.65 rad/s`) khiến bánh trong rơi vào vùng ma sát tĩnh (`|v_in| < 1.8 cm/s`), tự động nắn nhẹ `v` (`≤ 1.8 cm/s`) giúp bánh trong không bị khựng mà không cần sửa firmware ESP32.

Cả 4 tầng đều có công tắc bật/tắt độc lập qua `ParallelEnhancerConfig` (mặc định bật sẵn trong `OnnxTrackingController`; truyền `enhancer_config=None` để chạy thuần `v2.0`).

## Kiến trúc Hệ thống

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
    OBS --> ONNX["38D MM2M PPO Actor (ONNX)<br/>Phần dư (Δv, Δω)"]
    BS --> FUSE["Hòa trộn Lệnh<br/>u_cand = u_base + u_res"]
    ONNX --> FUSE
    FUSE --> ENH["Bộ Nâng cấp Song song 4 Tầng<br/>(ILC → GainCal → Adaptive EMA → Anti-Stiction)"]
    ENH --> CBF["Predictive Cone CBF<br/>Bộ lọc An toàn"]
    CBF --> ESP["ESP32 PID 50 Hz<br/>(STARTVW: v_cmd, ω_cmd)"]
```

## Bảng So sánh Hiệu năng (`Base Law` vs `MM2M v2.0` vs `v3.0`)

### Benchmark 45s Điều kiện Sàn thực & Vùng chết (`v_nom = 32 cm/s`, `lat_slip = 0.04`, `deadzone_pwm = 4.0`, trễ `40 ms`)

Chạy 900 bước vòng kín (`scripts/eval_mm2m_parallel_4layers.py`, `OOB = 0/6` ở tất cả cấu hình):

| Quỹ đạo | Base Law RMSE (cm) | `MM2M` `v2.0` RMSE / Max (cm) | **`v3.0` (`MM2M + 4L`) RMSE / Max (cm)** | `v3.0` `P95` (cm) | `v3.0` `WheelRMSE` (cm/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Circle` | `4.111` | `0.221` / `0.72` | **`0.211`** / **`0.53`** | `0.43` | `2.57` |
| `Butterfly` | `3.261` | `0.492` / **`1.47`** | **`0.490`** / `1.49` | **`1.00`** | `17.57` |
| `Rounded_Rect` | `7.322` | **`0.563`** / `2.18` | `0.598` / **`2.13`** | `1.26` | `9.58` |
| `Eight` ($R_{\min} = 5.3\text{ cm}$) | `1.468` | `0.667` / `2.00` | **`0.647`** / **`1.95`** | **`1.61`** | `11.69` |
| `Chicane_Slalom` | `3.807` | `1.355` / `3.73` | **`1.306`** / `3.73` | **`3.01`** | `9.29` |
| `Spiral_Smooth` (`2×250 ms` Blackout + Gai) | `2.187` | `0.428` / `1.02` | **`0.419`** / `1.02` | `0.79` | `8.22` |

### Tổng quát hóa Zero-Shot trên 9 Quỹ đạo Lạ (Policy gốc `MM2M`)

Đánh giá tại `v_nom = 0.32 m/s`, `cam_delay_s = 0.04 s`, `max_episode_steps = 350`, `ang_spike_prob = 0.0` (`scripts/eval_unseen_9_trajectories.py`):
- **Trung bình 9 quỹ đạo lạ:** `CTE RMSE = 0.959 cm`, `Mean Max = 2.19 cm`, `Mean WheelRMSE = 9.34 cm/s`
- Tiêu biểu: `Spiral_Smooth = 0.503 cm`, `Slalom_Sin = 1.157 cm`, `Double_Chicane = 1.230 cm (Max 2.21 cm)`, `Lissajous_2x3 = 1.503 cm`

### Kiểm chứng ONNX (`models/tracking_policy.onnx`)

- Đầu vào / Đầu ra: `raw_obs` (`38D` float32, đã gộp thống kê `VecNormalize`) → `residual_action` (`2D` float32)
- Sai số `max |SB3 - ORT|`: **`5.96e-07`**
- Độ trễ CPU đơn bước: **`0.0379 ms/step`** (**`26.4 kHz`**)

## Hướng dẫn Sim-to-Real (Đưa lên Xe Robot Thật)

Mô phỏng trong repo khớp đúng hàm truyền động cơ DC bậc 2 + vòng lặp **PID bánh xe 50 Hz** (`init_robot_params.m`: `R = 0.034 m`, `L = 0.171 m`) và đặc tính camera trên trần **30 Hz** (trễ ~40 ms, nhiễu ±4 mm, có thể mất khung tạm thời):

1. **Firmware ESP32 (vòng trong `50 Hz`):**
   - Không cần thay đổi cơ khí hay viết lại deadzone compensation. Chỉ cần ghép giao diện nhận lệnh `STARTVW` như hướng dẫn tại [firmware_patch/README_PATCH.md](firmware_patch/README_PATCH.md):
     - Gói tin từ PC ở `20 Hz`: `STARTVW,<v_cmd_cms>,<w_cmd_rads>`
     - Có `VW_WATCHDOG_MS = 300` (tự dừng bánh nếu mất kết nối PC) và `slewRateAndEMA` trước vòng PID 50 Hz.
2. **Vòng điều khiển phía PC (`20 Hz`):**
   - Đọc pose từ camera 30 Hz qua `AKF`, rồi gọi `OnnxTrackingController` mỗi `50 ms`:
     ```python
     from envs.trajectories import ReferenceTrajectory, TrajectorySpec
     from models.onnx_controller import OnnxTrackingController

     # Mặc định v3.0 bật sẵn 4-Layer Parallel Enhancer
     ctrl = OnnxTrackingController("models/tracking_policy.onnx")
     ctrl.reset()

     traj = ReferenceTrajectory(
         TrajectorySpec(traj_type="rounded_rect", scale_x=0.29, scale_y=0.29, v_nom=0.32, closed=True)
     )

     for step_idx in range(300):
         v_cmd_cms, w_cmd_rads = ctrl.step_from_akf_telemetry(
             x_cm=0.0, y_cm=0.0, phi_deg=0.0,
             vx_cms=0.0, vy_cms=0.0, w_rads=0.0,
             traj=traj, t_sec=step_idx * 0.05, cam_stale=False,
         )
         # Gửi f"STARTVW,{v_cmd_cms:.2f},{w_cmd_rads:.4f}\n" xuống ESP32
     ```
3. **Bật/Tắt nhanh khi chạy thực tế (`ParallelEnhancerConfig`):**
   - **Quỹ đạo kín lặp vòng (`Circle`, `Butterfly`, `Rounded_Rect`, đường chạy cố định):** Giữ bật cả 4 tầng (`enable_ilc=True`).
   - **Quỹ đạo hở / không lặp:** `SpatialILC` tự động bỏ qua khi `traj.spec.closed=False`.
   - **Sàn trơn hoặc tải nặng:** Giữ `enable_gain_cal=True` (chỉ can thiệp khi độ hụt lực xoay thực tế > 12%).
   - **Quay về thuần `v2.0` (`MM2M`):** Truyền `enhancer_config=None`.

## Hướng dẫn Cài đặt & Kiểm thử

```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt

# Chạy toàn bộ unit & parity tests
pytest tests/test_tracking_env.py -q

# Benchmark & xuất 6 video 45s đối chứng (Base Law vs MM2M v2.0 vs v3.0)
python scripts/eval_mm2m_parallel_4layers.py

# Render ảnh GIF demo 2x2 15s cho README
python scripts/render_v3_demo_gif.py
```

## Giấy phép

Phát hành theo [MIT License](LICENSE).
