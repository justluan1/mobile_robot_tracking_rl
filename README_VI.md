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

## Bảng So sánh Hiệu năng (`Bộ điều khiển Kinh điển` vs `MM2M v2.0` vs `v3.0`)

### 1. Đối chứng Kinh điển (`Kanayama`, `Backstepping`, `Adaptive SMC`, `NMPC`) vs `v3.0` (`45s / 900 bước`)

Chạy tái lập qua `python scripts/eval_baselines_and_ablation.py` dưới cùng điều kiện `AKF`, trễ camera `40 ms`, rớt gói, `lat_slip = 0.04`, `deadzone_pwm = 4.0` và lá chắn `Predictive Cone CBF`:

| Quỹ đạo | `Kanayama` RMSE (Max) | `Backstepping` RMSE (Max) | `Adaptive SMC` RMSE (Max) | `NMPC` (`H=8`) RMSE (Max) | `Base Law` RMSE (Max) | `MM2M` `v2.0` RMSE (Max) | **`v3.0` (`MM2M+4L`) RMSE (Max)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Circle` | `7.387` (`16.59`) | `1.881` (`6.84`) | `3.469` (`9.09`) | `5.740` (`12.95`) | `4.111` (`9.67`) | `0.221` (`0.72`) | **`0.211`** (**`0.53`**) |
| `Butterfly` | `5.257` (`17.38`) | `5.799` (`23.56`) | `11.654` (`24.99`) | `9.968` (`24.23`) | `3.261` (`11.30`) | `0.492` (**`1.47`**) | **`0.490`** (`1.49`) |
| `Rounded_Rect` | `8.265` (`24.34`) | `9.198` (`24.86`) | `10.885` (`24.90`) | `8.936` (`24.84`) | `7.322` (`23.02`) | **`0.563`** (`2.18`) | `0.598` (**`2.13`**) |
| `Eight` ($R_{\min}=5.3\text{ cm}$) | `6.720` (`17.79`) | `6.494` (`16.82`) | `9.448` (`24.92`) | `8.865` (`24.05`) | `1.468` (`5.07`) | `0.667` (`2.00`) | **`0.647`** (**`1.95`**) |
| `Chicane` | `7.628` (`24.98`) | `12.715` (`29.58`) | `19.092` (`39.76`) | `15.814` (`36.11`, `oob=1`) | `3.807` (`12.22`) | `1.355` (`3.73`) | **`1.306`** (**`3.73`**) |
| `Spiral_Stress` (`2×250 ms` Blackout) | `2.514` (`9.33`) | `0.925` (`1.83`) | `6.176` (`13.04`) | `7.603` (`17.10`) | `2.187` (`7.01`) | `0.428` (`1.02`) | **`0.419`** (**`1.02`**) |

- **Tốc độ tính toán:** Suy luận ONNX của `v3.0` mất **`0.0379 ms/step`** (`26.4 kHz`) — **nhanh gấp ~90 lần** `NMPC` (`3.429 ms/step`) nhưng sai số RMSE thấp hơn **10×–25×** và đạt `0/6 OOB` (`NMPC` bị `1/6 OOB` ở `Chicane`).

### 2. Nghiên cứu Triệt tiêu (Ablation Study) 4 Tầng `v3.0`

Bật/tắt độc lập từng lớp trên nền `MM2M v2.0` (`45s / 900 bước`, `OOB = 0` ở mọi biến thể):

| Quỹ đạo (`lat_slip=0.04, dz=4.0`) | `v2.0` | `+ILC` | `+GainCal` | `+EMA` | `+AntiStic` | **`Full v3.0`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Circle` | `0.221` (`0.72`) | `0.227` (`0.72`) | **`0.206`** (`0.54`) | `0.221` (`0.72`) | `0.221` (`0.72`) | `0.211` (**`0.53`**) |
| `Butterfly` | `0.492` (`1.47`) | **`0.483`** (`1.46`) | `0.508` (`1.54`) | `0.492` (`1.47`) | `0.488` (`1.47`) | `0.490` (`1.49`) |
| `Rounded_Rect` | `0.563` (`2.18`) | `0.596` (`2.29`) | `0.561` (`2.18`) | **`0.543`** (**`1.68`**) | `0.563` (`2.18`) | `0.598` (`2.13`) |
| `Eight` | `0.667` (`2.00`) | `0.654` (`1.91`) | `0.659` (`2.05`) | `0.667` (`1.99`) | `0.667` (`2.00`) | **`0.647`** (`1.95`) |
| `Chicane` | `1.355` (`3.73`) | **`1.305`** (`3.73`) | `1.353` (`3.73`) | `1.355` (`3.73`) | `1.355` (`3.73`) | `1.306` (`3.73`) |
| `Spiral_Stress` | `0.428` (`1.02`) | `0.435` (`1.04`) | **`0.406`** (**`0.98`**) | `0.428` (`1.02`) | `0.428` (`1.02`) | `0.419` (`1.02`) |

Ở bài kiểm tra **Sàn trơn khắc nghiệt (`lat_slip = 0.18, dz = 5.0`)**, `OnlineSteeringGainCalibrator` (`+GainCal` / `Full v3.0`) giảm rõ hiện tượng thiếu lái ở cua gắt (`Eight`: `1.439 -> 1.351 cm`, `Butterfly`: `1.224 -> 1.194 cm`, `Spiral_Stress`: `1.652 -> 1.634 cm`) với `OOB = 0`. Xem chứng minh giải tích đóng của `CBF` và phân tách băng thông tại [`docs/CONTROL_THEORY.md`](docs/CONTROL_THEORY.md).

### Tổng quát hóa Zero-Shot trên 9 Quỹ đạo Lạ (Policy gốc `MM2M`)

Đánh giá tại `v_nom = 0.32 m/s`, `cam_delay_s = 0.04 s`, `max_episode_steps = 350`, `ang_spike_prob = 0.0` (`scripts/eval_unseen_9_trajectories.py`):
- **Trung bình 9 quỹ đạo lạ:** `CTE RMSE = 0.959 cm`, `Mean Max = 2.19 cm`, `Mean WheelRMSE = 9.34 cm/s`
- Tiêu biểu: `Spiral_Smooth = 0.503 cm`, `Slalom_Sin = 1.157 cm`, `Double_Chicane = 1.230 cm (Max 2.21 cm)`, `Lissajous_2x3 = 1.503 cm`

### Kiểm chứng ONNX (`models/tracking_policy.onnx`)

- Đầu vào / Đầu ra: `raw_obs` (`38D` float32, đã gộp thống kê `VecNormalize`) → `residual_action` (`2D` float32)
- Sai số `max |SB3 - ORT|`: **`5.96e-07`**
- Độ trễ CPU đơn bước: **`0.0379 ms/step`** (**`26.4 kHz`**)

## Hướng dẫn Sim-to-Real (Đưa lên Xe Robot Thật)

Repo cung cấp trọn bộ tài liệu phần cứng, firmware và bộ chạy `20 Hz` cho mẫu `Mobile_Robot_1` (`R = 0.034 m`, `L = 0.171 m`, PID bánh xe `50 Hz` + camera `30 Hz`):

- **CAD 3D, BOM & Sơ đồ chân ESP32:** [`hardware/BOM_AND_PINOUT.md`](hardware/BOM_AND_PINOUT.md) và 4 file `.STEP` trong [`hardware/cad/`](hardware/cad/).
- **Firmware ESP32 sẵn sàng nạp:** [`firmware/`](firmware/) (`Master_RF1`, `Master_WiFi`, `Slave_RF`, `Slave_WiFi`) đã tích hợp sẵn `STARTVW`, `ID 8 VwPacket` và watchdog `300 ms` (xem thêm [`firmware_patch/README_PATCH.md`](firmware_patch/README_PATCH.md)).
- **Camera `30 Hz` & Bộ chạy `20 Hz`:** [`deploy/camera_bridge.py`](deploy/camera_bridge.py) (`LensUndistort`, `ArenaHomography`, `AdaptiveKalman6D`) và [`deploy/run_sim2real.py`](deploy/run_sim2real.py) (`--dry-run`, `Serial`, hoặc `UDP`).
- **Hướng dẫn lắp ráp & chạy từng bước:** [`docs/SIM2REAL_GUIDE.md`](docs/SIM2REAL_GUIDE.md) và [`docs/CONTROL_THEORY.md`](docs/CONTROL_THEORY.md).
- **Video kiểm chứng trên xe thật:** [VisionBot Test 1 — Chạy thực tế trên sân (YouTube)](https://www.youtube.com/watch?v=KUKsDp1LQ6E).

```bash
# Kiểm tra toàn bộ chuỗi triển khai 20 Hz offline (--dry-run)
python deploy/run_sim2real.py --dry-run --traj rounded_rect --steps 300

# Chạy trực tiếp trên xe qua USB Serial (COM3) hoặc Wi-Fi UDP
python deploy/run_sim2real.py --transport serial --port COM3 --traj circle --duration 30
```

## Cấu trúc Thư mục

```text
mobile_robot_tracking_rl/
├── .github/workflows/      # CI đa hệ điều hành (lint, hygiene, pytest matrix, ONNX & dry-run smoke)
├── assets/                 # Ảnh GIF demo 2x2 15s phiên bản v3.0
├── configs/                # Cấu hình huấn luyện & tinh chỉnh (train_tracking.yaml)
├── controllers/            # Các bộ điều khiển kinh điển (NMPC, Backstepping, SMC, PID)
├── deploy/                 # Cầu nối camera/AKF 30 Hz & bộ chạy thực tế 20 Hz (run_sim2real.py)
├── docs/                   # Hướng dẫn Sim-to-Real & cơ sở lý thuyết điều khiển / CBF
├── envs/                   # Môi trường Gym, AKF, bộ sinh quỹ đạo
├── firmware/               # Code ESP32 sẵn sàng nạp (Master/Slave RF & Wi-Fi đã vá STARTVW)
├── firmware_patch/         # Các file diff và tài liệu giao thức STARTVW
├── hardware/               # File CAD 3D (.STEP), BOM linh kiện & sơ đồ chân ESP32
├── models/                 # Physics core, 4-layer enhancer, ONNX controller, tracking_policy.onnx
├── scripts/                # Script train, benchmark NMPC/ablation, xuất ONNX, render video/GIF
├── tests/                  # Bộ kiểm thử pytest (env, CBF, 4-layer, Sim-to-Real dry-run, ONNX parity)
├── Dockerfile              # Môi trường Docker đồng nhất cho kiểm thử & dry-run
├── CITATION.cff            # Thông tin trích dẫn chuẩn
├── pyproject.toml          # Cấu hình gói & pytest
└── requirements.txt        # Thư viện Python cần thiết
```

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

# Hoặc chạy kiểm thử trong Docker
docker build -t mobile-robot-tracking-rl . && docker run --rm mobile-robot-tracking-rl
```

## Giấy phép

Phát hành theo [MIT License](LICENSE).
