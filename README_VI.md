[English](README.md) | [Tiếng Việt](README_VI.md)

# Điều khiển Bám Quỹ đạo Robot Vi sai bằng Physics-Informed Residual RL

Hệ thống điều khiển bám quỹ đạo kết hợp bộ điều khiển vật lý phi tuyến (Midpoint Backstepping, feedforward $d\kappa/ds$, Bộ quan sát nhiễu `DOB`, và lá chắn `Predictive Cone CBF`) với mạng PPO phần dư `32D` ONNX (`46D` asymmetric critic khi huấn luyện).

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-25_passed-059669)](tests/test_tracking_env.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

![Tracking Demo](assets/tracking_demo_74M.gif)

*Mô phỏng 15 giây trong sân `100 × 100 cm` (`v_nom = 32 cm/s`, `CAM_DELAY = 40 ms`).*

---

## 1. Tổng quan & Kiến trúc Hệ thống

### Bài toán Điều khiển
Robot mục tiêu là xe vi sai hai bánh ($R = 0.034\text{ m}$, khoảng cách hai bánh $L = 0.171\text{ m}$) chạy trong sân `1.0 × 1.0 m` (`[-0.50, +0.50] m`). Camera trên cao (`30 Hz`) cấp dữ liệu cho vòng điều khiển ngoài `20 Hz` ($\Delta t = 0.05\text{ s}$) gửi lệnh `(v_cmd, ω_cmd)` xuống PID vận tốc bánh xe `50 Hz` trên ESP32. Bộ điều khiển xử lý các điều kiện thực tế:
- Độ trễ camera và truyền lệnh RF `25–65 ms` (danh định `40 ms`).
- Mất khung hình đột ngột tối đa `250 ms` (`5` nhịp liên tiếp) kèm gai nhiễu góc đo `10°–35°`.
- Bất đối xứng gain động cơ trái/phải (`±8%`), vùng chết PWM, sụt áp pin (`0.85–1.00`), trễ motor (`40–100 ms`) và trượt ngang ly tâm ở các khúc cua `32–36 cm/s`.

### Luồng Tín hiệu

```mermaid
flowchart LR
    CAM["Camera trên cao 30 Hz<br/>(+/-4mm, trễ 40ms, mù 250ms)"] --> AKF["Arc-Length Kalman Filter (AKF)<br/>+ Lọc Gai Góc (±6°/nhịp)"]
    AKF --> PROJ["Chiếu Không gian Cửa sổ<br/>(Anti-Phase-Jump s*)"]
    PROJ --> GOV["Bộ Hãm Tốc Độ Cong Mượt<br/>(a_lat_max = 0.28 m/s²)"]
    GOV --> TREF["Đồng hồ Tham chiếu Co giãn (t_ref)"]
    TREF --> BS["Midpoint Backstepping + DOB<br/>+ Feedforward dκ/ds"]
    AKF --> OBS["Vector Quan sát Actor 32D"]
    PROJ --> OBS
    TREF --> OBS
    OBS --> ONNX["32D PPO Actor (ONNX)<br/>Phần dư (Δv, Δω)"]
    BS --> FUSE["Hòa trộn Lệnh<br/>u_cand = u_base + u_res"]
    ONNX --> FUSE
    FUSE --> CBF["Lá chắn An toàn<br/>Predictive Cone CBF (OOB = 0%)"]
    CBF --> ESP["ESP32 PID 50 Hz<br/>(v_cmd, ω_cmd)"]
```

### Thiết kế Bộ điều khiển
- **Residual RL (`32D` Actor / `46D` Critic):** Midpoint Backstepping bù trễ + feedforward $d\kappa/ds$ + Bộ quan sát nhiễu (`DOB`) tạo lệnh nền, kết hợp với actor `32D` gSDE PPO hiệu chỉnh phần dư (`Δv ∈ [-0.25, +0.25] m/s`, `Δω ∈ [-1.80, +1.80] rad/s`).
- **Đồng hồ Tham chiếu Co giãn (`t_ref`) & Speed Governor:** Khi Speed Governor ($a_{\text{lat,max}} = 0.28\text{ m/s}^2$) giảm tốc trước cua, `t_ref` tự động chậm theo tỷ lệ $\Delta t_{\text{ref}} = \Delta t \cdot \text{clip}(v_{\text{gov}} / (v_{\text{nom}} + 10^{-6}), 0.25, 1.0)$, loại bỏ tích tụ trễ pha và lỗi cắt góc qua nhiều vòng.
- **Anti-Phase-Jump & Xử lý Mù Camera `250 ms`:** Tắt tìm kiếm toàn cục khi `cam_stale=True`, tịnh tiến cục bộ $s_{\text{pred}} = s_{\text{prev}} + \max(0, v_{\text{est}})\Delta t$ và kẹp gai góc `>18°` xuống `±6°/nhịp` khi có ảnh lại, giữ CTE khi mù `250 ms` ở mức `0.828 cm` so với `0.824 cm` lúc bình thường.
- **Hàm thưởng & Độ mượt:** Thang thưởng giới hạn `[-1.5, +1.0]` (`-50.0` khi OOB) với độ nhạy ngang `6 mm`, phạt vượt ngưỡng `8 mm` và hệ số độ mượt phụ thuộc độ cong $g_\kappa = 1 / (1 + 18|\kappa|)$.
- **Predictive Cone CBF & Tập luyện Thủ tục 6 Họ:** Bộ lọc nón `< 0.02 ms/step` chặn va chạm biên sân, huấn luyện trên cả quỹ đạo kín lẫn quỹ đạo hở điểm-tới-điểm (`closed=False`, giảm tốc tuyến tính về `0.02 m/s` trong `18 cm` cuối).

---

## 2. Thông số Kỹ thuật

### Thông số Robot & Lõi Điều khiển (`models/physics_residual_core.py`)
| Thông số | Ký hiệu | Giá trị | Ghi chú |
| :--- | :---: | :---: | :--- |
| Bán kính bánh / Khoảng cách bánh | $R$ / $L$ | `0.034 m` / `0.171 m` | `HALF_AXLE_M = 0.0855 m` |
| Kích thước sân | `ARENA_HALF_M` | `0.50 m` (`1.0 × 1.0 m`) | Lề an toàn CBF `0.075 m` |
| Tần số RL PC / PID ESP32 | $\Delta t_{\text{outer}}$ / $\Delta t_{\text{inner}}$ | `20 Hz` (`0.05 s`) / `50 Hz` (`0.02 s`) | Mô phỏng vật lý `100 Hz` (`0.01 s`) |
| Giới hạn vận tốc dài | `[V_CMD_MIN, V_CMD_MAX]` | `[-0.10, +0.50] m/s` | Phần dư `±0.25 m/s` |
| Bao vận tốc góc động | `dynamic_w_max(v)` | `[2.15, 3.05] rad/s` | `clip(3.15 - 2.6*|v|, 2.15, 3.05)` |
| Speed Governor / Gia tốc ngang | `A_LAT_GOV` / `A_LAT_MAX` | `0.28 m/s²` / `0.36 m/s²` | Lookahead không gian `[0.06, 0.14, 0.24] m` |
| Bộ quan sát nhiễu (`DOB`) | `DOB_GAIN` / `DOB_TAU_S` | `0.70` / `0.35 s` | Đóng băng khi `|Δω| > 1.20 rad/s` |
| Predictive Cone CBF | `CBF_PRED_HORIZON_S` / `CBF_A_BRAKE_MS2` | `0.22 s` / `0.78 m/s²` | Đệm `0.145 m`, `dv_max = 0.095`, `dw_max = 0.70` |

<details>
<summary>Không gian Quan sát &amp; Hành động (32D Actor / 46D Critic) và Lộ trình Huấn luyện</summary>

### Không gian Quan sát & Hành động (`32D` Actor / `46D` Critic)
| Thành phần | Số chiều | Nội dung |
| :--- | :---: | :--- |
| `obs[0..17]` | `18` | Sai số hệ thân xe `(ex, ey)`, `sin/cos(eψ)`, `(vx, vy, ω)`, lệnh trước `(v_cmd, ω_cmd)`, 3 điểm lookahead thời gian, khoảng cách biên sân |
| `obs[18..23]` | `6` | Đạo hàm hình học: `cos/sin(Δθ)` tại `+0.10s, +0.20s, +0.35s`, độ cong $\kappa_{\text{ref}} / 25$, $\dot{\omega}_{\text{ref}} / 10$ |
| `obs[24]` | `1` | Tích phân CTE chống bão hòa (`I_ey * 25.0 ∈ [-1, 1]`, tích lũy `< 2 cm`, reset `> 4 cm`) |
| `obs[25..30]` | `6` | 3 điểm lookahead không gian hệ thân xe `(dx, dy) / 0.25` tại `s* + [0.06, 0.14, 0.24] m` |
| `obs[31]` | `1` | Độ cong cực đại đa tầm nhìn `κ_max / 25.0` |
| `obs[32..45]` | `14` | Trạng thái thực chỉ dành cho Critic: `(ec, el)`, `sin/cos(eθ)`, `(v_true, ω_true)`, trượt ngang, trượt tải, bất đối xứng gain, sụt áp pin, trễ motor, trạng thái blackout |
| `action` | `2` | Phần dư chuẩn hóa `a ∈ [-1, 1]²` → `Δv = 0.25·a[0]`, `Δω = 1.80·a[1]` |

### Lộ trình Huấn luyện (`configs/train_tracking.yaml`) & ONNX Runtime
| Giai đoạn | Số bước | Nội dung chính | Learning Rate |
| :--- | :---: | :--- | :--- |
| `40M -> 46M` | `6M` | `32D/46D` Asymmetric Actor-Critic + gSDE + Arc-Length KF | `1.5e-5 -> 2.5e-6` |
| `46M -> 50M` | `4M` | Windowed `project_spatial` + Speed Governor + hàm thưởng `[-1.5, +1.0]` | `1.5e-5 -> 2.0e-6` (cosine) |
| `50M -> 54M` | `4M` | Time-Warped Reference Clock (`t_ref`) | `1.0e-5 -> 1.5e-6` (cosine) |
| `54M -> 60M` | `6M` | Tinh chỉnh độ nhạy bám tâm (`ec/0.006`, `eψ/0.12`, ngưỡng `0.008 m`) | `6.0e-6 -> 1.0e-6`, `log_std = -5.6` |
| `60M -> 70M` | `10M` | Huấn luyện đa quỹ đạo 6 họ thủ tục (`30%` chuẩn + `70%` thủ tục) | `8.0e-6 -> 2.0e-6`, `log_std = -5.4` |
| `70M -> 74M` | `4M` | Anti-Phase-Jump + Spike Rejector + $d\kappa/ds$ FF + siết `d2u` | `3.0e-6 -> 8.0e-7`, `log_std = -5.8` |
| Xuất ONNX | `32D` | `models/tracking_policy.onnx` (`301,017 bytes`), parity `4.77e-07` | `0.0264 ms/step` (`37,883 Hz` CPU) |

</details>

---

## 3. Kết quả Benchmark

![5-Tier Benchmark Report](assets/benchmark_sub1cm_74M_report.png)

### Thử nghiệm Tốc độ cao `32 cm/s` (`CAM_DELAY = 40 ms`, `15 s`)
| Quỹ đạo | RL Policy (74M) RMSE / Max (cm) | RL Policy (70M) RMSE / Max (cm) | Kanayama RMSE / Max (cm) |
| :--- | :---: | :---: | :---: |
| `Butterfly` | **0.665** / **1.56** | 0.723 / 1.60 | 4.372 / 15.42 |
| `Circle` | **0.292** / **0.57** | 0.324 / 0.66 | 7.384 / 16.32 |
| `Eight` | **1.366** / **3.50** | 1.378 / 3.53 | 5.471 / 12.75 |
| `Rounded_Rect` | **0.512** / **1.10** | 0.569 / 1.22 | 7.872 / 24.63 |

### Benchmark 5 Tier (`120 Episodes`)
| Tier | RL Policy (74M) | NMPC | Backstepping | Adaptive SMC | Kanayama | Adaptive PID |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Standard Arena (`40 eps`) | **0.854 cm** (`0.0%` OOB) | 6.876 cm (`0.0%`) | 3.392 cm (`0.0%`) | 9.137 cm (`10.0%`) | 3.925 cm (`0.0%`) | 3.988 cm (`0.0%`) |
| 2. Hardware Stress (`20 eps`) | **1.138 cm** (`0.0%` OOB) | 10.307 cm (`25.0%`) | 7.122 cm (`10.0%`) | 12.164 cm (`40.0%`) | 7.019 cm (`0.0%`) | 7.869 cm (`0.0%`) |
| 3. Zero-Shot Unseen (`20 eps`) | **0.925 cm** (`0.0%` OOB) | 7.033 cm (`10.0%`) | 4.629 cm (`10.0%`) | 10.478 cm (`30.0%`) | 4.943 cm (`0.0%`) | 5.418 cm (`0.0%`) |
| 4. Recovery Stress (`20 eps`) | **1.855 cm** (`0.514` đích, `0.0%`) | 6.944 cm (`0.0%`) | 3.656 cm (`0.0%`) | 9.431 cm (`10.0%`) | 3.622 cm (`0.0%`) | 3.791 cm (`0.0%`) |
| 5. 250ms Blackout + Slip (`20 eps`) | **1.090 cm** (`5.0%` OOB) | 9.778 cm (`40.0%`) | 7.053 cm (`25.0%`) | 11.099 cm (`40.0%`) | 7.880 cm (`10.0%`) | 7.159 cm (`10.0%`) |

### Chẩn đoán 12 Họ Quỹ đạo (`240 Episodes`, `v_nom ∈ [0.28, 0.36] m/s`, `OOB = 0.0%`)
| Họ Quỹ đạo | Nhóm | `rmse_p` (cm) | `max_cte` TB / Worst (cm) | `mean_du` | Sai số đích (cm) | OOB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `butterfly` | Chuẩn | 0.791 | 1.862 / 2.63 | 0.0991 | 0.78 | 0.0% |
| `rose3` | Chuẩn | 0.832 | 1.885 / 2.69 | 0.0786 | 0.66 | 0.0% |
| `open_point_to_point` | Thủ tục | 0.905 | 1.759 / 4.00 | 0.0638 | 1.93 | 0.0% |
| `random_polygon` | Thủ tục | 0.968 | 2.210 / 4.75 | 0.0831 | 0.90 | 0.0% |
| `rounded_rect` | Unseen | 0.994 | 2.452 / 5.03 | 0.0885 | 0.93 | 0.0% |
| `star_petal` | Thủ tục | 1.001 | 2.124 / 3.06 | 0.0640 | 1.00 | 0.0% |
| `eight` | Chuẩn | 1.020 | 2.706 / 4.81 | 0.0935 | 0.54 | 0.0% |
| `fourier_blob` | Thủ tục | 1.021 | 2.568 / 4.12 | 0.0903 | 0.87 | 0.0% |
| `clothoid_spiral` | Thủ tục | 1.024 | 2.701 / 4.61 | 0.1165 | 0.80 | 0.0% |
| `circle` | Chuẩn | 1.216 | 3.930 / 15.99 | 0.0605 | 0.67 | 0.0% |
| `lissajous_2_3` | Unseen | 1.249 | 3.334 / 7.51 | 0.0673 | 0.94 | 0.0% |
| `chicane_slalom` | Thủ tục | 1.496 | 3.790 / 5.43 | 0.0645 | 1.23 | 0.0% |

---

## 4. Hướng dẫn Sử dụng

### 1. Cài đặt
```bash
git clone https://github.com/justluan1/mobile_robot_tracking_rl.git
cd mobile_robot_tracking_rl
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt
```

### 2. Chạy Kiểm thử
```bash
pytest tests/test_tracking_env.py -v
```

### 3. Chạy Benchmark, Chẩn đoán & Render Video
```bash
# Benchmark 5 tier so với các bộ điều khiển cổ điển
python scripts/02_benchmark_vs_baseline.py

# Chẩn đoán 240 episodes trên 12 họ quỹ đạo
python scripts/05_weakness_diagnostic.py --tag 74M

# Render video đối chứng 15 giây (32 cm/s)
python scripts/04_render_tracking_video.py
```

### 4. Triển khai lên Robot (`20 Hz` ONNX Controller)
```python
from envs.trajectories import ReferenceTrajectory, TrajectorySpec
from models.onnx_controller import OnnxTrackingController

ctrl = OnnxTrackingController("models/tracking_policy.onnx")
ctrl.reset()

# Quỹ đạo kín (dùng closed=False + traj_type="open_point_to_point" cho đường A -> B)
traj = ReferenceTrajectory(
    TrajectorySpec(traj_type="rounded_rect", scale_x=0.29, scale_y=0.29, v_nom=0.32, closed=True)
)

for step_idx in range(300):
    t_sec = step_idx * 0.05
    # Thay bằng dữ liệu AKF thực tế (cm, deg, cm/s, rad/s)
    x_cm, y_cm, phi_deg = 0.0, 0.0, 0.0
    vx_cms, vy_cms, w_rads = 0.0, 0.0, 0.0
    cam_stale = False  # True nếu khung hình camera bị mất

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
    # Gửi (v_cmd_cms, w_cmd_rads) xuống ESP32 PID 50 Hz
```

### 5. Huấn luyện & Xuất ONNX
```bash
# Fine-tune bằng configs/train_tracking.yaml
python scripts/01_train_tracking_ppo.py --stages stage_polish_74m --best-tag 74M --no-resume

# Xuất ONNX 32D và kiểm tra parity SB3 vs ORT
python scripts/03_export_onnx.py --tag 74M
```

---

## 5. Cấu trúc Thư mục

```text
mobile_robot_tracking_rl/
├── assets/                 # Ảnh động GIF, video demo và biểu đồ benchmark
├── configs/                # Cấu hình curriculum huấn luyện (train_tracking.yaml)
├── controllers/            # Các bộ điều khiển cổ điển (NMPC, Backstepping, SMC)
├── envs/                   # Môi trường Gym, bộ sinh quỹ đạo thủ tục 6 họ, AKF
├── firmware_patch/         # Ghi chú/bản vá giao tiếp PID 50 Hz trên ESP32
├── models/                 # Model ONNX, lõi vật lý dùng chung, checkpoints/
├── scripts/                # Train, benchmark, xuất ONNX, render video, chẩn đoán
└── tests/                  # Kiểm thử đơn vị và parity (pytest)
```

---

## 6. Giới hạn Hiện tại

- **Kịch bản mù camera + trượt ngang cực đại:** Tier 5 (`250 ms` blackout + sideslip) vẫn còn `5.0%` OOB (`1/20` episode) khi trượt ngang mạnh trùng với mất khung hình kéo dài, dù bộ chẩn đoán 240 episodes đạt `0.0%` OOB (`240/240`).
- **Đảo chiều chữ S nhanh & chuyển tiếp độ cong:** `chicane_slalom` (`1.496 cm` RMSE) và `clothoid_spiral` (`mean_du = 0.1165`) vẫn là hai họ khó nhất do giới hạn trễ camera `40 ms` và trễ động cơ `40–100 ms`.

---

## 7. Trích dẫn & Giấy phép

Nếu sử dụng mã nguồn này trong nghiên cứu, vui lòng trích dẫn:

```bibtex
@misc{mobile_robot_tracking_rl_2026,
  title  = {Mobile Robot Visual Servoing Tracking RL: Time-Warped MPCC Backstepping with Residual PPO and Predictive Cone CBF},
  author = {Mobile Robot Tracking RL Contributors},
  year   = {2026},
  url    = {https://github.com/<your-org>/mobile_robot_tracking_rl}
}
```

Phát hành theo giấy phép [MIT License](LICENSE).
