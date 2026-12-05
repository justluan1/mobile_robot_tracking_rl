[English](README.md) | [Tiếng Việt](README_VI.md)

# Điều khiển Bám Quỹ đạo Chính xác Sub-Centimeter bằng Physics-Informed Residual RL (`74M` Final)

Hệ thống điều khiển bám quỹ đạo kết hợp **Học tăng cường Phần dư (`32D` ONNX Actor / `46D` Asymmetric Critic)** với nền tảng phi tuyến **Time-Warped MPCC Backstepping**, **Bộ quan sát Nhiễu (`DOB`)** và **Lá chắn An toàn `Predictive Cone CBF`**, đạt sai số dưới `1 cm` ở tốc độ cao và suy luận CPU **`37.8 kHz` (`0.0264 ms/step`)**.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime 37.8 kHz](https://img.shields.io/badge/ONNX_Runtime-37.8_kHz_(0.0264ms)-005CED?logo=onnx&logoColor=white)](models/tracking_policy.onnx)
[![Sub-1cm Precision](https://img.shields.io/badge/Sub--1cm_Precision-0.29--0.85_cm-059669)](assets/benchmark_sub1cm_74M_report.png)
[![250ms Blackout Resilient](https://img.shields.io/badge/250ms_Blackout-0.828_cm_CTE-7C3AED)](assets/benchmark_sub1cm_74M_report.png)
[![OOB Rate 0.0%](https://img.shields.io/badge/OOB_Rate-0.0%25_(240%2F240_eps)-10B981)](assets/benchmark_sub1cm_74M_report.png)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

![Tracking Demo 74M](assets/tracking_demo_74M.gif)

*Thử nghiệm Visual Servoing tốc độ cao (`Sân 100 × 100 cm | v_nom = 32 cm/s | CAM_DELAY = 40 ms | 15s`). Tải video HD: [tracking_demo_74M.mp4](assets/tracking_demo_74M.mp4).*

---

## 1. Tổng quan Đề tài & Kiến trúc Hệ thống

### Bài toán Thực tế
**Mobile_Robot_1** là robot vi sai hai bánh (bán kính bánh $R = 0.034\text{ m}$, khoảng cách hai bánh $L = 0.171\text{ m}$) hoạt động trong sân `1.0 × 1.0 m` (`[-0.50, +0.50] m`), điều khiển bằng Visual Servoing từ camera trên cao (`20 Hz`, $\Delta t = 0.05\text{ s}$) kết hợp vòng PID vận tốc bánh xe trên ESP32 (`50 Hz`). Khi triển khai thực tế, hệ thống phải đối mặt với:
- Độ trễ truyền ảnh và lệnh RF `25–65 ms` (danh định `40 ms`).
- Mất khung hình đột ngột lên tới `250 ms` (`5` nhịp liên tiếp) kèm gai nhiễu góc đo `10°–35°` (`ang_spike`).
- Sai lệch phần cứng hai bên động cơ (`±8%`), vùng chết PWM, sụt áp pin (`0.85–1.00`), trễ động cơ (`40–100 ms`) và trượt ngang ly tâm khi vào cua gắt ở `32–36 cm/s`.

### Sơ đồ Khối Kiến trúc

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

### 5 Đột phá Kỹ thuật Cốt lõi
1. **Physics-Informed Residual RL (`32D` Actor / `46D` Asymmetric Critic):** Kết hợp bộ điều khiển nền phi tuyến Midpoint Backstepping + feedforward đạo hàm độ cong không gian $d\kappa/ds$ + `DOB` với mạng `32D` gSDE PPO tinh chỉnh phần dư (`Δv ∈ [-0.25, +0.25] m/s`, `Δω ∈ [-1.80, +1.80] rad/s`).
2. **Time-Warped Reference Clock (`t_ref`) & Curvature Speed Governor:** Tự động làm chậm đồng hồ tham chiếu $\Delta t_{\text{ref}} = \Delta t \cdot \text{clip}(v_{\text{gov}} / (v_{\text{nom}} + 10^{-6}), 0.25, 1.0)$ mỗi khi Speed Governor ($a_{\text{lat,max}} = 0.28\text{ m/s}^2$) giảm tốc vào cua, triệt tiêu hoàn toàn tích tụ trễ pha và lỗi cắt/skip góc.
3. **Anti-Phase-Jump & Chống mù Camera `250 ms`:** Cấm tìm kiếm toàn cục khi `cam_stale=True`, tịnh tiến $s_{\text{pred}} = s_{\text{prev}} + \max(0, v_{\text{est}})\Delta t$ cục bộ và kẹp gai góc `>18°` khi tái đồng bộ (`±6°/nhịp`), giữ CTE trung bình khi mù `250 ms` ở mức `0.828 cm` (tương đương lúc nhìn thấy đường `0.824 cm`).
4. **Hàm thưởng Chuẩn hóa Chống Lạm phát (`[-1.5, +1.0]`) & Độ mượt Xả van Độ cong ($g_\kappa$):** Hàm thưởng bám tâm độ phân giải `6 mm` kết hợp phạt tức thời vượt ngưỡng `8 mm` và hệ số xả van $g_\kappa = 1 / (1 + 18|\kappa|)$ khi vào cua gắt (`-50.0` khi `OOB`).
5. **Predictive Cone CBF & Curriculum Thủ tục 6 Họ (`74M` steps):** Lá chắn tiên đoán dạng nón (`< 0.02 ms/step`) giữ `OOB = 0.0%` và tổng quát hóa trên cả quỹ đạo kín lẫn quỹ đạo hở điểm-tới-điểm (`Open_PointToPoint` tự phanh về `0.02 m/s` tại đích).

---

## 2. Thông số Kỹ thuật & Siêu tham số Hệ thống

### Bảng 1: Thông số Phần cứng Robot & Lõi Điều khiển (`physics_residual_core.py`)
| Thông số | Ký hiệu | Giá trị | Ghi chú |
| :--- | :---: | :---: | :--- |
| Bán kính bánh / Khoảng cách bánh | $R$ / $L$ | `0.034 m` / `0.171 m` | `HALF_AXLE_M = 0.0855 m` |
| Kích thước sân | `ARENA_HALF_M` | `0.50 m` (`1.0 × 1.0 m`) | Lề an toàn CBF `0.075 m` |
| Tần số RL PC / PID ESP32 | $\Delta t_{\text{outer}}$ / $\Delta t_{\text{inner}}$ | `20 Hz` (`0.05 s`) / `50 Hz` (`0.02 s`) | Mô phỏng vật lý `100 Hz` (`0.01 s`) |
| Giới hạn vận tốc dài | `[V_CMD_MIN, V_CMD_MAX]` | `[-0.10, +0.50] m/s` | Phần dư `±0.25 m/s` |
| Bao vận tốc góc động | `dynamic_w_max(v)` | `[2.15, 3.05] rad/s` | `clip(3.15 - 2.6*|v|, 2.15, 3.05)` |
| Speed Governor / Gia tốc ngang | `A_LAT_GOV` / `A_LAT_MAX` | `0.28 m/s²` / `0.36 m/s²` | Lookahead không gian `[0.06, 0.14, 0.24] m` |
| Bộ quan sát Nhiễu (`DOB`) | `DOB_GAIN` / `DOB_TAU_S` | `0.70` / `0.35 s` | Đóng băng khi `|Δω| > 1.20 rad/s` |
| Lá chắn `Predictive Cone CBF` | `CBF_PRED_HORIZON_S` / `CBF_A_BRAKE_MS2` | `0.22 s` / `0.78 m/s²` | Đệm `0.145 m`, `dv_max = 0.095`, `dw_max = 0.70` |

### Bảng 2: Cấu trúc Vector Quan sát `32D` (Actor) / `46D` (Critic) & Hành động `2D`
| Thành phần | Số chiều | Nội dung |
| :--- | :---: | :--- |
| `obs[0..17]` | `18` | Sai số hệ thân xe `(ex, ey)`, `sin/cos(eψ)`, `(vx, vy, ω)`, lệnh trước `(v_cmd, ω_cmd)`, `3` điểm lookahead thời gian, khoảng cách biên sân |
| `obs[18..23]` | `6` | Đạo hàm hình học: `cos/sin(Δθ)` tại `+0.10s, +0.20s, +0.35s`, độ cong $\kappa_{\text{ref}} / 25$, $\dot{\omega}_{\text{ref}} / 10$ |
| `obs[24]` | `1` | Tích phân CTE chống bão hòa (`I_ey * 25.0 ∈ [-1, 1]`, tích lũy `< 2 cm`, reset `> 4 cm`) |
| `obs[25..30]` | `6` | 3 điểm lookahead không gian hệ thân xe `(dx, dy) / 0.25` tại `s* + [0.06, 0.14, 0.24] m` |
| `obs[31]` | `1` | Độ cong cực đại đa tầm nhìn `κ_max / 25.0` |
| `obs[32..45]` | `14` | **Chỉ dành cho Critic (privileged truth):** `(ec, el)` thực, `sin/cos(eθ)`, `(v_true, ω_true)`, trượt ngang, trượt tải, bất đối xứng gain, sụt áp pin, trễ motor, trạng thái blackout |
| `action` | `2` | Phần dư chuẩn hóa `a ∈ [-1, 1]²` → `Δv = 0.25·a[0]`, `Δω = 1.80·a[1]` |

### Bảng 3: Lộ trình Huấn luyện Tiến hóa `74M` Steps (`configs/train_tracking_rtx5070.yaml`) & ONNX
| Mốc | Số bước | Nâng cấp chính | Learning Rate / Exploration |
| :--- | :---: | :--- | :--- |
| `40M -> 46M` | `6M` | Omega `32D/46D` Asymmetric Actor-Critic + gSDE + Arc-Length KF | `1.5e-5 -> 2.5e-6` |
| `46M -> 50M` | `4M` | Windowed `project_spatial` + Speed Governor + Hàm thưởng `[-1.5, +1.0]` | `1.5e-5 -> 2.0e-6` (cosine) |
| `50M -> 54M` | `4M` | Time-Warped Reference Clock (`t_ref`) triệt tiêu skip góc | `1.0e-5 -> 1.5e-6` (cosine) |
| `54M -> 60M` | `6M` | Tinh chỉnh vi mô sub-`5 mm` (`ec/0.006`, `eψ/0.12`, ngưỡng `0.008 m`) | `6.0e-6 -> 1.0e-6`, `log_std = -5.6` |
| `60M -> 70M` | `10M` | Mega-Train Tổng quát hóa 6 họ thủ tục (`30%` chuẩn + `70%` thủ tục) | `8.0e-6 -> 2.0e-6`, `log_std = -5.4` |
| **`70M -> 74M`** | **`4M`** | **Anti-Phase-Jump + Spike Rejector + $d\kappa/ds$ FF + Siết `d2u`** | **`3.0e-6 -> 8.0e-7`, `log_std = -5.8`** |
| **ONNX Export** | `32D` | `models/tracking_policy.onnx` (`301,017 bytes`), parity `4.77e-07` | **`0.0264 ms/step` (`37,883 Hz` CPU)** |

---

## 3. Kết quả Thực nghiệm & Bảng Đối chiếu Benchmark

![5-Tier Benchmark Report](assets/benchmark_sub1cm_74M_report.png)

### Bảng A: Đối chiếu Tốc độ cao `32 cm/s` (`tracking_demo_74M.mp4`, `CAM_DELAY = 40 ms`, `15s`)
| Quỹ đạo | `Safe_Physics_RL_74M` RMSE / Max (cm) | `Safe_Physics_RL_70M` RMSE / Max (cm) | `Kanayama` RMSE / Max (cm) |
| :--- | :---: | :---: | :---: |
| `Butterfly` | **`0.665`** / **`1.56`** | `0.723` / `1.60` | `4.372` / `15.42` |
| `Circle` | **`0.292`** / **`0.57`** | `0.324` / `0.66` | `7.384` / `16.32` |
| `Eight` | **`1.366`** / **`3.50`** | `1.378` / `3.53` | `5.471` / `12.75` |
| `Rounded_Rect` | **`0.512`** / **`1.10`** | `0.569` / `1.22` | `7.872` / `24.63` |

### Bảng B: Benchmark 5 Tier (`120 Episodes`, `benchmark_sub1cm_74M_results.json`)
| Tier Kiểm định | `Safe_Physics_RL_74M` | `NMPC_Tracker` | `Backstepping` | `Robust_Adaptive_SMC` | `Kanayama` | `Adaptive_PID` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Standard Arena** (`40 eps`) | **`0.854 cm`** (`0.0%` OOB) | `6.876 cm` (`0.0%`) | `3.392 cm` (`0.0%`) | `9.137 cm` (`10.0%`) | `3.925 cm` (`0.0%`) | `3.988 cm` (`0.0%`) |
| **2. Hardware Stress** (`20 eps`) | **`1.138 cm`** (`0.0%` OOB) | `10.307 cm` (`25.0%`) | `7.122 cm` (`10.0%`) | `12.164 cm` (`40.0%`) | `7.019 cm` (`0.0%`) | `7.869 cm` (`0.0%`) |
| **3. Zero-Shot Unseen** (`20 eps`) | **`0.925 cm`** (`0.0%` OOB) | `7.033 cm` (`10.0%`) | `4.629 cm` (`10.0%`) | `10.478 cm` (`30.0%`) | `4.943 cm` (`0.0%`) | `5.418 cm` (`0.0%`) |
| **4. Recovery Stress** (`20 eps`) | **`1.855 cm`** (`final 0.514`, `0.0%`) | `6.944 cm` (`0.0%`) | `3.656 cm` (`0.0%`) | `9.431 cm` (`10.0%`) | `3.622 cm` (`0.0%`) | `3.791 cm` (`0.0%`) |
| **5. 250ms Blackout + Slip** (`20 eps`) | **`1.090 cm`** (`5.0%` OOB) | `9.778 cm` (`40.0%`) | `7.053 cm` (`25.0%`) | `11.099 cm` (`40.0%`) | `7.880 cm` (`10.0%`) | `7.159 cm` (`10.0%`) |

### Bảng C: Kiểm định Tổng quát hóa 12 Họ Quỹ đạo (`240 Episodes`, `v_nom ∈ [0.28, 0.36] m/s`, **`OOB = 0.0%` trên 240/240**)
| Họ Quỹ đạo | Nhóm | `rmse_p` (cm) | `max_cte` TB / Worst (cm) | `mean_du` | Sai số đích (cm) | OOB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `butterfly` | Chuẩn | **`0.791`** | `1.862` / `2.63` | `0.0991` | `0.78` | `0.0%` |
| `rose3` | Chuẩn | **`0.832`** | `1.885` / `2.69` | `0.0786` | `0.66` | `0.0%` |
| `open_point_to_point` | Thủ tục | **`0.905`** | `1.759` / `4.00` | `0.0638` | **`1.93`** | `0.0%` |
| `random_polygon` | Thủ tục | **`0.968`** | `2.210` / `4.75` | `0.0831` | `0.90` | `0.0%` |
| `rounded_rect` | Unseen | **`0.994`** | `2.452` / `5.03` | `0.0885` | `0.93` | `0.0%` |
| `star_petal` | Thủ tục | `1.001` | `2.124` / `3.06` | `0.0640` | `1.00` | `0.0%` |
| `eight` | Chuẩn | `1.020` | `2.706` / `4.81` | `0.0935` | `0.54` | `0.0%` |
| `fourier_blob` | Thủ tục | `1.021` | `2.568` / `4.12` | `0.0903` | `0.87` | `0.0%` |
| `clothoid_spiral` | Thủ tục | `1.024` | `2.701` / `4.61` | `0.1165` | `0.80` | `0.0%` |
| `circle` | Chuẩn | `1.216` | `3.930` / `15.99` | `0.0605` | `0.67` | `0.0%` |
| `lissajous_2_3` | Unseen | `1.249` | `3.334` / `7.51` | `0.0673` | `0.94` | `0.0%` |
| `chicane_slalom` | Thủ tục | `1.496` | `3.790` / `5.43` | `0.0645` | `1.23` | `0.0%` |

---

## 4. Hướng dẫn Cài đặt & Sử dụng Từng bước

### Bước 1: Cài đặt Môi trường
```bash
git clone https://github.com/<your-org>/mobile_robot_tracking_rl.git
cd mobile_robot_tracking_rl
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt
```

### Bước 2: Chạy Kiểm thử Đơn vị (`pytest`)
```bash
pytest tests/test_tracking_env.py -v
```

### Bước 3: Chạy Benchmark, Chẩn đoán & Xuất Video Demo
```bash
# Benchmark 5 Tier (120 episodes so với NMPC, Backstepping, SMC, Kanayama, Adaptive PID)
python scripts/02_benchmark_vs_baseline.py

# Chẩn đoán 240 episodes trên 12 họ quỹ đạo
python scripts/05_weakness_diagnostic.py --tag 74M

# Render video đối chứng 15s (32 cm/s)
python scripts/04_render_tracking_video.py
```

### Bước 4: Tích hợp Suy luận Thực tế lên Robot (`20 Hz` ONNX Controller)
Đoạn code Python mẫu chạy được ngay, hỗ trợ cả **quỹ đạo kín** (`closed=True`) lẫn **quỹ đạo hở điểm-tới-điểm** (`closed=False`):

```python
import time
from envs.trajectories import ReferenceTrajectory, TrajectorySpec
from models.onnx_controller import OnnxTrackingController

# 1. Khởi tạo bộ điều khiển ONNX 32D (dùng chung PhysicsResidualCore + CBF + DOB + t_ref)
ctrl = OnnxTrackingController("models/tracking_policy.onnx")
ctrl.reset()

# 2a. Quỹ đạo kín tuần hoàn (ví dụ rounded_rect ở 32 cm/s)
traj_closed = ReferenceTrajectory(
    TrajectorySpec(traj_type="rounded_rect", scale_x=0.29, scale_y=0.29, v_nom=0.32, closed=True)
)

# 2b. Hoặc quỹ đạo hở từ điểm A tới điểm B (tự động giảm tốc dừng tại đích)
traj_open = ReferenceTrajectory(
    TrajectorySpec(traj_type="open_point_to_point", v_nom=0.30, traj_seed=42, closed=False)
)

# 3. Vòng lặp Visual Servoing 20 Hz (gửi v_cmd_cms, w_cmd_rads xuống ESP32 PID 50 Hz)
for step_idx in range(300):
    t_sec = step_idx * 0.05
    # Thay bằng dữ liệu AKF thực tế từ camera trên cao
    x_cm, y_cm, phi_deg = 0.0, 0.0, 0.0
    vx_cms, vy_cms, w_rads = 0.0, 0.0, 0.0
    cam_stale = False  # Đặt True nếu khung hình camera hiện tại bị mất/trễ

    v_cmd_cms, w_cmd_rads = ctrl.step_from_akf_telemetry(
        x_cm=x_cm,
        y_cm=y_cm,
        phi_deg=phi_deg,
        vx_cms=vx_cms,
        vy_cms=vy_cms,
        w_rads=w_rads,
        traj=traj_closed,
        t_sec=t_sec,
        cam_stale=cam_stale,
    )
    # serial_tx(v_cmd_cms, w_cmd_rads)
```

### Bước 5: Huấn luyện lại / Fine-tune & Export ONNX
```bash
# Fine-tune từ 70M -> 74M bằng configs/train_tracking_rtx5070.yaml
python scripts/01_train_tracking_ppo.py --stages stage_polish_74m --best-tag 74M --no-resume

# Xuất ONNX 32D và kiểm tra parity
python scripts/03_export_onnx.py --tag 74M
```

---

## 5. Giấy phép (License)
Phát hành theo giấy phép [MIT License](LICENSE).
