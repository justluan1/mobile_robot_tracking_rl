# Hardware Specification, BOM & ESP32 Pinout (`Mobile_Robot_1` / `v3.0`)

To achieve plug-and-play Sim-to-Real parity with [`models/tracking_policy.onnx`](../models/tracking_policy.onnx) (`v3.0` — `MM2M + 4-Layer Parallel Enhancer`) without retraining, build the differential-drive chassis and arena to match the physical specifications below.

---

## 1. Mandatory Mechanical & Kinematic Parameters

| Parameter | Value | Tolerance / Notes |
| :--- | :---: | :--- |
| Wheel radius (`R`) | `0.034 m` (`68 mm` diameter) | Rubber wheel tire; matches `WHEEL_R = 3.4f cm` |
| Axle track (`L`) | `0.171 m` (`HALF_AXLE = 0.0855 m`) | Effective contact-to-contact track width |
| Gearbox & Encoder | `30:1` gear ratio, `11 PPR` × `4x` quadrature | `1320 counts/rev` |
| Nominal robot mass | `~1.0 kg` (rated payload `+0.0 .. +0.8 kg`) | Balanced near axle midpoint with front/rear caster |
| Arena size | `1.0 × 1.0 m` (`[-0.50, +0.50] m`) | Flat low-glare floor with dark/bordered boundary |
| Inner / Outer loop rates | `50 Hz` ESP32 PID / `20 Hz` PC RL (`30 Hz` cam) | `V_CMD_MAX = 50 cm/s`, `W_CMD_MAX = 3.0 rad/s` |

---

## 2. 3D CAD Files (`hardware/cad/`)

- [`Floor_fix.STEP`](cad/Floor_fix.STEP) — Main lower chassis baseplate
- [`Mica_fix.STEP`](cad/Mica_fix.STEP) — Upper acrylic/mica deck for electronics & overhead marker mounting
- [`Wall_Fix_part1.STEP`](cad/Wall_Fix_part1.STEP) — Side mounting bracket / spacer (part 1)
- [`Wall_Fix_part2.STEP`](cad/Wall_Fix_part2.STEP) — Side mounting bracket / spacer (part 2)

---

## 3. Bill of Materials (BOM)

| Qty | Component | Specification / Notes |
| :---: | :--- | :--- |
| `2` | ESP32 DevKit (30/38-pin) | `1×` Slave (onboard robot), `1×` Master (PC USB bridge) |
| `2` | DC Geared Motor + Quadrature Encoder | `12V`, `30:1` metal gearbox, `11 PPR` magnetic Hall encoder |
| `2` | Wheels (`68 mm` OD) + `1–2` Caster wheels | Match `R = 0.034 m` |
| `1` | Dual H-Bridge Motor Driver (e.g., L298N / TB6612FNG) | Supports dual PWM + `IN1..IN4` direction pins (`PWM 0..250`) |
| `2` | `nRF24L01+` 2.4 GHz RF Transceiver *(optional if using Wi-Fi UDP)* | `2 Mbps` link (`Master_RF1` ↔ `Slave_RF`); or use `Slave_WiFi` UDP `5005` |
| `1` | `MPU6050` IMU *(optional)* | Connected via I2C (`SDA=21, SCL=22`) |
| `1` | Battery Pack (`3S LiPo` / `12V`) + `5V` Buck Regulator | Powers motor driver (`12V`) and ESP32 (`5V`) cleanly |
| `1` | Overhead USB/IP Camera (`≥ 30 FPS`) | Mounted centered above `1.0 × 1.0 m` arena with dual-marker plate on robot |

---

## 4. ESP32 GPIO Pinout (`Slave_RF` / `Slave_WiFi`)

| Subsystem | Signal | ESP32 GPIO | Notes |
| :--- | :--- | :---: | :--- |
| **Encoder 1 (Right/Motor A)** | `ENC_A1` / `ENC_B1` | `35` / `34` | Input-only pins (external pull-up if open-collector) |
| **Encoder 2 (Left/Motor B)** | `ENC_A2` / `ENC_B2` | `17` / `16` | Quadrature `4x` interrupt decoding |
| **Motor A Driver** | `EN_A` (PWM), `IN1`, `IN2` | `32`, `33`, `25` | `PWM_MAX = 250` (`50 Hz` PID output) |
| **Motor B Driver** | `EN_B` (PWM), `IN3`, `IN4` | `13`, `26`, `27` | `PWM_MAX = 250` (`50 Hz` PID output) |
| **nRF24L01+ (`Slave_RF` & `Master_RF1`)** | `CE`, `CSN` | `4`, `5` | Uses standard ESP32 VSPI (`SCK=18, MISO=19, MOSI=23`) |
| **IMU (`MPU6050`, optional)** | `SDA`, `SCL` | `21`, `22` | I2C bus (`ENC_HEADING_FROM_GYRO = false` by default) |
| **Status Indicators** | `LED`, `BUZZER` | `14`, `12` | Boot/mode & watchdog feedback |

---

## 5. Default 50 Hz Wheel PID Parameters (`Master_RF1.ino` / `Slave_RF.ino`)

These discrete-time filtered PID parameters match the plant modeled in `MobileRobotTrackingEnv`:

| Wheel | `Kp` | `Ki` | `Kd` | Derivative Filter `N` |
| :--- | :---: | :---: | :---: | :---: |
| **Left Wheel** | `21.091` | `43.548` | `2.160` | `26.788` |
| **Right Wheel** | `16.822` | `42.609` | `1.360` | `26.788` |
