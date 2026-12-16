# Sim-to-Real Bring-Up Guide (`Mobile_Robot_1` / `v3.0`)

This 5-step guide walks you from building the hardware chassis to running closed-loop `20 Hz` ONNX tracking (`v3.0`) on the real `1.0 × 1.0 m` arena.

---

## Step 1 — Assemble Hardware & Wiring
1. Fabricate or 3D-print the chassis using the `.STEP` CAD files in [`hardware/cad/`](../hardware/cad/).
2. Verify the physical dimensions match [`hardware/BOM_AND_PINOUT.md`](../hardware/BOM_AND_PINOUT.md):
   - Wheel radius `R = 0.034 m` (`68 mm` tire)
   - Axle track `L = 0.171 m`
   - `30:1` geared DC motors with `11 PPR × 4` quadrature encoders (`1320 counts/rev`)
3. Wire both ESP32 boards (or single `Slave_WiFi` if running UDP) according to the GPIO pinout table.

---

## Step 2 — Flash Patched ESP32 Firmware & Bench-Test
Ready-to-compile Arduino sketches (with `STARTVW`, `ID 8 VwPacket`, and `VW_WATCHDOG_MS = 300` already integrated) are provided in [`firmware/`](../firmware/):
- **nRF24L01+ RF link:** Flash [`Master_RF1.ino`](../firmware/Master_RF1/Master_RF1.ino) to the PC-side ESP32 and [`Slave_RF.ino`](../firmware/Slave_RF/Slave_RF.ino) to the onboard robot ESP32.
- **Wi-Fi UDP link:** Flash [`Slave_WiFi.ino`](../firmware/Slave_WiFi/Slave_WiFi.ino) (and optionally [`Master_WiFi.ino`](../firmware/Master_WiFi/Master_WiFi.ino)).

**Mandatory Bench Test (wheels lifted off the floor):**
1. Open Serial Monitor (`115200 baud`) on the Master ESP32 and send `STARTVW`.
2. Send `v:15.0,w:0.0` at `10–20 Hz` for 2 seconds: confirm both wheels spin **forward** smoothly and stop within `300 ms` when you stop sending (verifying the `VW_WATCHDOG_MS = 300` safety cutoff).
3. Send `v:0.0,w:1.0`: confirm the robot turns **counter-clockwise (CCW)** when viewed from above (`+ω` = right wheel faster than left wheel).
4. Always send `STOP` at the end.

---

## Step 3 — Calibrate Overhead Camera (`30 Hz`) & Arena Coordinates
1. Mount the overhead camera centered above the `1.0 × 1.0 m` arena (`[-0.50, +0.50] m`).
2. Use `LensUndistort` and `ArenaHomography` in [`deploy/camera_bridge.py`](../deploy/camera_bridge.py) to map top-left, top-right, bottom-right, and bottom-left arena corners to `(-50, +50)`, `(+50, +50)`, `(+50, -50)`, and `(-50, -50) cm`.
3. **Verify Coordinate Convention:** Place the robot at `(0, 0)` facing right (`+X` axis):
   - Moving right increases `+x_cm`
   - Moving up in the arena increases `+y_cm`
   - Rotating CCW increases `+phi_deg` from `0°` toward `+90°`

---

## Step 4 — Dry-Run Verification (No Hardware Required)
Before placing the robot on the floor, verify the entire `20 Hz` deployment pipeline offline:

```bash
python deploy/run_sim2real.py --dry-run --traj rounded_rect --steps 300
```

Confirm `OOB=0` and `protocol_ok=True`, and inspect the generated CSV log at `outputs/sim2real_log.csv`.

---

## Step 5 — Closed-Loop Real-World Run & Field Tuning
1. Start your camera detector streaming JSON or CSV pose packets (`{"x_cm": ..., "y_cm": ..., "phi_deg": ..., "quality": 1.0}`) to local UDP port `5006`.
2. Launch the `20 Hz` controller over USB Serial (`COM3` / `/dev/ttyUSB0`) or Wi-Fi UDP:

```bash
# USB Serial (Master_RF1 / Master_WiFi)
python deploy/run_sim2real.py --transport serial --port COM3 --traj circle --duration 30

# Direct Wi-Fi UDP (Slave_WiFi)
python deploy/run_sim2real.py --transport udp --host 192.168.4.1 --traj rounded_rect --duration 30
```

3. **Field Tuning via `ParallelEnhancerConfig` (`models/parallel_enhancer.py`):**
   - **Repeating closed paths** (`Circle`, `Butterfly`, `Rounded_Rect`): Keep all 4 layers enabled (default in `v3.0`); `SpatialILC` trims recurring floor/motor asymmetry over laps 2–3.
   - **Slippery tile / understeer:** `OnlineSteeringGainCalibrator` automatically adapts once yaw mismatch exceeds `12%`.
   - **Revert to pure `v2.0` (`MM2M`):** Pass `--no-enhancer`.
