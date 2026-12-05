# Firmware Patch Guide — Mở khóa Điều khiển Vận tốc Trực tiếp `(v_cmd, w_cmd)` cho `Mobile_Robot_1`

## 1. Kết quả Kiểm toán Giao thức Hiện tại (`esp/`)

Trong mã nguồn gốc tại `D:\02_Projects\Control_RL\04_References\Mobile_Robot_1\esp\`:
- **Tầng truyền Serial (`Master_RF1.ino` & `Master_WiFi.ino`):**
  - Cổng COM `115200 baud`, kết thúc dòng `\n`.
  - Hỗ trợ `STARTCIRCLE`, `STARTEIGHT`, `STARTPAINT`, `CAMERA`, `ENCODER`, `CTRL:1..4`, `xC:<x>,yC:<y>,pC:<phi>`, `r:...,v:...`, `GAIN:...`, `ADAPT:...`, `Xd:...,Yd:...`, `STOP`.
  - **Nút thắt:** Dòng `v:<v_cms>,w:<w_rads>` đang bị bỏ qua tại `Master_RF1.ino:335` (`else if (line.startsWith("v:")) return;`) và `Master_WiFi.ino:293`.
- **Tầng RF / Wi-Fi (`RfFrame` / `NetFrame` 31 byte: `1 byte id + 30 byte data`):**
  - `ID 1`: `CmdPacket` (`8` bytes)
  - `ID 2`: `CfgPacket` (`22` bytes)
  - `ID 3`: `DualPidPacket` (`17` bytes)
  - `ID 5`: `PaintWire` (`4` bytes)
  - `ID 6`: `FeedPacket` (`30` bytes, Slave → Master @ `50 Hz`)
  - `ID 7`: `CamWire` (`6` bytes: `x_cm * 100`, `y_cm * 100`, `phi_rad * 10000`)
  - **`ID 8`: `VwPacket { float v; float w; }` (`8` bytes)** — Đã được khai báo sẵn ở `Slave_RF.ino:106` (`gVw`, `gVwActive`), nhưng chưa có `case 8` trong `receiveRF()` và chưa có trình xử lý gửi từ Master.
- **Cầu nối Camera (`camera/camera_core.py:1297`):**
  - Chặn chuyển tiếp `v:` khi MATLAB chạy đồng thời (`fwd_parts = [line for line in lines if not (line.startswith("xC:") or line.startswith("v:"))]`). Khi dùng với `python_gui/main.py` (`--no-bridge`), `SerialClient` nắm trực tiếp `COM3`, không đi qua bridge này.

---

## 2. Cơ chế Bản vá Đề xuất (Giữ 100% Tương thích Ngược)

1. **Giữ nguyên chế độ cũ (`STARTCIRCLE`, `STARTEIGHT`, `STARTPAINT`):** Không thay đổi hành vi khi chạy các bộ điều khiển tích hợp sẵn trên ESP32.
2. **Thêm chế độ nhận setpoint `(v_cmd, w_cmd)` từ PC (`20 Hz`):**
   - Gửi lệnh `STARTVW\n` (hoặc `STOP\n` để dừng/hủy) nhằm tránh các gói `v:` cũ làm xe tự chạy sau khi người dùng đã bấm `STOP`.
   - PC (policy ONNX `20 Hz`) gửi chuỗi ASCII mỗi `50 ms`:
     ```text
     v:<v_cm_s>,w:<w_rad_s>\n
     ```
     Ví dụ: `v:28.50,w:-0.850\n` (đơn vị `cm/s` và `rad/s`, khớp 100% với `V_CMD_MAX = 50.0 cm/s`, `W_CMD_MAX = 3.0 rad/s`).
   - Master đóng gói `VwPacket { float v, w; }` vào khung `ID 8` và truyền ngay qua nRF24L01+ (`2 Mbps`) hoặc Wi-Fi UDP (`Port 5005`).
   - Với `Slave_WiFi.ino`, PC có thể gửi trực tiếp `v:...,w:...\n` qua UDP Port `5005` hoặc qua `Master_WiFi`.
3. **Watchdog An toàn `300 ms` (`VW_WATCHDOG_MS = 300`):**
   - Mỗi lần Slave nhận hợp lệ `ID 8` (`VwPacket`), cập nhật `gLastVwMs = millis()`.
   - Trong `loop()`, nếu đang ở chế độ `gVwActive` và `millis() - gLastVwMs > 300`:
     - Lập tức ép `gVw.v = 0.0f; gVw.w = 0.0f; vRightTraj = 0; vLeftTraj = 0; gFilteredV = 0; gFilteredW = 0;` và gọi `motorsStop()`.
     - Đảm bảo xe dừng an toàn ngay cả khi PC treo, đứt kết nối USB hoặc rớt gói RF/Wi-Fi.
4. **Giữ nguyên Tầng dưới `50 Hz` trên ESP32:**
   - Lệnh `(gVw.v, gVw.w)` đi qua `slewRateAndEMA(...)` -> `ivKinematics(..., WHEEL_SPEED_MAX=60.0f)` -> `gRightPid` & `gLeftPid` (`50 Hz` dựa trên encoder) -> PWM (`±250`).

---

## 3. Danh sách File Diff
- [Master_RF1_vw.patch.diff](Master_RF1_vw.patch.diff) — Bản vá cho `esp/Master_RF1/Master_RF1.ino` (cũng áp dụng tương tự cho `Master_WiFi.ino`).
- [Slave_RF_vw.patch.diff](Slave_RF_vw.patch.diff) — Bản vá cho `esp/Slave_RF/Slave_RF.ino`.
- [Slave_WiFi_vw.patch.diff](Slave_WiFi_vw.patch.diff) — Bản vá cho `esp/Slave_WiFi/Slave_WiFi.ino`.

> **Lưu ý:** Không sửa trực tiếp các file trong `D:\02_Projects\Control_RL\04_References\Mobile_Robot_1`. Khi muốn nạp lên ESP32 thật, hãy sao chép thư mục `esp/` ra workspace triển khai và áp dụng các file `.diff` này.
