/*
 * Master_RF.ino
 * ESP32 master: cầu nối Serial(115200) <-> MATLAB, và nRF24L01 <-> Slave.
 * Master chỉ chuyển tiếp lệnh/dữ liệu, không tự xử lý điều khiển.
 * RF frame IDs: 1=Cmd 2=Traj 3=PidL 4=PidR 5=Paint 6=Feed(RX) 7=Cam 8=Vw
 */
#include <SPI.h>
#include <nRF24L01.h>
#include <RF24.h>
#include <Preferences.h>

#define PIN_CE  4   // Chân CE của module nRF24L01
#define PIN_CSN 5   // Chân CSN (chip select) của module nRF24L01

// Các gói tin trao đổi qua sóng RF, đồng bộ cấu trúc với Slave_RF.ino
// NHÓM 1: THỜI GIAN THỰC & ĐỘ TRỄ CAO (Giữ riêng biệt, payload nhỏ nhất)
struct CmdPacket   { bool stop, startCircle, startEight, startPaint, endPaint, useCam, camStarted; uint8_t ctrlType; }; // ID 1: Lệnh trạng thái/khẩn cấp
struct __attribute__((packed)) CamWire { int16_t x, y, phi; };       // ID 7: x,y [0.01 cm], phi [1e-4 rad] (6 byte, trước 12)
struct __attribute__((packed)) PaintWire { int16_t x, y; };          // ID 5: điểm vẽ [0.01 cm] (4 byte, trước 16)
struct __attribute__((packed)) VwPacket  { float v, w; };            // ID 8: setpoint PC (cm/s, rad/s)
// ID 6: Phản hồi từ Slave lên Master (50Hz), nén đúng 30 byte bộ đệm RF
static const int16_t REF_INVALID = INT16_MIN;
struct __attribute__((packed)) FeedPacket {
    int16_t  vRight, vLeft, vRightRef, vLeftRef;   // 0.01 cm/s
    int16_t  x, y;                                 // 0.01 cm
    int16_t  phi;                                  // 1e-4 rad
    int16_t  xRef, yRef, thRef;                    // 0.01 cm, 0.01 cm, 1e-4 rad (REF_INVALID = không có)
    uint32_t tSlaveMs;                             // millis() phía Slave lúc lấy mẫu
    int16_t  vCmd, wCmd;                           // 0.01 cm/s, 1e-3 rad/s
    uint8_t  flags;                                // bit0 refValid | bit1 useCam | bit2 aligning | bit3-4 ctrlType
    uint8_t  ramp_x200;                            // ramp x200
};

// NHÓM 2: CẤU HÌNH THAM SỐ TĨNH (Gộp tinh gọn, chỉ gửi khi bấm Update)
// ID 2: Gộp Quỹ đạo (r, a, b, v) + Hệ số bám ngoài (Kx, Ky, Ktheta) vào đúng 1 gói 28 byte!
struct __attribute__((packed)) TrajGainPacket {
    float r, a, b, vel;   // Quỹ đạo: bán kính, a, b số 8, vận tốc dài (16 byte)
    float kx, ky, kth;    // Hệ số bám ngoài: Kx, Ky, Ktheta (12 byte)
};
// ID 3: Gộp PID cả 2 động cơ (trái + phải) vào đúng 1 gói 17 byte (độ phân giải 0.001)!
struct __attribute__((packed)) DualPidPacket {
    uint16_t kpL_x100, kiL_x100, kdL_x1000, nL_x100; // PID bánh trái (8 byte)
    uint16_t kpR_x100, kiR_x100, kdR_x1000, nR_x100; // PID bánh phải (8 byte)
    uint8_t  flags;                                  // bit 0: apply, bit 1: saveFlash (1 byte)
};

// Tham số PID thích nghi (float nội bộ trên Master)
struct AdaptCfg { float bx, bth, ki0, alpha; };
// ID 2 trên sóng: cấu hình tĩnh gộp 22 byte (quỹ đạo + gain bám ngoài + PID thích nghi), thay ID2(28)+ID9(16)
struct __attribute__((packed)) CfgPacket {
    uint16_t r_x100, a_x100, b_x100, vel_x100;
    uint16_t kx_x1000, ky_x10000, kth_x1000;
    uint16_t adBx_x1000, adBth_x1000, adKi_x10000, adAlpha_x1000;
};

struct RfFrame     { uint8_t id; uint8_t data[30]; };                // Khung RF chung, id xác định kiểu gói tin

// Kiểm tra kích thước mỗi gói tin không vượt quá bộ đệm 30 byte của RfFrame
static_assert(sizeof(CmdPacket)      <= 30, "CmdPacket overflows");
static_assert(sizeof(TrajGainPacket) <= 30, "TrajGainPacket overflows");
static_assert(sizeof(DualPidPacket)  <= 30, "DualPidPacket overflows");
static_assert(sizeof(PaintWire)      <= 30, "PaintWire overflows");
static_assert(sizeof(FeedPacket)     == 30, "FeedPacket size must be 30 bytes");
static_assert(sizeof(CamWire)        <= 30, "CamWire overflows");
static_assert(sizeof(CfgPacket)      <= 30, "CfgPacket overflows");
static_assert(sizeof(VwPacket)       <= 30, "VwPacket overflows");

static const byte     ADDR_TX[6]        = "NODE1";  // Địa chỉ ống ghi (Master -> Slave)
static const byte     ADDR_RX[6]        = "NODE2";  // Địa chỉ ống đọc (Slave -> Master)
static const uint32_t RELOAD_TIMEOUT_MS = 2000;     // Thời gian chờ tối đa khi đồng bộ lại thông số với MATLAB

RF24        gRF(PIN_CE, PIN_CSN); // Đối tượng điều khiển module RF24
Preferences gPrefs;               // Bộ nhớ flash lưu thông số lâu dài (NVS)
RfFrame     gFrame;               // Bộ đệm dùng chung để gửi/nhận khung RF

// Trạng thái hiện tại của hệ thống, được cập nhật từ lệnh Serial và gửi qua RF
CmdPacket      gCmd      = {};
TrajGainPacket gTrajGain = {30.0f, 30.0f, 30.0f, 10.0f, 0.648f, 0.0101f, 1.024f};
DualPidPacket  gDualPid  = {
    (uint16_t)(21.091f * 100), (uint16_t)(43.548f * 100), (uint16_t)(2.160f * 1000), (uint16_t)(26.788f * 100),
    (uint16_t)(16.822f * 100), (uint16_t)(42.609f * 100), (uint16_t)(1.360f * 1000), (uint16_t)(26.788f * 100),
    0
};
AdaptCfg       gAdapt    = {0.720f, 0.100f, 0.048f, 2.50f};
FeedPacket     gFeed     = {};

float gLastCamX = 0, gLastCamY = 0, gLastCamPhi = 0; // Lưu tư thế camera lần trước để lọc gói trùng lặp
static bool gExtVwMode = false;
static bool gListening = false;

// Đóng khung RF: gán id, sao chép dữ liệu vào bộ đệm, chuyển sang chế độ ghi và gửi
static bool sendRF(uint8_t id, const void* src, size_t sz) {
    gFrame.id = id;
    memcpy(gFrame.data, src, sz);
    gRF.stopListening();
    gListening = false;
    return gRF.write(&gFrame, sizeof(gFrame));
}

// Tách giá trị số thực từ chuỗi dạng "key:value" trong câu lệnh Serial (linh hoạt với dấu phẩy, khoảng trắng)
static float parseField(const String& s, const char* key) {
    String k = String(key);
    if (k.startsWith(",")) k = k.substring(1);
    int idx = -1;
    int pos = s.indexOf("," + k);
    if (pos >= 0) {
        idx = pos + 1;
    } else if (s.startsWith(k)) {
        idx = 0;
    } else {
        idx = s.indexOf(k);
    }
    if (idx < 0) return 0.0f;
    int start = idx + k.length();
    int end   = s.indexOf(',', start);
    String val = (end < 0) ? s.substring(start) : s.substring(start, end);
    val.trim();
    return val.toFloat();
}

static uint16_t u16q(float v, float k) {
    long q = lroundf(v * k);
    return (uint16_t)constrain(q, 0L, 65535L);
}
// Đóng gói cấu hình tĩnh (quỹ đạo + gain + PID thích nghi) thành MỘT gói RF ID 2
static void sendCfg() {
    CfgPacket c;
    c.r_x100 = u16q(gTrajGain.r, 100);     c.a_x100 = u16q(gTrajGain.a, 100);
    c.b_x100 = u16q(gTrajGain.b, 100);     c.vel_x100 = u16q(gTrajGain.vel, 100);
    c.kx_x1000 = u16q(gTrajGain.kx, 1000); c.ky_x10000 = u16q(gTrajGain.ky, 10000); c.kth_x1000 = u16q(gTrajGain.kth, 1000);
    c.adBx_x1000 = u16q(gAdapt.bx, 1000);  c.adBth_x1000 = u16q(gAdapt.bth, 1000);
    c.adKi_x10000 = u16q(gAdapt.ki0, 10000); c.adAlpha_x1000 = u16q(gAdapt.alpha, 1000);
    sendRF(2, &c, sizeof(c));
}

// Lưu thông số quỹ đạo, hệ số bám ngoài và PID động cơ vào flash
static void saveParams() {
    gPrefs.begin("cfg", false);
    gPrefs.putFloat("r",   gTrajGain.r);   gPrefs.putFloat("a",   gTrajGain.a);
    gPrefs.putFloat("b",   gTrajGain.b);   gPrefs.putFloat("v",   gTrajGain.vel);
    gPrefs.putFloat("kx",  gTrajGain.kx);  gPrefs.putFloat("ky",  gTrajGain.ky);
    gPrefs.putFloat("kth", gTrajGain.kth);
    gPrefs.putUShort("kpL", gDualPid.kpL_x100);  gPrefs.putUShort("kiL", gDualPid.kiL_x100);
    gPrefs.putUShort("kdL", gDualPid.kdL_x1000); gPrefs.putUShort("nL",  gDualPid.nL_x100);
    gPrefs.putUShort("kpR", gDualPid.kpR_x100);  gPrefs.putUShort("kiR", gDualPid.kiR_x100);
    gPrefs.putUShort("kdR", gDualPid.kdR_x1000); gPrefs.putUShort("nR",  gDualPid.nR_x100);
    gPrefs.end();
}

// Đọc lại thông số đã lưu từ bộ nhớ flash khi khởi động
static void loadParams() {
    gPrefs.begin("cfg", true);
    gTrajGain.r   = gPrefs.getFloat("r",   30.0f);
    gTrajGain.a   = gPrefs.getFloat("a",   30.0f);
    gTrajGain.b   = gPrefs.getFloat("b",   30.0f);
    gTrajGain.vel = gPrefs.getFloat("v",   10.0f);
    gTrajGain.kx  = gPrefs.getFloat("kx",  0.648f);
    gTrajGain.ky  = gPrefs.getFloat("ky",  0.0101f);
    gTrajGain.kth = gPrefs.getFloat("kth", 1.024f);
    gDualPid.kpL_x100  = gPrefs.getUShort("kpL", (uint16_t)(21.091f * 100));
    gDualPid.kiL_x100  = gPrefs.getUShort("kiL", (uint16_t)(43.548f * 100));
    gDualPid.kdL_x1000 = gPrefs.getUShort("kdL", (uint16_t)(2.160f * 1000));
    gDualPid.nL_x100   = gPrefs.getUShort("nL",  (uint16_t)(26.788f * 100));
    gDualPid.kpR_x100  = gPrefs.getUShort("kpR", (uint16_t)(16.822f * 100));
    gDualPid.kiR_x100  = gPrefs.getUShort("kiR", (uint16_t)(42.609f * 100));
    gDualPid.kdR_x1000 = gPrefs.getUShort("kdR", (uint16_t)(1.360f * 1000));
    gDualPid.nR_x100   = gPrefs.getUShort("nR",  (uint16_t)(26.788f * 100));
    gDualPid.flags     = 0;
    gPrefs.end();
}

// Xử lý các lệnh trạng thái dạng text từ MATLAB (STOP, STARTCIRCLE, CAMERA, CTRL:1,...)
static void handleCmd(const String& cmd) {
    if (cmd == "STARTCIRCLE") {
        gCmd.stop = false; gCmd.startCircle = true; gCmd.startEight = false; gCmd.startPaint = false;
        for (int i = 0; i < 4; i++) { sendRF(1, &gCmd, sizeof(gCmd)); delay(6); }
        return;
    }
    else if (cmd == "STARTEIGHT") {
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = true; gCmd.startPaint = false;
        for (int i = 0; i < 4; i++) { sendRF(1, &gCmd, sizeof(gCmd)); delay(6); }
        return;
    }
    else if (cmd == "STARTPAINT") {
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = false; gCmd.startPaint = true;
        for (int i = 0; i < 4; i++) { sendRF(1, &gCmd, sizeof(gCmd)); delay(6); }
        return;
    }
    else if (cmd == "PAINT")       { gCmd.endPaint = true;  gCmd.stop = false; gCmd.startPaint = false; }    // Vào chế độ thu thập điểm vẽ
    else if (cmd == "ENDPAINT")    { gCmd.endPaint = false; }                                                 // Kết thúc thu thập điểm vẽ
    else if (cmd == "STARTVW") {
        gExtVwMode = true;
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = false; gCmd.startPaint = false;
        for (int i = 0; i < 3; i++) { sendRF(1, &gCmd, sizeof(gCmd)); delay(3); }
        return;
    }
    else if (cmd == "STOP") {
        gExtVwMode = false;
        gCmd = {true, false, false, false, false, gCmd.useCam, false, gCmd.ctrlType}; // Dung toan bo chuyen dong, camStarted = false
        gLastCamX = NAN; gLastCamY = NAN; gLastCamPhi = NAN; // Xoa cache tu the camera
        for (int i = 0; i < 5; i++) { sendRF(1, &gCmd, sizeof(gCmd)); delay(3); }
        return;
    }
    else if (cmd == "ENCODER")  { gCmd.useCam = false; gCmd.camStarted = false; } // Chuyển sang chế độ dùng encoder
    else if (cmd == "CAMERA")   { gCmd.useCam = true;  gCmd.camStarted = true; }  // Chuyển sang chế độ dùng camera
    else if (cmd == "STARTCAM") { gCmd.camStarted = true; }                       // Báo Slave là camera đã sẵn sàng dữ liệu
    else if (cmd.startsWith("CTRL:")) {
        gCmd.ctrlType = (uint8_t)cmd.substring(5).toInt();
        if (gCmd.ctrlType < 1 || gCmd.ctrlType > 4) gCmd.ctrlType = 1;
    }
    else return;
    sendRF(1, &gCmd, sizeof(gCmd));
}

// Phân tích chuỗi cập nhật thông số quỹ đạo + PID và gửi xuống Slave (chỉ đúng 2 gói RF ID 2 và ID 3)
static void handleParamUpdate(const String& s) {
    if (s.indexOf("r:") < 0 || s.indexOf(",v:") < 0) return;
    gTrajGain.r   = parseField(s, "r:");
    gTrajGain.a   = parseField(s, ",a:");
    gTrajGain.b   = parseField(s, ",b:");
    gTrajGain.vel = parseField(s, ",v:");
    float kpL = parseField(s, ",pL:"); float kiL = parseField(s, ",iL:");
    float kdL = parseField(s, ",dL:"); float nL  = parseField(s, ",nL:");
    float kpR = parseField(s, ",pR:"); float kiR = parseField(s, ",iR:");
    float kdR = parseField(s, ",dR:"); float nR  = parseField(s, ",nR:");
    gDualPid.kpL_x100  = (uint16_t)roundf(kpL * 100.0f);
    gDualPid.kiL_x100  = (uint16_t)roundf(kiL * 100.0f);
    gDualPid.kdL_x1000 = (uint16_t)roundf(kdL * 1000.0f);
    gDualPid.nL_x100   = (uint16_t)roundf(nL * 100.0f);
    gDualPid.kpR_x100  = (uint16_t)roundf(kpR * 100.0f);
    gDualPid.kiR_x100  = (uint16_t)roundf(kiR * 100.0f);
    gDualPid.kdR_x1000 = (uint16_t)roundf(kdR * 1000.0f);
    gDualPid.nR_x100   = (uint16_t)roundf(nR * 100.0f);
    gDualPid.flags     = 0x01; // bit 0 = apply
    sendCfg(); delay(5);
    sendRF(3, &gDualPid,  sizeof(gDualPid));
}

// Phân tích và chuyển tiếp thông số bám quỹ đạo ngoài (Kx, Ky, Ktheta) vào gói TrajGain (ID 2)
static void handleGainUpdate(const String& raw) {
    // MATLAB gửi "GAIN:kx=..,ky=..,kth=.." (dấu '=') nhưng parseField tìm "kx:" -> trước đây KHÔNG cập nhật được hệ số nào.
    String s = raw; s.replace("=", ":");
    if (s.indexOf("kx:") < 0 && s.indexOf("GAIN:") < 0) return;
    if (s.indexOf("kx:") >= 0)  gTrajGain.kx  = parseField(s, "kx:");
    if (s.indexOf("ky:") >= 0)  gTrajGain.ky  = parseField(s, "ky:");
    if (s.indexOf("kth:") >= 0) gTrajGain.kth = parseField(s, "kth:");
    sendCfg();
}

// "ADAPT:bx=..,bth=..,ki=..,al=.." -> gói RF ID 9 (gửi 2 lần vì chỉ gửi một lần mỗi Start)
static void handleAdaptUpdate(const String& raw) {
    String s = raw; s.replace("=", ":");
    if (s.indexOf("bx:") >= 0)  gAdapt.bx    = parseField(s, "bx:");
    if (s.indexOf("bth:") >= 0) gAdapt.bth   = parseField(s, "bth:");
    if (s.indexOf("ki:") >= 0)  gAdapt.ki0   = parseField(s, "ki:");
    if (s.indexOf("al:") >= 0)  gAdapt.alpha = parseField(s, "al:");
    for (int i = 0; i < 2; i++) { sendCfg(); delay(5); }
}

// Xử lý lệnh UPLOAD (áp dụng ngay) và DONEUP (lưu thông số vào flash)
static void handleUpload(const String& cmd) {
    if (cmd == "UPLOAD") {
        gDualPid.flags = 0x01;
        sendCfg(); delay(5);
        sendRF(3, &gDualPid,  sizeof(gDualPid));
    } else if (cmd == "DONEUP") {
        saveParams();
        gDualPid.flags = 0x03; // bit 0 = apply, bit 1 = saveFlash
        sendCfg(); delay(5);
        sendRF(3, &gDualPid,  sizeof(gDualPid));
    }
}

// Nhận một điểm tọa độ khi người dùng vẽ quỹ đạo tay trên MATLAB và chuyển tiếp xuống Slave
static void handlePaintPoint(const String& s) {
    if (s.indexOf("Xd:") < 0 || s.indexOf("Yd:") < 0) return;
    float px = parseField(s, "Xd:"), py = parseField(s, "Yd:");
    PaintWire pw = { (int16_t)constrain(lroundf(px * 100.0f), -32700L, 32700L), (int16_t)constrain(lroundf(py * 100.0f), -32700L, 32700L) };
    // Mỗi điểm vẽ là duy nhất (không có gói bù) nên thử lại tối đa 4 lần nếu RF không được ACK -> không mất điểm
    for (int i = 0; i < 4; i++) { if (sendRF(5, &pw, sizeof(pw))) break; delay(2); }
}


// Lấy số thực sau khóa key trong chuỗi C (không cấp phát String) -> nhanh hơn parseField trên đường camera 30 Hz
static bool kvFloat(const char* s, const char* key, float& out) {
    const char* p = strstr(s, key);
    if (!p) return false;
    p += strlen(key);
    char* e;
    out = strtof(p, &e);
    return e != p;
}

// Nhận tư thế (x,y,phi) camera dạng "xC:..,yC:..,pC:.." và gửi xuống Slave dạng int16 (6 byte); bỏ gói trùng
static void handleCamPoseFast(const char* l) {
    if (!gCmd.useCam) return;
    float x, y, phi;
    if (!kvFloat(l, "xC:", x) || !kvFloat(l, "yC:", y) || !kvFloat(l, "pC:", phi)) return;
    if (x == gLastCamX && y == gLastCamY && phi == gLastCamPhi) return;
    gLastCamX = x; gLastCamY = y; gLastCamPhi = phi;
    CamWire cw = { (int16_t)constrain(lroundf(x * 100.0f), -32700L, 32700L),
                   (int16_t)constrain(lroundf(y * 100.0f), -32700L, 32700L),
                   (int16_t)constrain(lroundf(phi * 10000.0f), -32700L, 32700L) };
    sendRF(7, &cw, sizeof(cw));
}

// Nhận setpoint vận tốc trực tiếp từ PC/RL: "v:<cm/s>,w:<rad/s>" -> RF ID 8
static void handleVwFast(const char* l) {
    if (gCmd.stop || !gExtVwMode) return;
    float v = 0.0f, w = 0.0f;
    if (!kvFloat(l, "v:", v) || !kvFloat(l, "w:", w)) return;
    VwPacket vw;
    vw.v = constrain(v, -50.0f, 50.0f);
    vw.w = constrain(w, -3.0f, 3.0f);
    sendRF(8, &vw, sizeof(vw));
}

// Vòng lặp đồng bộ lại thông số PID/quỹ đạo với MATLAB khi mở lại giao diện (lệnh OPEN)
static void handleReload() {
    uint32_t start = millis();
    while (millis() - start < RELOAD_TIMEOUT_MS) {
        Serial.printf("%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
            gTrajGain.r, gTrajGain.a, gTrajGain.b, gTrajGain.vel,
            gDualPid.kpL_x100 * 0.01f, gDualPid.kiL_x100 * 0.01f, gDualPid.kdL_x1000 * 0.001f, gDualPid.nL_x100 * 0.01f,
            gDualPid.kpR_x100 * 0.01f, gDualPid.kiR_x100 * 0.01f, gDualPid.kdR_x1000 * 0.001f, gDualPid.nR_x100 * 0.01f);
        uint32_t t0 = millis();
        while (!Serial.available() && millis() - t0 < RELOAD_TIMEOUT_MS) { yield(); }
        if (!Serial.available()) return;
        String resp = Serial.readStringUntil('\n');
        resp.trim();
        if (resp == "RELOADED") return;
    }
}

// Khởi tạo Serial, module RF, và đọc lại thông số đã lưu trong flash
void setup() {
    Serial.begin(115200);
    Serial.setTimeout(10); // Chống nghẽn vòng lặp Serial khi có độ trễ truyền thông
    gCmd.stop = true; // Mặc định không chạy khi vừa khởi động
    gCmd.ctrlType = 1; // Mặc định bộ điều khiển 1 (Kanayama)
    gRF.begin();
    gRF.setPALevel(RF24_PA_LOW);
    gRF.setDataRate(RF24_2MBPS);   // PHẢI giống Slave
    gRF.setRetries(2, 5);          // chặn tối đa ~4 ms (mặc định ~22 ms)
    gRF.enableDynamicAck();        // nhận được gói Feed gửi kiểu no-ACK
    gRF.openWritingPipe(ADDR_TX);
    gRF.openReadingPipe(1, ADDR_RX);
    loadParams();
}

// Phân phối một dòng lệnh text (đã bỏ '\r\n')
static void dispatchLine(String line) {
    line.trim();
    if (line.isEmpty()) return;
    if      (line.startsWith("Xd:")) handlePaintPoint(line);  // Điểm vẽ tay
    else if (line.startsWith("v:"))  handleVwFast(line.c_str()); // Forward (v,w) tới Slave (ID 8) khi STARTVW đang bật
    else if (line.startsWith("r:"))  handleParamUpdate(line); // Cập nhật thông số quỹ đạo/PID
    else if (line.startsWith("GAIN:") || line.startsWith("kx:")) handleGainUpdate(line); // Hệ số bám quỹ đạo ngoài
    else if (line.startsWith("ADAPT:")) handleAdaptUpdate(line); // Tham số PID thích nghi
    else if (line == "UPLOAD" || line == "DONEUP") handleUpload(line); // Tải/lưu PID
    else if (line == "OPEN")         handleReload();          // Đồng bộ lại thông số với MATLAB
    else                             handleCmd(line);         // Lệnh trạng thái khác
}

// Đọc Serial KHÔNG chặn (trước đây readStringUntil chờ tới 10 ms khi dòng chưa đủ); đường camera không cấp phát String
static char    gLineBuf[200];
static uint8_t gLineLen = 0;
static void pollSerial() {
    while (Serial.available()) {
        char c = (char)Serial.read();
        if (c == '\n') {
            gLineBuf[gLineLen] = 0;
            if (gLineLen >= 3 && gLineBuf[0] == 'x' && gLineBuf[1] == 'C' && gLineBuf[2] == ':') handleCamPoseFast(gLineBuf);
            else if (gLineLen >= 2 && gLineBuf[0] == 'v' && gLineBuf[1] == ':') handleVwFast(gLineBuf);
            else if (gLineLen > 0) dispatchLine(String(gLineBuf));
            gLineLen = 0;
        } else if (c != '\r') {
            if (gLineLen < sizeof(gLineBuf) - 1) gLineBuf[gLineLen++] = c; else gLineLen = 0; // tràn -> bỏ dòng
        }
    }
}

// Vòng lặp chính: đọc lệnh từ Serial (MATLAB/bridge) và chuyển tiếp phản hồi Feed của Slave qua Serial
void loop() {
    pollSerial();
    if (!gCmd.stop) {
        if (!gListening) {
            gRF.startListening();
            gListening = true;
        }
        while (gRF.available()) {   // rút hết gói đang chờ (trước đây mỗi vòng chỉ lấy 1)
            gRF.read(&gFrame, sizeof(gFrame));
            if (gFrame.id == 6) { // Khung phản hồi (Feed) từ Slave
                memcpy(&gFeed, gFrame.data, sizeof(gFeed));
                char refX[12], refY[12], refT[12];
                if (gFeed.xRef == REF_INVALID || gFeed.yRef == REF_INVALID) { strcpy(refX, "nan"); strcpy(refY, "nan"); }
                else { snprintf(refX, sizeof(refX), "%.2f", gFeed.xRef * 0.01f); snprintf(refY, sizeof(refY), "%.2f", gFeed.yRef * 0.01f); }
                if (gFeed.thRef == REF_INVALID) strcpy(refT, "nan"); else snprintf(refT, sizeof(refT), "%.4f", gFeed.thRef * 1e-4f);
                // Cột: x,y,vR,vL,vRref,vLref,tSlaveMs,phi(rad),xRef,yRef,thRef(rad),vCmd,wCmd,flags   (cột 1-10 giữ nguyên như cũ)
                Serial.printf("%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%lu,%.4f,%s,%s,%s,%.2f,%.3f,%u\n",
                    gFeed.x * 0.01f, gFeed.y * 0.01f, gFeed.vRight * 0.01f, gFeed.vLeft * 0.01f,
                    gFeed.vRightRef * 0.01f, gFeed.vLeftRef * 0.01f,
                    (unsigned long)gFeed.tSlaveMs, gFeed.phi * 1e-4f, refX, refY, refT,
                    gFeed.vCmd * 0.01f, gFeed.wCmd * 0.001f, (unsigned)gFeed.flags);
            }
        }
    }
}
