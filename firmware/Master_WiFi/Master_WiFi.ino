/*
 * Master_WiFi.ino — ESP32 MASTER WI-FI BRIDGE (Serial 115200 <-> UDP <-> Slave ESP32)
 * ==============================================================================
 * Phiên bản Master dùng sóng Wi-Fi UDP thay thế hoàn toàn module nRF24L01.
 * - KHÔNG SỬA ĐỔI GIAO DIỆN PC: MATLAB/Python GUI cắm cổng COM Serial 115200 như cũ.
 * - Master nhận lệnh từ Serial, đóng khung 31 byte NetFrame và bắn UDP sang Slave.
 * - Master nhận gói phản hồi FeedPacket 50Hz từ Slave qua UDP và đẩy lên Serial.
 * - Tự động kết nối Mobile Hotspot: VIEGRAF / abcdefgh
 * - Slave IP mặc định: 192.168.137.34 (và tự động cập nhật nếu Slave gửi tin tới)
 * ==============================================================================
 */

#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_wifi.h>
#include <Preferences.h>

// ============================== CẤU HÌNH WI-FI ==============================
static const char* WIFI_SSID         = "VIEGRAF";
static const char* WIFI_PASS         = "abcdefgh";
static const uint16_t UDP_LOCAL_PORT = 5005;

// IP của Slave (Robot) đã nhận diện được từ Hotspot
static IPAddress gSlaveIp(192, 168, 137, 34);
static uint16_t  gSlavePort = 5005;

WiFiUDP gUdp;

// ============================== CẤU TRÚC GÓI TIN ==============================
struct CmdPacket   { bool stop, startCircle, startEight, startPaint, endPaint, useCam, camStarted; uint8_t ctrlType; };
struct __attribute__((packed)) CamWire { int16_t x, y, phi; };
struct __attribute__((packed)) PaintWire { int16_t x, y; };
struct __attribute__((packed)) VwPacket  { float v, w; };
static bool gExtVwMode = false;

static const int16_t REF_INVALID = INT16_MIN;
struct __attribute__((packed)) FeedPacket {
    int16_t  vRight, vLeft, vRightRef, vLeftRef;
    int16_t  x, y;
    int16_t  phi;
    int16_t  xRef, yRef, thRef;
    uint32_t tSlaveMs;
    int16_t  vCmd, wCmd;
    uint8_t  flags;
    uint8_t  ramp_x200;
};

struct __attribute__((packed)) TrajGainPacket {
    float r, a, b, vel;
    float kx, ky, kth;
};

struct __attribute__((packed)) DualPidPacket {
    uint16_t kpL_x100, kiL_x100, kdL_x1000, nL_x100;
    uint16_t kpR_x100, kiR_x100, kdR_x1000, nR_x100;
    uint8_t  flags;
};

struct AdaptCfg { float bx, bth, ki0, alpha; };
struct __attribute__((packed)) CfgPacket {
    uint16_t r_x100, a_x100, b_x100, vel_x100;
    uint16_t kx_x1000, ky_x10000, kth_x1000;
    uint16_t adBx_x1000, adBth_x1000, adKi_x10000, adAlpha_x1000;
};

struct NetFrame { uint8_t id; uint8_t data[30]; };

static_assert(sizeof(CmdPacket)      <= 30, "CmdPacket overflows");
static_assert(sizeof(TrajGainPacket) <= 30, "TrajGainPacket overflows");
static_assert(sizeof(DualPidPacket)  <= 30, "DualPidPacket overflows");
static_assert(sizeof(PaintWire)      <= 30, "PaintWire overflows");
static_assert(sizeof(FeedPacket)     == 30, "FeedPacket must be 30 bytes");
static_assert(sizeof(CamWire)        <= 30, "CamWire overflows");
static_assert(sizeof(CfgPacket)      <= 30, "CfgPacket overflows");

Preferences gPrefs;
NetFrame    gFrame;

CmdPacket      gCmd      = {};
TrajGainPacket gTrajGain = {30.0f, 30.0f, 30.0f, 10.0f, 0.648f, 0.0101f, 1.024f};
DualPidPacket  gDualPid  = {
    (uint16_t)(21.091f * 100), (uint16_t)(43.548f * 100), (uint16_t)(2.160f * 1000), (uint16_t)(26.788f * 100),
    (uint16_t)(16.822f * 100), (uint16_t)(42.609f * 100), (uint16_t)(1.360f * 1000), (uint16_t)(26.788f * 100),
    0
};
AdaptCfg       gAdapt    = {0.720f, 0.100f, 0.048f, 2.50f};
FeedPacket     gFeed     = {};

float gLastCamX = 0, gLastCamY = 0, gLastCamPhi = 0;

// Gửi khung dữ liệu NetFrame sang Slave qua Wi-Fi UDP
static bool sendNet(uint8_t id, const void* src, size_t sz) {
    gFrame.id = id;
    memcpy(gFrame.data, src, sz);
    gUdp.beginPacket(gSlaveIp, gSlavePort);
    gUdp.write((const uint8_t*)&gFrame, sizeof(gFrame));
    return gUdp.endPacket();
}

static float parseField(const String& s, const char* key) {
    String k = String(key);
    if (k.startsWith(",")) k = k.substring(1);
    int idx = -1, pos = s.indexOf("," + k);
    if (pos >= 0) idx = pos + 1;
    else if (s.startsWith(k)) idx = 0;
    else idx = s.indexOf(k);
    if (idx < 0) return 0.0f;
    int start = idx + k.length(), end = s.indexOf(',', start);
    String val = (end < 0) ? s.substring(start) : s.substring(start, end);
    val.trim(); return val.toFloat();
}

static uint16_t u16q(float v, float k) {
    long q = lroundf(v * k);
    return (uint16_t)constrain(q, 0L, 65535L);
}

static void sendCfg() {
    CfgPacket c;
    c.r_x100 = u16q(gTrajGain.r, 100);     c.a_x100 = u16q(gTrajGain.a, 100);
    c.b_x100 = u16q(gTrajGain.b, 100);     c.vel_x100 = u16q(gTrajGain.vel, 100);
    c.kx_x1000 = u16q(gTrajGain.kx, 1000); c.ky_x10000 = u16q(gTrajGain.ky, 10000); c.kth_x1000 = u16q(gTrajGain.kth, 1000);
    c.adBx_x1000 = u16q(gAdapt.bx, 1000);  c.adBth_x1000 = u16q(gAdapt.bth, 1000);
    c.adKi_x10000 = u16q(gAdapt.ki0, 10000); c.adAlpha_x1000 = u16q(gAdapt.alpha, 1000);
    sendNet(2, &c, sizeof(c));
}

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

static void handleCmd(const String& cmd) {
    if (cmd == "STARTCIRCLE") {
        gCmd.stop = false; gCmd.startCircle = true; gCmd.startEight = false; gCmd.startPaint = false;
        for (int i = 0; i < 3; i++) { sendNet(1, &gCmd, sizeof(gCmd)); delay(2); }
        return;
    }
    else if (cmd == "STARTEIGHT") {
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = true; gCmd.startPaint = false;
        for (int i = 0; i < 3; i++) { sendNet(1, &gCmd, sizeof(gCmd)); delay(2); }
        return;
    }
    else if (cmd == "STARTPAINT") {
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = false; gCmd.startPaint = true;
        for (int i = 0; i < 3; i++) { sendNet(1, &gCmd, sizeof(gCmd)); delay(2); }
        return;
    }
    else if (cmd == "PAINT")    { gCmd.endPaint = true;  gCmd.stop = false; gCmd.startPaint = false; }
    else if (cmd == "ENDPAINT") { gCmd.endPaint = false; }
    else if (cmd == "STARTVW") {
        gExtVwMode = true;
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = false; gCmd.startPaint = false;
        for (int i = 0; i < 3; i++) { sendNet(1, &gCmd, sizeof(gCmd)); delay(2); }
        return;
    }
    else if (cmd == "STOP") {
        gExtVwMode = false;
        gCmd = {true, false, false, false, false, gCmd.useCam, false, gCmd.ctrlType};
        gLastCamX = NAN; gLastCamY = NAN; gLastCamPhi = NAN;
        for (int i = 0; i < 3; i++) { sendNet(1, &gCmd, sizeof(gCmd)); delay(2); }
        return;
    }
    else if (cmd == "ENCODER")  { gCmd.useCam = false; gCmd.camStarted = false; }
    else if (cmd == "CAMERA")   { gCmd.useCam = true;  gCmd.camStarted = true; }
    else if (cmd == "STARTCAM") { gCmd.camStarted = true; }
    else if (cmd.startsWith("CTRL:")) {
        gCmd.ctrlType = (uint8_t)cmd.substring(5).toInt();
        if (gCmd.ctrlType < 1 || gCmd.ctrlType > 4) gCmd.ctrlType = 1;
    }
    else return;
    sendNet(1, &gCmd, sizeof(gCmd));
}

static void handleParamUpdate(const String& s) {
    if (s.indexOf("r:") < 0 || s.indexOf(",v:") < 0) return;
    gTrajGain.r   = parseField(s, "r:");
    gTrajGain.a   = parseField(s, ",a:");
    gTrajGain.b   = parseField(s, ",b:");
    gTrajGain.vel = parseField(s, ",v:");
    float kpL = parseField(s, ",pL:"), kiL = parseField(s, ",iL:"), kdL = parseField(s, ",dL:"), nL = parseField(s, ",nL:");
    float kpR = parseField(s, ",pR:"), kiR = parseField(s, ",iR:"), kdR = parseField(s, ",dR:"), nR = parseField(s, ",nR:");
    gDualPid.kpL_x100  = (uint16_t)roundf(kpL * 100.0f);
    gDualPid.kiL_x100  = (uint16_t)roundf(kiL * 100.0f);
    gDualPid.kdL_x1000 = (uint16_t)roundf(kdL * 1000.0f);
    gDualPid.nL_x100   = (uint16_t)roundf(nL * 100.0f);
    gDualPid.kpR_x100  = (uint16_t)roundf(kpR * 100.0f);
    gDualPid.kiR_x100  = (uint16_t)roundf(kiR * 100.0f);
    gDualPid.kdR_x1000 = (uint16_t)roundf(kdR * 1000.0f);
    gDualPid.nR_x100   = (uint16_t)roundf(nR * 100.0f);
    gDualPid.flags     = 0x01;
    sendCfg(); delay(2);
    sendNet(3, &gDualPid, sizeof(gDualPid));
}

static void handleGainUpdate(const String& raw) {
    String s = raw; s.replace("=", ":");
    if (s.indexOf("kx:") < 0 && s.indexOf("GAIN:") < 0) return;
    if (s.indexOf("kx:") >= 0)  gTrajGain.kx  = parseField(s, "kx:");
    if (s.indexOf("ky:") >= 0)  gTrajGain.ky  = parseField(s, "ky:");
    if (s.indexOf("kth:") >= 0) gTrajGain.kth = parseField(s, "kth:");
    sendCfg();
}

static void handleAdaptUpdate(const String& raw) {
    String s = raw; s.replace("=", ":");
    if (s.indexOf("bx:") >= 0)  gAdapt.bx    = parseField(s, "bx:");
    if (s.indexOf("bth:") >= 0) gAdapt.bth   = parseField(s, "bth:");
    if (s.indexOf("ki:") >= 0)  gAdapt.ki0   = parseField(s, "ki:");
    if (s.indexOf("al:") >= 0)  gAdapt.alpha = parseField(s, "al:");
    for (int i = 0; i < 2; i++) { sendCfg(); delay(2); }
}

static void handleUpload(const String& cmd) {
    if (cmd == "UPLOAD") {
        gDualPid.flags = 0x01;
        sendCfg(); delay(2);
        sendNet(3, &gDualPid, sizeof(gDualPid));
    } else if (cmd == "DONEUP") {
        saveParams();
        gDualPid.flags = 0x03;
        sendCfg(); delay(2);
        sendNet(3, &gDualPid, sizeof(gDualPid));
    }
}

static void handlePaintPoint(const String& s) {
    if (s.indexOf("Xd:") < 0 || s.indexOf("Yd:") < 0) return;
    float px = parseField(s, "Xd:"), py = parseField(s, "Yd:");
    PaintWire pw = { (int16_t)constrain(lroundf(px * 100.0f), -32700L, 32700L), (int16_t)constrain(lroundf(py * 100.0f), -32700L, 32700L) };
    sendNet(5, &pw, sizeof(pw));
}

static bool kvFloat(const char* s, const char* key, float& out) {
    const char* p = strstr(s, key);
    if (!p) return false;
    p += strlen(key);
    char* e; out = strtof(p, &e);
    return e != p;
}

static void handleCamPoseFast(const char* l) {
    if (!gCmd.useCam) return;
    float x, y, phi;
    if (!kvFloat(l, "xC:", x) || !kvFloat(l, "yC:", y) || !kvFloat(l, "pC:", phi)) return;
    if (x == gLastCamX && y == gLastCamY && phi == gLastCamPhi) return;
    gLastCamX = x; gLastCamY = y; gLastCamPhi = phi;
    CamWire cw = { (int16_t)constrain(lroundf(x * 100.0f), -32700L, 32700L),
                   (int16_t)constrain(lroundf(y * 100.0f), -32700L, 32700L),
                   (int16_t)constrain(lroundf(phi * 10000.0f), -32700L, 32700L) };
    sendNet(7, &cw, sizeof(cw));
}

static void handleVwFast(const char* l) {
    if (gCmd.stop || !gExtVwMode) return;
    float v = 0.0f, w = 0.0f;
    if (!kvFloat(l, "v:", v) || !kvFloat(l, "w:", w)) return;
    VwPacket vw = { constrain(v, -50.0f, 50.0f), constrain(w, -3.0f, 3.0f) };
    sendNet(8, &vw, sizeof(vw));
}

static void handleReload() {
    uint32_t start = millis();
    while (millis() - start < 2000) {
        Serial.printf("%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
            gTrajGain.r, gTrajGain.a, gTrajGain.b, gTrajGain.vel,
            gDualPid.kpL_x100 * 0.01f, gDualPid.kiL_x100 * 0.01f, gDualPid.kdL_x1000 * 0.001f, gDualPid.nL_x100 * 0.01f,
            gDualPid.kpR_x100 * 0.01f, gDualPid.kiR_x100 * 0.01f, gDualPid.kdR_x1000 * 0.001f, gDualPid.nR_x100 * 0.01f);
        uint32_t t0 = millis();
        while (!Serial.available() && millis() - t0 < 2000) { yield(); }
        if (!Serial.available()) return;
        String resp = Serial.readStringUntil('\n'); resp.trim();
        if (resp == "RELOADED") return;
    }
}

static void dispatchLine(String line) {
    line.trim();
    if (line.isEmpty()) return;
    if      (line.startsWith("Xd:")) handlePaintPoint(line);
    else if (line.startsWith("v:"))  handleVwFast(line.c_str());
    else if (line.startsWith("r:"))  handleParamUpdate(line);
    else if (line.startsWith("GAIN:") || line.startsWith("kx:")) handleGainUpdate(line);
    else if (line.startsWith("ADAPT:")) handleAdaptUpdate(line);
    else if (line == "UPLOAD" || line == "DONEUP") handleUpload(line);
    else if (line == "OPEN")         handleReload();
    else                             handleCmd(line);
}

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
            if (gLineLen < sizeof(gLineBuf) - 1) gLineBuf[gLineLen++] = c; else gLineLen = 0;
        }
    }
}

// ============================== SETUP ==============================
void setup() {
    Serial.begin(115200);
    gCmd.stop = true;
    gCmd.ctrlType = 1;

    // Kết nối Wi-Fi Hotspot
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);

    while (WiFi.status() != WL_CONNECTED) {
        delay(200);
    }

    // Tắt chế độ tiết kiệm năng lượng để giảm độ trễ tối đa
    esp_wifi_set_ps(WIFI_PS_NONE);
    gUdp.begin(UDP_LOCAL_PORT);

    loadParams();
}

// ============================== LOOP ==============================
void loop() {
    pollSerial();

    // Nhận gói tin phản hồi FeedPacket từ Slave qua Wi-Fi UDP
    int packetSize = gUdp.parsePacket();
    if (packetSize >= sizeof(NetFrame)) {
        // Tự động học lại IP của Slave nếu có tin đến
        gSlaveIp = gUdp.remoteIP();
        gSlavePort = gUdp.remotePort();

        gUdp.read((char*)&gFrame, sizeof(gFrame));
        if (gFrame.id == 6) {
            memcpy(&gFeed, gFrame.data, sizeof(gFeed));
            char refX[12], refY[12], refT[12];
            if (gFeed.xRef == REF_INVALID || gFeed.yRef == REF_INVALID) { strcpy(refX, "nan"); strcpy(refY, "nan"); }
            else { snprintf(refX, sizeof(refX), "%.2f", gFeed.xRef * 0.01f); snprintf(refY, sizeof(refY), "%.2f", gFeed.yRef * 0.01f); }
            if (gFeed.thRef == REF_INVALID) strcpy(refT, "nan"); else snprintf(refT, sizeof(refT), "%.4f", gFeed.thRef * 1e-4f);

            // Xuất ra Serial đúng chuẩn format để MATLAB và Python GUI nhận diện
            Serial.printf("%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%lu,%.4f,%s,%s,%s,%.2f,%.3f,%u\n",
                gFeed.x * 0.01f, gFeed.y * 0.01f, gFeed.vRight * 0.01f, gFeed.vLeft * 0.01f,
                gFeed.vRightRef * 0.01f, gFeed.vLeftRef * 0.01f,
                (unsigned long)gFeed.tSlaveMs, gFeed.phi * 1e-4f, refX, refY, refT,
                gFeed.vCmd * 0.01f, gFeed.wCmd * 0.001f, (unsigned)gFeed.flags);
        }
    }
}
