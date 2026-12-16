/*
 * Slave_WiFi.ino — ONBOARD DUAL FEEDBACK CONTROL OVER WI-FI UDP
 * ==============================================================================
 * Phiên bản Slave điều khiển Robot CHỈ DÙNG MỖI SLAVE (KHÔNG CẦN MASTER):
 * - Nhận lệnh trực tiếp từ PC (Python / MATLAB) qua Wi-Fi UDP (Port 5005).
 * - Hỗ trợ cả gói tin nhị phân NetFrame lẫn câu lệnh chuỗi ASCII:
 *   + STARTCIRCLE, STARTEIGHT, STOP, CAMERA, ENCODER, CTRL:1..4
 *   + xC:...,yC:...,pC:... (Tư thế Camera thời gian thực)
 *   + r:...,a:...,b:...,v:...,pL:...,iL:...,dL:...,nL:...,pR:...,iR:...,dR:...,nR:... (Cấu hình)
 *   + PING:<ts> -> Phản hồi tức thì PONG:<ts> để đo độ trễ khứ hồi RTT
 * - Chu kỳ 50Hz: Gửi thẳng chuỗi Telemetry CSV chuẩn về PC qua UDP.
 * - Tắt Wi-Fi Power Saving (WIFI_PS_NONE) để đạt độ trễ cực thấp (1-3 ms).
 * ==============================================================================
 */

#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_wifi.h>
#include <MPU6050_tockn.h>
#include <Wire.h>
#include <math.h>
#include <Preferences.h>

// ============================== CẤU HÌNH WI-FI ==============================
static const char* WIFI_SSID         = "VIEGRAF";
static const char* WIFI_PASS         = "abcdefgh";
static const uint16_t UDP_LOCAL_PORT = 5005;

// Địa chỉ PC kết nối tới (Mặc định Gateway của Windows Hotspot: 192.168.137.1)
static IPAddress gClientIp(192, 168, 137, 1);
static uint16_t  gClientPort = 5005;
static bool      gHasClient  = false;

WiFiUDP gUdp;

// ============================== CHÂN GPIO ==============================
#define PIN_ENC_A1 35
#define PIN_ENC_B1 34
#define PIN_ENC_A2 17
#define PIN_ENC_B2 16

#define PIN_EN_A   32
#define PIN_IN1    33
#define PIN_IN2    25
#define PIN_EN_B   13
#define PIN_IN3    26
#define PIN_IN4    27
#define PIN_LED    14
#define PIN_BUZZER 12

#define PIN_SDA    21
#define PIN_SCL    22

// =================== THÔNG SỐ CƠ KHÍ VÀ ĐIỀU KHIỂN ===================
static const float WHEEL_R        = 3.4f;   
static const float GEAR_RATIO     = 30.0f;  
static const float C_DIST         = 4.0f;   
static const float HALF_AXLE      = 8.55f;  
static const float SAMPLE_TIME    = 0.02f;  // 50Hz = 20ms
static const float ENC_PPR        = 11.0f;  
static const float ENC_RES        = 4.0f;   
static const float PWM_DEADBAND   = 10.0f;  
static const float PWM_MAX        = 250.0f; 
static const int   MAX_PAINT_PTS  = 512;    
static const float ALIGN_W_MAX    = 1.2f;   
static const float ALIGN_KP       = 2.0f;   
static const float ALIGN_TOL      = 0.05f;  
static const float ALIGN_TIMEOUT_S = 6.0f;

// =================== THÔNG SỐ BỘ ĐIỀU KHIỂN ===================
static float gKanaKx     = 0.648f;  
static float gKanaKy     = 0.0101f; 
static float gKanaKtheta = 1.024f;  
static float gKanaIntEy  = 0.0f;   

static float gAdaptKp0     = 0.648f;   
static float gAdaptKp1     = 0.720f;   
static float gAdaptAlphaP  = 0.048f;   
static float gAdaptKi0     = 0.048f;  
static float gAdaptAlphaI  = 0.05f;   
static float gAdaptKd0     = 0.150f;   
static float gAdaptKd1     = 0.100f;   
static float gAdaptN0      = 26.788f; 
static float gAdaptN1      = 15.0f;   
static float gAdaptAlphaN  = 0.15f;   

static const float W_ACCEL_MAX   = 6.0f;   
static const float V_ACCEL_MAX   = 50.0f;  
static const float EMA_ALPHA_V   = 0.35f;  
static const float EMA_ALPHA_W   = 0.35f;  

static const float V_CMD_MAX       = 50.0f;  
static const float W_CMD_MAX       = 3.0f;   
static const float RAMP_TIME_S     = 1.5f;   
static const float WHEEL_SPEED_MAX = 60.0f;  // Đồng bộ 60 cm/s cho cả Encoder và Camera tránh bão hòa bánh khi cua gấp

static const float CAM_KY_MAX        = 0.010f; 
static const float CAM_W_CORR_MAX    = 1.2f;   
static const float CAM_VCORR_FRAC    = 0.60f;  
static const float ENC_WHEEL_MAX     = 60.0f;  
static const bool  ENC_USE_FILTER    = false;  

// ========================= CẤU TRÚC GÓI TIN ĐỒNG BỘ ========================
struct CmdPacket { bool stop, startCircle, startEight, startPaint, endPaint, useCam, camStarted; uint8_t ctrlType; };
struct CamPacket { float x, y, phi; };
struct __attribute__((packed)) CamWire   { int16_t x, y, phi; };
struct __attribute__((packed)) PaintWire { int16_t x, y; };
struct __attribute__((packed)) VwPacket  { float v, w; };

static VwPacket gVw = {0.0f, 0.0f};
static bool     gVwActive = false;
static uint32_t gLastVwMs = 0;
static const uint32_t VW_WATCHDOG_MS = 300; // Watchdog an toàn 300ms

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
static_assert(sizeof(FeedPacket) == 30, "FeedPacket must be 30 bytes");

struct __attribute__((packed)) CfgPacket {
    uint16_t r_x100, a_x100, b_x100, vel_x100;
    uint16_t kx_x1000, ky_x10000, kth_x1000;
    uint16_t adBx_x1000, adBth_x1000, adKi_x10000, adAlpha_x1000;
};

struct __attribute__((packed)) DualPidPacket {
    uint16_t kpL_x100, kiL_x100, kdL_x1000, nL_x100;
    uint16_t kpR_x100, kiR_x100, kdR_x1000, nR_x100;
    uint8_t  flags;
};

struct NetFrame { uint8_t id; uint8_t data[30]; };

// Bộ điều khiển PID động cơ
struct PidCtrl {
    float kp=16.822f, ki=42.609f, kd=1.360f, n=26.788f;                  
    float integral=0, prevErr=0, filterState=0;   

    float calc(float sp, float cur, float dt) {
        float err = sp - cur;
        integral += err * dt;
        if (ki > 1e-6f) {
            float iMax = PWM_MAX / ki;
            integral = constrain(integral, -iMax, iMax);
        }
        float dTerm;
        if (n == 0) {
            dTerm = kd * (err - prevErr) / dt;
            prevErr = err;
        } else {
            float fd = (kd * err - filterState) * n;
            filterState += dt * fd;
            dTerm = filterState;
        }
        return constrain(kp * err + ki * integral + dTerm, -PWM_MAX, PWM_MAX);
    }
    void reset()  { integral = 0; prevErr = 0; filterState = 0; }
    void setGains(float p, float i, float d, float nf) { kp=p; ki=i; kd=d; n=nf; }
};

static float gAdBx    = 0.720f;  
static float gAdBth   = 0.100f;  
static float gAdKi0   = 0.048f;  
static float gAdAlpha = 2.50f;   
static const float AD_EX0  = 2.0f;   
static const float AD_EY0  = 2.0f;   
static const float AD_ETH0 = 0.20f;  
static const float AD_IU_MAX = 0.25f;

static uint8_t gCtrlType = 1;
static float gIntEx = 0.0f, gIntEy = 0.0f;
static float gPrevEx = 0.0f, gPrevEy = 0.0f;
static float gDeFiltX = 0.0f, gDeFiltY = 0.0f;

MPU6050 gMpu(Wire);
bool    gMpuOk = false;

CmdPacket gCmd = {true, false, false, false, false, false, false, 1};
CamPacket gCam = {};
PidCtrl   gRightPid = {16.822f, 42.609f, 1.360f, 26.788f};
PidCtrl   gLeftPid  = {21.091f, 43.548f, 2.160f, 26.788f};
static float gGyroOffset = 0.0f;

volatile long gEncR=0, gEncL=0;
bool gRunning = false;

float         gPaintPts[MAX_PAINT_PTS][2];
unsigned long gPaintTotal = 0, gPaintIdx = 0;
static bool paintAdd(float x, float y) {
    if (gPaintTotal >= MAX_PAINT_PTS) return false;
    gPaintPts[gPaintTotal][0] = x;
    gPaintPts[gPaintTotal][1] = y;
    gPaintTotal++;
    return true;
}

bool  gAligning       = false;
bool  gAlignTargetSet = false;
float gAlignTargetPhi = 0;
static float gAlignT  = 0.0f;
static bool  gDrawDone = false;

struct { double now=0, previous=0, delta=0; } velTime;

static uint32_t gLastCmdMs = 0;
static float    gFiltVR = 0, gFiltVL = 0;
static uint32_t gLastEncMicros = 0;
static bool     gEncPoseInit = false;

static float nowX = 0, nowY = 0, nowPhi = 0;
static float vRightTraj = 0, vLeftTraj = 0;
static float gFilteredV = 0, gFilteredW = 0, gWEncF = 0;
static float gTrajDt = SAMPLE_TIME;
static float preXTraj = 0, preYTraj = 0;
static float gStartX = 0.0f, gStartY = 0.0f, gPhi0 = 0.0f, gStartPhi = 0.0f;

static inline float wrapPi(float a) { return atan2f(sinf(a), cosf(a)); }
static inline int16_t q100(float v) {
    long q = lroundf(v * 100.0f);
    return (int16_t)constrain(q, -32700L, 32700L);
}

static void motor1(int d1, int d2, int pwm) {
    digitalWrite(PIN_IN1, d1); digitalWrite(PIN_IN2, d2); analogWrite(PIN_EN_A, pwm);
}
static void motor2(int d3, int d4, int pwm) {
    digitalWrite(PIN_IN3, d3); digitalWrite(PIN_IN4, d4); analogWrite(PIN_EN_B, pwm);
}
static void motorsStop() { 
    digitalWrite(PIN_IN1, 0); digitalWrite(PIN_IN2, 0); analogWrite(PIN_EN_A, 0);
    digitalWrite(PIN_IN3, 0); digitalWrite(PIN_IN4, 0); analogWrite(PIN_EN_B, 0);
}
static float velCalc(long counts, float dt) {
    return ((counts / (ENC_PPR * ENC_RES)) / GEAR_RATIO / dt) * 2.0f * M_PI * WHEEL_R;
}
static void ivKinematics(float v_cmd, float w_cmd, float &vR_ref, float &vL_ref, float wheelLim = WHEEL_SPEED_MAX) {
    vR_ref = constrain(v_cmd + HALF_AXLE * w_cmd, -wheelLim, wheelLim);
    vL_ref = constrain(v_cmd - HALF_AXLE * w_cmd, -wheelLim, wheelLim);
}

static inline float headTerm(float e) {
    return (fabsf(e) <= (float)M_PI_2) ? sinf(e) : (e > 0.0f ? 1.0f : -1.0f);
}
static const float CAM_PT_OFFSET = 4.0f;
static inline float ptOffAng(float v_ref, float w_ref) {
    float off = gCmd.useCam ? CAM_PT_OFFSET : C_DIST;
    return (off > 0.0f && v_ref > 1.0f) ? atan2f(w_ref * off, v_ref) : 0.0f;
}
static inline float vFloor(float v_ref, float ramp, float e_theta) {
    return (!gCmd.useCam && ramp > 0.10f && v_ref > 0.0f && cosf(e_theta) > 0.5f) ? (0.40f * v_ref * ramp) : 0.0f;
}
static inline float effKy() { return gCmd.useCam ? fminf(gKanaKy, CAM_KY_MAX) : gKanaKy; }
static inline float limVcorr(float v_ref, float k_ex) {
    float r = fmaxf(-0.50f * v_ref, k_ex);
    return gCmd.useCam ? fminf(r, CAM_VCORR_FRAC * v_ref) : r;
}

// ===== ĐỒNG HỒ QUỸ ĐẠO: CỐ ĐỊNH (BENCHMARK) HOẶC CHỜ XE (THỰC TẾ) =====
// TRAJ_CLOCK_WAIT = 0: ref(t) chạy đúng theo thời gian thực (chuẩn benchmark luận văn, không làm méo sai số dọc)
// TRAJ_CLOCK_WAIT = 1: xe tụt lại thì ref chậm lại chờ xe (giảm sai số dọc thực tế)
#ifndef TRAJ_CLOCK_WAIT
#define TRAJ_CLOCK_WAIT 0
#endif

static float gLastEx = 0.0f, gExF = 0.0f;
static inline float clockScale() {
#if !TRAJ_CLOCK_WAIT
    return 1.0f;
#else
    gExF += 0.1f * (gLastEx - gExF);
    float e = (fabsf(gExF) > 2.0f) ? (gExF - copysignf(2.0f, gExF)) : 0.0f;
    return constrain(1.0f - 0.06f * e, 0.3f, 1.1f);
#endif
}
static inline float getRampTime(float v) {
    if (v <= 15.0f) return 1.50f;
    return 1.50f + (v - 15.0f) * 0.10f;
}
static inline float rampTau(float t, float ramp_time = RAMP_TIME_S) {
    return (t < ramp_time) ? (t * t / (2.0f * ramp_time)) : (t - 0.5f * ramp_time);
}

// ===================== CÁC BỘ ĐIỀU KHIỂN ==========================
static void kanayamaController(float x_ref, float y_ref, float theta_ref, float v_ref, float w_ref,
                               float x_now, float y_now, float theta_now, float ramp, float &v_cmd, float &w_cmd) {
    float cosT = cosf(theta_now), sinT = sinf(theta_now);
    float dx = x_ref - x_now, dy = y_ref - y_now;
    float e_x =  cosT * dx + sinT * dy; gLastEx = e_x;
    float e_y = -sinT * dx + cosT * dy;
    float offAng = ptOffAng(v_ref, w_ref);
    float e_theta = wrapPi(theta_ref - theta_now - offAng);
    float err_scale = 0.25f + 0.75f * ramp;
    float v_corr_x = limVcorr(v_ref, gKanaKx * (e_x * err_scale));
    float v_raw = v_ref * cosf(offAng) * cosf(e_theta) + v_corr_x;
    float w_corr = v_ref * effKy() * (e_y * err_scale) + gKanaKtheta * headTerm(e_theta);
    w_corr = constrain(w_corr, -(gCmd.useCam ? CAM_W_CORR_MAX : 1.80f), (gCmd.useCam ? CAM_W_CORR_MAX : 1.80f));
    v_cmd = constrain(v_raw, vFloor(v_ref, ramp, e_theta), V_CMD_MAX);
    w_cmd = constrain(w_ref + w_corr, -W_CMD_MAX, W_CMD_MAX);
}

static void adaptivePidController(float x_ref, float y_ref, float theta_ref, float v_ref, float w_ref,
                                  float x_now, float y_now, float theta_now, float dt, float ramp, float &v_cmd, float &w_cmd) {
    float cosT = cosf(theta_now), sinT = sinf(theta_now);
    float dx = x_ref - x_now, dy = y_ref - y_now;
    float e_x =  cosT * dx + sinT * dy; gLastEx = e_x;
    float e_y = -sinT * dx + cosT * dy;
    float offAng = ptOffAng(v_ref, w_ref);
    float e_theta = wrapPi(theta_ref - theta_now - offAng);
    float e_norm = hypotf(e_x, e_y);
    float err_scale = 0.25f + 0.75f * ramp;
    float sx = tanhf(gAdAlpha * fabsf(e_x) / AD_EX0), sy = tanhf(gAdAlpha * fabsf(e_y) / AD_EY0), sth = tanhf(gAdAlpha * fabsf(e_theta) / AD_ETH0);
    float Kx_eff = gKanaKx * (1.0f + gAdBx * sx);
    float Ky_eff = effKy() * (1.0f + gAdBx * sy);
    if (gCmd.useCam) Ky_eff = fminf(Ky_eff, CAM_KY_MAX);
    float Kth_eff = gKanaKtheta * (1.0f + gAdBth * sth);
    float Ki_eff  = gAdKi0 / (1.0f + 0.1f * e_norm * e_norm);
    float dtTraj  = (dt > 0.001f) ? dt : SAMPLE_TIME;
    float iMax    = (gAdKi0 > 1e-4f) ? (AD_IU_MAX / gAdKi0) : 0.0f;
    if (ramp >= 1.0f && e_norm < 3.0f) gIntEy = constrain(gIntEy + e_y * dtTraj, -iMax, iMax); else gIntEy *= 0.80f;
    float v_corr_x = limVcorr(v_ref, Kx_eff * (e_x * err_scale));
    float v_raw = v_ref * cosf(offAng) * cosf(e_theta) + v_corr_x;
    float w_corr = v_ref * Ky_eff * (e_y * err_scale) + Kth_eff * headTerm(e_theta) + Ki_eff * gIntEy;
    w_corr = constrain(w_corr, -(gCmd.useCam ? CAM_W_CORR_MAX : 1.80f), (gCmd.useCam ? CAM_W_CORR_MAX : 1.80f));
    v_cmd = constrain(v_raw, vFloor(v_ref, ramp, e_theta), V_CMD_MAX);
    w_cmd = constrain(w_ref + w_corr, -W_CMD_MAX, W_CMD_MAX);
}

static void fixedPidController(float x_ref, float y_ref, float theta_ref, float v_ref, float w_ref,
                               float x_now, float y_now, float theta_now, float dt, float ramp, float &v_cmd, float &w_cmd) {
    float cosT = cosf(theta_now), sinT = sinf(theta_now);
    float dx = x_ref - x_now, dy = y_ref - y_now;
    float e_x =  cosT * dx + sinT * dy; gLastEx = e_x;
    float e_y = -sinT * dx + cosT * dy;
    float offAng = ptOffAng(v_ref, w_ref);
    float e_theta = wrapPi(theta_ref - theta_now - offAng);
    float e_norm = hypotf(e_x, e_y);
    float err_scale = 0.25f + 0.75f * ramp;
    float dtTraj = (dt > 0.001f) ? dt : SAMPLE_TIME;
    if (ramp >= 1.0f && e_norm < 3.0f) gIntEy = constrain(gIntEy + e_y * dtTraj, -0.5f, 0.5f); else gIntEy *= 0.80f;
    float fd_th = (gAdaptKd0 * headTerm(e_theta) - gDeFiltY) * gAdaptN0;
    gDeFiltY += dtTraj * fd_th;
    float v_corr_x = limVcorr(v_ref, gKanaKx * (e_x * err_scale));
    float v_raw = v_ref * cosf(offAng) * cosf(e_theta) + v_corr_x;
    float w_corr = v_ref * effKy() * (e_y * err_scale) + gKanaKtheta * headTerm(e_theta) + gAdaptKi0 * gIntEy + gDeFiltY;
    w_corr = constrain(w_corr, -(gCmd.useCam ? CAM_W_CORR_MAX : 1.80f), (gCmd.useCam ? CAM_W_CORR_MAX : 1.80f));
    v_cmd = constrain(v_raw, vFloor(v_ref, ramp, e_theta), V_CMD_MAX);
    w_cmd = constrain(w_ref + w_corr, -W_CMD_MAX, W_CMD_MAX);
}

static void robustAdaptiveController(float x_ref, float y_ref, float theta_ref, float v_ref, float w_ref,
                                     float x_now, float y_now, float theta_now, float dt, float ramp, float &v_cmd, float &w_cmd) {
    float cosT = cosf(theta_now), sinT = sinf(theta_now);
    float dx = x_ref - x_now, dy = y_ref - y_now;
    float e_x =  cosT * dx + sinT * dy; gLastEx = e_x;
    float e_y = -sinT * dx + cosT * dy;
    float offAng = ptOffAng(v_ref, w_ref);
    float e_theta = wrapPi(theta_ref - theta_now - offAng);
    float ex_f = (fabsf(e_x) > 0.2812f) ? copysignf(fabsf(e_x) - 0.2812f, e_x) : 0.0f;
    float ey_f = (fabsf(e_y) > 0.2812f) ? copysignf(fabsf(e_y) - 0.2812f, e_y) : 0.0f;
    float eth_f = (fabsf(e_theta) > 0.02f) ? copysignf(fabsf(e_theta) - 0.02f, e_theta) : 0.0f;
    float ef_norm = hypotf(ex_f, ey_f);
    float err_scale = 0.25f + 0.75f * ramp;
    float sx = tanhf(gAdAlpha * fabsf(ex_f) / AD_EX0), sy = tanhf(gAdAlpha * fabsf(ey_f) / AD_EY0), sth = tanhf(gAdAlpha * fabsf(eth_f) / AD_ETH0);
    float Kx_eff = gKanaKx * (1.0f + gAdBx * sx);
    float Ky_eff = effKy() * (1.0f + gAdBx * sy);
    if (gCmd.useCam) Ky_eff = fminf(Ky_eff, CAM_KY_MAX);
    float Kth_eff = gKanaKtheta * (1.0f + gAdBth * sth) + 0.0384f * fabsf(w_ref);
    float Ki_eff  = gAdKi0 / (1.0f + 0.1f * ef_norm * ef_norm);
    float dtTraj  = (dt > 0.001f) ? dt : SAMPLE_TIME;
    float iMax    = (gAdKi0 > 1e-4f) ? (AD_IU_MAX / gAdKi0) : 0.0f;
    if (ramp >= 1.0f && ef_norm < 3.0f) gIntEy = constrain(gIntEy + ey_f * dtTraj, -iMax, iMax); else gIntEy *= 0.80f;
    float v_corr_x = limVcorr(v_ref, Kx_eff * (ex_f * err_scale));
    float v_raw = v_ref * cosf(offAng) * cosf(e_theta) + v_corr_x;
    float w_corr = v_ref * Ky_eff * (ey_f * err_scale) + Kth_eff * headTerm(e_theta) + Ki_eff * gIntEy;
    w_corr = constrain(w_corr, -(gCmd.useCam ? CAM_W_CORR_MAX : 1.80f), (gCmd.useCam ? CAM_W_CORR_MAX : 1.80f));
    v_cmd = constrain(v_raw, vFloor(v_ref, ramp, e_theta), V_CMD_MAX);
    w_cmd = constrain(w_ref + w_corr, -W_CMD_MAX, W_CMD_MAX);
}

static bool gTrajFirst = true;
static void legacyPointLaw(float xRef, float yRef, float dt, float &v_cmd, float &w_cmd) {
    float vx = 0.0f, vy = 0.0f;
    if (!gTrajFirst && dt > 1e-4f) { vx = (xRef - preXTraj) / dt; vy = (yRef - preYTraj) / dt; }
    gTrajFirst = false;
    float ux = vx + (xRef - nowX), uy = vy + (yRef - nowY);
    preXTraj = xRef; preYTraj = yRef;
    v_cmd = ux * cosf(nowPhi) + uy * sinf(nowPhi);
    w_cmd = (-ux * sinf(nowPhi) + uy * cosf(nowPhi)) / C_DIST;
}

static void slewRateAndEMA(float v_raw, float w_raw, float dt, float &v_filt, float &w_filt) {
    float dv_max = V_ACCEL_MAX * dt, dw_max = W_ACCEL_MAX * dt;
    float v_slewed = v_filt + constrain(v_raw - v_filt, -dv_max, dv_max);
    float w_slewed = w_filt + constrain(w_raw - w_filt, -dw_max, dw_max);
    v_filt = EMA_ALPHA_V * v_slewed + (1.0f - EMA_ALPHA_V) * v_filt;
    w_filt = EMA_ALPHA_W * w_slewed + (1.0f - EMA_ALPHA_W) * w_filt;
}

// ===================== SINH QUỸ ĐẠO ========================
struct TrajState {
    float r=30.0f, a=30.0f, b=30.0f, v=10.0f;
    float trajTimer=0, lineTimer=0;
    float xOut=0, yOut=0, thetaRef=0, vRef=0, wRef=0, curRamp=1.0f;

    void encCircle(float t) {
        float r_time = getRampTime(v);
        float w = (fabsf(r) > 1e-4f) ? (v / r) : 0.0f;
        float phi = w * rampTau(t, r_time);
        curRamp = (t < r_time) ? (t / r_time) : 1.0f;
        xOut = gStartX + (r * cosf(phi) - gStartX) * curRamp;
        yOut = gStartY + (r * sinf(phi) - gStartY) * curRamp;
        float th_traj = wrapPi(phi + (w >= 0.0f ? (float)M_PI_2 : -(float)M_PI_2));
        if (curRamp < 1.0f) {
            thetaRef = wrapPi(gStartPhi + wrapPi(th_traj - gStartPhi) * curRamp);
        } else {
            thetaRef = th_traj;
        }
        vRef = v * curRamp; wRef = w * curRamp;
        trajTimer += gTrajDt * clockScale();
    }
    void encEight(float t) {
        float r_time = getRampTime(v);
        float wf  = (fabsf(a) > 1e-4f) ? (v / a) : 0.0f;
        float phi = wf * rampTau(t, r_time);
        float x_t = a * sinf(phi), y_t = (b / 2.0f) * sinf(2.0f * phi);
        float dx  = a * wf * cosf(phi), dy = b * wf * cosf(2.0f * phi);
        float ddx = -a * wf * wf * sinf(phi), ddy = -2.0f * b * wf * wf * sinf(2.0f * phi);
        float v_sq = dx * dx + dy * dy;
        curRamp = (t < r_time) ? (t / r_time) : 1.0f;
        xOut = gStartX + (x_t - gStartX) * curRamp;
        yOut = gStartY + (y_t - gStartY) * curRamp;
        float th_traj = atan2f(dy, dx);
        if (curRamp < 1.0f) {
            thetaRef = wrapPi(gStartPhi + wrapPi(th_traj - gStartPhi) * curRamp);
        } else {
            thetaRef = th_traj;
        }
        vRef = sqrtf(v_sq) * curRamp;
        wRef = (v_sq > 1e-4f) ? ((dx * ddy - dy * ddx) / v_sq) * curRamp : 0.0f;
        trajTimer += gTrajDt * clockScale();
    }
    void circle(float t) {
        float r_time = getRampTime(v);
        float w = (fabsf(r) > 1e-4f) ? (v / r) : 0.0f;
        float phi = gPhi0 + w * rampTau(t, r_time);
        curRamp = (t < r_time) ? (t / r_time) : 1.0f;
        xOut = gStartX + (r * cosf(phi) - gStartX) * curRamp;
        yOut = gStartY + (r * sinf(phi) - gStartY) * curRamp;
        float th_traj = wrapPi(phi + (float)M_PI_2);
        if (curRamp < 1.0f) {
            thetaRef = wrapPi(gStartPhi + wrapPi(th_traj - gStartPhi) * curRamp);
        } else {
            thetaRef = th_traj;
        }
        vRef = v * curRamp; wRef = w * curRamp;
        trajTimer += gTrajDt * clockScale();
    }
    void eight(float t) {
        float r_time = getRampTime(v);
        float w_fund = (fabsf(a) > 1e-4f) ? (v / a) : 0.0f;
        float phi = w_fund * rampTau(t, r_time);
        float x_t = a * sinf(phi), y_t = (b / 2.0f) * sinf(2.0f * phi);
        float dx  = a * w_fund * cosf(phi), dy = b * w_fund * cosf(2.0f * phi);
        float ddx = -a * w_fund * w_fund * sinf(phi), ddy = -2.0f * b * w_fund * w_fund * sinf(2.0f * phi);
        float v_sq = dx * dx + dy * dy;
        curRamp = (t < r_time) ? (t / r_time) : 1.0f;
        xOut = gStartX + (x_t - gStartX) * curRamp;
        yOut = gStartY + (y_t - gStartY) * curRamp;
        float th_traj = atan2f(dy, dx);
        if (curRamp < 1.0f) {
            thetaRef = wrapPi(gStartPhi + wrapPi(th_traj - gStartPhi) * curRamp);
        } else {
            thetaRef = th_traj;
        }
        vRef = sqrtf(v_sq) * curRamp;
        wRef = (v_sq > 1e-4f) ? ((dx * ddy - dy * ddx) / v_sq) * curRamp : 0.0f;
        trajTimer += gTrajDt * clockScale();
    }
    void paint(float t1, float pts[][2], unsigned long numPts, unsigned long &idx) {
        if (numPts == 0 || idx >= numPts - 1) {
            xOut = (numPts > 0) ? pts[numPts-1][0] : 0; yOut = (numPts > 0) ? pts[numPts-1][1] : 0;
            vRef = 0; wRef = 0; curRamp = 1.0f; return;
        }
        float x1 = pts[idx][0], y1 = pts[idx][1], x2 = pts[idx+1][0], y2 = pts[idx+1][1];
        float s = sqrtf(powf(x2-x1,2) + powf(y2-y1,2));
        float dur = (s > 0) ? s / v : 0.001f;
        float t2 = t1 / dur;
        xOut = x1 + (x2-x1)*t2; yOut = y1 + (y2-y1)*t2;
        thetaRef = atan2f(y2 - y1, x2 - x1);
        curRamp = (t1 < RAMP_TIME_S && idx == 0) ? (t1 / RAMP_TIME_S) : 1.0f;
        vRef = v * curRamp; wRef = 0; lineTimer += gTrajDt;
        if (t1 >= dur) { idx++; lineTimer = 0; }
    }
} gTraj;

static void runOuterController(float ramp, float dt, float &v, float &w) {
    if      (gCtrlType == 2) adaptivePidController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef, nowX, nowY, nowPhi, dt, ramp, v, w);
    else if (gCtrlType == 3) robustAdaptiveController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef, nowX, nowY, nowPhi, dt, ramp, v, w);
    else if (gCtrlType == 4) kanayamaController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef, nowX, nowY, nowPhi, ramp, v, w);
    else                     fixedPidController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef, nowX, nowY, nowPhi, dt, ramp, v, w);
}

static void beep(int n, int ms=100) {
    for (int i=0; i<n; i++) {
        digitalWrite(PIN_BUZZER,1); delay(ms);
        digitalWrite(PIN_BUZZER,0); delay(ms);
    }
}

static void doStop() {
    motorsStop();
    gRunning         = false;
    gCmd.stop        = true;
    gCmd.startCircle = false;
    gCmd.startEight  = false;
    gCmd.startPaint  = false;
    gCmd.camStarted  = false;
    gTraj.trajTimer  = 0; gTraj.lineTimer = 0;
    gTraj.xOut       = 0; gTraj.yOut      = 0;
    gTraj.thetaRef   = 0; gTraj.vRef      = 0; gTraj.wRef = 0;
    gPaintIdx        = 0; gPaintTotal     = 0;
    preXTraj         = 0; preYTraj        = 0;
    gStartX          = 0; gStartY         = 0; gPhi0 = 0;
    vRightTraj       = 0; vLeftTraj       = 0;
    gFilteredV       = 0; gFilteredW      = 0;
    gWEncF           = 0; gFiltVR         = 0; gFiltVL = 0;
    gLastEncMicros   = 0;
    gLastEx          = 0.0f; gExF = 0.0f;

    noInterrupts(); gEncR = 0; gEncL = 0; interrupts();
    velTime.previous = millis() / 1000.0;
    gAligning        = false;
    gAlignTargetSet  = false;
    gAlignTargetPhi  = 0;
    gRightPid.reset(); gLeftPid.reset();
    gIntEx = 0; gIntEy = 0; gPrevEx = 0; gPrevEy = 0; gDeFiltX = 0; gDeFiltY = 0; gKanaIntEy = 0;
    motorsStop();
}

static void encPoseOnStart() {
    if (gMpuOk) gMpu.update();
    if (!gEncPoseInit) {
        nowX = 0.0f; nowY = 0.0f; nowPhi = 0.0f;
        if (gMpuOk) gGyroOffset = -gMpu.getAngleZ() * ((float)M_PI / 180.0f);
        gEncPoseInit = true;
    }
}

void IRAM_ATTR isrEncA1() { gEncL += (digitalRead(PIN_ENC_A1)==digitalRead(PIN_ENC_B1))? 1:-1; }
void IRAM_ATTR isrEncB1() { gEncL += (digitalRead(PIN_ENC_A1)!=digitalRead(PIN_ENC_B1))? 1:-1; }
void IRAM_ATTR isrEncA2() { gEncR += (digitalRead(PIN_ENC_A2)==digitalRead(PIN_ENC_B2))? 1:-1; }
void IRAM_ATTR isrEncB2() { gEncR += (digitalRead(PIN_ENC_A2)!=digitalRead(PIN_ENC_B2))? 1:-1; }

// ===================== XỬ LÝ GÓI NHỊ PHÂN =====================
static void handleNetFrame(const NetFrame& f) {
    gLastCmdMs = millis();
    switch (f.id) {
        case 1: {
            const CmdPacket prev = gCmd;
            memcpy(&gCmd, f.data, sizeof(gCmd));
            if (gCmd.ctrlType >= 1 && gCmd.ctrlType <= 4) gCtrlType = gCmd.ctrlType;
            if (gCmd.stop) { doStop(); return; }
            if (gCmd.endPaint && !prev.endPaint) { gPaintTotal = 0; gPaintIdx = 0; }
            if (!gCmd.startCircle && !gCmd.startEight && !gCmd.startPaint) {
                if (gRunning) motorsStop();
                gRunning = false;
                return;
            }
            const bool newPaint = gCmd.startPaint && (!prev.startPaint || (!gRunning && !gDrawDone));
            const bool newTraj  = (gCmd.startCircle && (!prev.startCircle || !gRunning)) ||
                                  (gCmd.startEight  && (!prev.startEight  || !gRunning)) || newPaint;
            if (newTraj) {
                gDrawDone = false;
                gRightPid.reset(); gLeftPid.reset();
                gIntEx = 0; gIntEy = 0; gPrevEx = 0; gPrevEy = 0; gDeFiltX = 0; gDeFiltY = 0; gKanaIntEy = 0;
                noInterrupts(); gEncR = 0; gEncL = 0; interrupts();
                velTime.previous = millis() / 1000.0;
                gLastEncMicros = 0;
                gTraj.trajTimer = 0.0f; gTraj.lineTimer = 0.0f;
                gTrajFirst = true; gLastEx = 0.0f; gExF = 0.0f;

                if (!gCmd.useCam) {
                    encPoseOnStart();
                    gStartX = nowX; gStartY = nowY; gStartPhi = nowPhi; gPhi0 = 0.0f;
                    gAligning = false; gAlignTargetSet = false;
                    gTraj.xOut = nowX; gTraj.yOut = nowY;
                } else {
                    nowX = gCam.x; nowY = gCam.y; nowPhi = gCam.phi;
                    gStartX = nowX; gStartY = nowY; gStartPhi = nowPhi;
                    float d0 = hypotf(nowX, nowY);
                    if (d0 >= 3.0f && fabsf(gTraj.r) > 1e-4f) {
                        gPhi0 = atan2f(nowY, nowX);
                    } else {
                        gPhi0 = wrapPi(nowPhi - (float)M_PI_2);
                    }
                    gTraj.xOut = nowX; gTraj.yOut = nowY;
                }
                preXTraj = gTraj.xOut; preYTraj = gTraj.yOut;
                gTraj.thetaRef = nowPhi; gTraj.vRef = 0.0f; gTraj.wRef = 0.0f; gTraj.curRamp = 0.0f;
                gRunning = true;
            }
            break;
        }
        case 2: {
            CfgPacket c;
            memcpy(&c, f.data, sizeof(c));
            float r = c.r_x100 * 0.01f, a = c.a_x100 * 0.01f, b = c.b_x100 * 0.01f, vel = c.vel_x100 * 0.01f;
            float kx = c.kx_x1000 * 0.001f, ky = c.ky_x10000 * 0.0001f, kth = c.kth_x1000 * 0.001f;
            if (r > 0.1f)   gTraj.r = r;
            if (a > 0.1f)   gTraj.a = a;
            if (b > 0.1f)   gTraj.b = b;
            if (vel > 0.1f) gTraj.v = vel;
            if (kx > 0.01f)   gKanaKx     = kx;
            if (ky > 0.0001f) gKanaKy     = ky;
            if (kth > 0.01f)  gKanaKtheta = kth;
            float bx = c.adBx_x1000 * 0.001f, bth = c.adBth_x1000 * 0.001f, ki0 = c.adKi_x10000 * 0.0001f, al = c.adAlpha_x1000 * 0.001f;
            if (bx  <= 3.0f) gAdBx  = bx;
            if (bth <= 3.0f) gAdBth = bth;
            if (ki0 <= 1.0f) gAdKi0 = ki0;
            if (al > 0.05f && al <= 10.0f) gAdAlpha = al;
            gRunning = false;
            break;
        }
        case 3: {
            DualPidPacket dp;
            memcpy(&dp, f.data, sizeof(dp));
            float kpL = dp.kpL_x100 * 0.01f, kiL = dp.kiL_x100 * 0.01f, kdL = dp.kdL_x1000 * 0.001f, nL = dp.nL_x100 * 0.01f;
            float kpR = dp.kpR_x100 * 0.01f, kiR = dp.kiR_x100 * 0.01f, kdR = dp.kdR_x1000 * 0.001f, nR = dp.nR_x100 * 0.01f;
            if (kpL > 0.1f) gLeftPid.setGains(kpL, kiL, kdL, nL);
            if (kpR > 0.1f) gRightPid.setGains(kpR, kiR, kdR, nR);
            beep(1, 35);
            break;
        }
        case 5: {
            PaintWire pw;
            memcpy(&pw, f.data, sizeof(pw));
            if (gCmd.endPaint) paintAdd(pw.x * 0.01f, pw.y * 0.01f);
            break;
        }
        case 7: {
            if (gCmd.useCam) {
                CamWire cw;
                memcpy(&cw, f.data, sizeof(cw));
                gCam.x = cw.x * 0.01f; gCam.y = cw.y * 0.01f; gCam.phi = cw.phi * 1e-4f;
                if (!gRunning) { nowX = gCam.x; nowY = gCam.y; nowPhi = gCam.phi; }
                else {
                    float dCam = hypotf(gCam.x - nowX, gCam.y - nowY);
                    if (dCam < 25.0f) {
                        nowX = 0.15f * nowX + 0.85f * gCam.x;
                        nowY = 0.15f * nowY + 0.85f * gCam.y;
                        nowPhi = wrapPi(nowPhi + 0.85f * wrapPi(gCam.phi - nowPhi));
                    } else {
                        nowX = gCam.x; nowY = gCam.y; nowPhi = gCam.phi;
                    }
                }
            }
            break;
        }
        case 8: {
            if (gCmd.stop) break;
            VwPacket vw;
            memcpy(&vw, f.data, sizeof(vw));
            if (isfinite(vw.v) && isfinite(vw.w)) {
                gVw.v = constrain(vw.v, -V_CMD_MAX, V_CMD_MAX);
                gVw.w = constrain(vw.w, -W_CMD_MAX, W_CMD_MAX);
                if (!gVwActive) {
                    gRightPid.reset(); gLeftPid.reset();
                    velTime.previous = millis() / 1000.0;
                    gLastEncMicros = 0;
                }
                gVwActive = true;
                gRunning = true;
                gLastVwMs = millis();
                gLastCmdMs = gLastVwMs;
            }
            break;
        }
    }
}

// ===================== XỬ LÝ LỆNH CHUỖI ASCII TỪ PC =====================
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

static bool kvFloat(const char* s, const char* key, float& out) {
    const char* p = strstr(s, key);
    if (!p) return false;
    p += strlen(key);
    char* e; out = strtof(p, &e);
    return e != p;
}

static void handleTextCmd(String cmd) {
    cmd.trim();
    if (cmd.isEmpty()) return;
    gLastCmdMs = millis();

    // Lệnh PING đo trễ
    if (cmd.startsWith("PING:")) {
        String pong = "PONG:" + cmd.substring(5);
        gUdp.beginPacket(gClientIp, gClientPort);
        gUdp.print(pong);
        gUdp.endPacket();
        return;
    }

    if (cmd == "STOP") {
        gVw.v = 0.0f; gVw.w = 0.0f; gVwActive = false;
        doStop();
        return;
    }
    else if (cmd == "STARTVW") {
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = false; gCmd.startPaint = false;
        gVw.v = 0.0f; gVw.w = 0.0f; gVwActive = true; gRunning = true;
        gLastVwMs = millis();
    }
    else if (cmd == "STARTCIRCLE") {
        gCmd.stop = false; gCmd.startCircle = true; gCmd.startEight = false; gCmd.startPaint = false;
        NetFrame f = {1, {0}};
        memcpy(f.data, &gCmd, sizeof(gCmd));
        handleNetFrame(f);
    }
    else if (cmd == "STARTEIGHT") {
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = true; gCmd.startPaint = false;
        NetFrame f = {1, {0}};
        memcpy(f.data, &gCmd, sizeof(gCmd));
        handleNetFrame(f);
    }
    else if (cmd == "STARTPAINT") {
        gCmd.stop = false; gCmd.startCircle = false; gCmd.startEight = false; gCmd.startPaint = true;
        NetFrame f = {1, {0}};
        memcpy(f.data, &gCmd, sizeof(gCmd));
        handleNetFrame(f);
    }
    else if (cmd == "CAMERA")   { gCmd.useCam = true;  gCmd.camStarted = true; }
    else if (cmd == "ENCODER")  { gCmd.useCam = false; gCmd.camStarted = false; }
    else if (cmd == "STARTCAM") { gCmd.camStarted = true; }
    else if (cmd.startsWith("CTRL:")) {
        gCmd.ctrlType = (uint8_t)cmd.substring(5).toInt();
        if (gCmd.ctrlType < 1 || gCmd.ctrlType > 4) gCmd.ctrlType = 1;
        gCtrlType = gCmd.ctrlType;
    }
    else if (cmd.startsWith("xC:")) {
        float x, y, phi;
        if (kvFloat(cmd.c_str(), "xC:", x) && kvFloat(cmd.c_str(), "yC:", y) && kvFloat(cmd.c_str(), "pC:", phi)) {
            CamWire cw = { (int16_t)constrain(lroundf(x * 100.0f), -32700L, 32700L),
                           (int16_t)constrain(lroundf(y * 100.0f), -32700L, 32700L),
                           (int16_t)constrain(lroundf(phi * 10000.0f), -32700L, 32700L) };
            NetFrame f = {7, {0}};
            memcpy(f.data, &cw, sizeof(cw));
            handleNetFrame(f);
        }
    }
    else if (cmd.startsWith("r:")) {
        gTraj.r   = parseField(cmd, "r:");
        gTraj.a   = parseField(cmd, ",a:");
        gTraj.b   = parseField(cmd, ",b:");
        gTraj.v   = parseField(cmd, ",v:");
        float kpL = parseField(cmd, ",pL:"), kiL = parseField(cmd, ",iL:"), kdL = parseField(cmd, ",dL:"), nL = parseField(cmd, ",nL:");
        float kpR = parseField(cmd, ",pR:"), kiR = parseField(cmd, ",iR:"), kdR = parseField(cmd, ",dR:"), nR = parseField(cmd, ",nR:");
        if (kpL > 0.1f) gLeftPid.setGains(kpL, kiL, kdL, nL);
        if (kpR > 0.1f) gRightPid.setGains(kpR, kiR, kdR, nR);
        beep(1, 35);
    }
    else if (cmd.startsWith("GAIN:") || cmd.startsWith("kx:")) {
        String s = cmd; s.replace("=", ":");
        if (s.indexOf("kx:") >= 0)  gKanaKx     = parseField(s, "kx:");
        if (s.indexOf("ky:") >= 0)  gKanaKy     = parseField(s, "ky:");
        if (s.indexOf("kth:") >= 0) gKanaKtheta = parseField(s, "kth:");
    }
    else if (cmd.startsWith("ADAPT:")) {
        String s = cmd; s.replace("=", ":");
        if (s.indexOf("bx:") >= 0)  gAdBx    = parseField(s, "bx:");
        if (s.indexOf("bth:") >= 0) gAdBth   = parseField(s, "bth:");
        if (s.indexOf("ki:") >= 0)  gAdKi0   = parseField(s, "ki:");
        if (s.indexOf("al:") >= 0)  gAdAlpha = parseField(s, "al:");
    }
    else if (cmd.startsWith("Xd:")) {
        float px = parseField(cmd, "Xd:"), py = parseField(cmd, "Yd:");
        paintAdd(px, py);
    }
    else if (cmd.startsWith("v:")) {
        float v = 0.0f, w = 0.0f;
        if (!gCmd.stop && kvFloat(cmd.c_str(), "v:", v) && kvFloat(cmd.c_str(), "w:", w)) {
            VwPacket vw = { constrain(v, -V_CMD_MAX, V_CMD_MAX), constrain(w, -W_CMD_MAX, W_CMD_MAX) };
            NetFrame f = {8, {0}};
            memcpy(f.data, &vw, sizeof(vw));
            handleNetFrame(f);
        }
    }
}

// Xử lý gói UDP đến từ PC
static void handleUdpIncoming() {
    int packetSize = gUdp.parsePacket();
    if (packetSize > 0) {
        gClientIp = gUdp.remoteIP();
        gClientPort = gUdp.remotePort();
        gHasClient = true;

        if (packetSize == sizeof(NetFrame)) {
            NetFrame f;
            gUdp.read((char*)&f, sizeof(f));
            handleNetFrame(f);
        } else {
            char buf[256];
            int len = gUdp.read(buf, sizeof(buf) - 1);
            if (len > 0) {
                buf[len] = '\0';
                handleTextCmd(String(buf));
            }
        }
    }
}

// ============================== SETUP ==============================
void setup() {
    Serial.begin(115200);
    int outPins[] = {PIN_EN_A, PIN_EN_B, PIN_IN1, PIN_IN2, PIN_IN3, PIN_IN4, PIN_LED, PIN_BUZZER};
    for (int p : outPins) { pinMode(p, OUTPUT); digitalWrite(p, 0); }
    motorsStop();

    // Kết nối Wi-Fi Mobile Hotspot
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);

    while (WiFi.status() != WL_CONNECTED) {
        delay(200);
        digitalWrite(PIN_LED, !digitalRead(PIN_LED));
    }
    digitalWrite(PIN_LED, HIGH);

    // Tắt chế độ tiết kiệm năng lượng Wi-Fi để đạt độ trễ cực thấp (< 3ms)
    esp_wifi_set_ps(WIFI_PS_NONE);
    gUdp.begin(UDP_LOCAL_PORT);

    // Encoder
    int encPins[] = {PIN_ENC_A1, PIN_ENC_B1, PIN_ENC_A2, PIN_ENC_B2};
    for (int p : encPins) pinMode(p, INPUT);
    attachInterrupt(digitalPinToInterrupt(PIN_ENC_A1), isrEncA1, CHANGE);
    attachInterrupt(digitalPinToInterrupt(PIN_ENC_B1), isrEncB1, CHANGE);
    attachInterrupt(digitalPinToInterrupt(PIN_ENC_A2), isrEncA2, CHANGE);
    attachInterrupt(digitalPinToInterrupt(PIN_ENC_B2), isrEncB2, CHANGE);

    // MPU6050
    Wire.setPins(PIN_SDA, PIN_SCL); Wire.begin();
    Wire.beginTransmission(0x68);
    byte mpuErr = Wire.endTransmission();
    if (mpuErr == 0) {
        gMpu.begin();
        gMpu.calcGyroOffsets(false);
        gMpuOk = true;
    }

    beep(2, 60);
}

// ============================== LOOP (50 Hz) ==============================
void loop() {
    handleUdpIncoming();

    if (!gRunning || gCmd.stop) {
        motorsStop();
        vRightTraj = 0; vLeftTraj = 0;
        gFilteredV = 0; gFilteredW = 0;
        return;
    }

    if (gVwActive && (millis() - gLastVwMs > VW_WATCHDOG_MS)) {
        gVw.v = 0.0f; gVw.w = 0.0f; gVwActive = false; gRunning = false;
        motorsStop();
        vRightTraj = 0; vLeftTraj = 0; gFilteredV = 0; gFilteredW = 0;
        return;
    }

    if (!gVwActive && gCmd.useCam && gRunning && (millis() - gLastCmdMs > 600)) {
        motorsStop();
        vRightTraj = 0; vLeftTraj = 0;
        gFilteredV = 0; gFilteredW = 0;
        return;
    }

    velTime.now = millis() / 1000.0;
    if (velTime.now - velTime.previous >= SAMPLE_TIME && gRunning) {
        velTime.delta    = velTime.now - velTime.previous;
        velTime.previous = velTime.now;
        float dt = (float)velTime.delta;
        gTrajDt = constrain(dt, 0.005f, 0.1f);

        const bool encMode  = !gCmd.useCam;
        const bool drawMode = gCmd.startPaint;
        const bool  bypassFilter = drawMode || (encMode && !ENC_USE_FILTER);
        const float wheelLim     = ENC_WHEEL_MAX; // 60.0f cho tat ca cac che do tranh bao hoa vanh banh khi re

        float v_cmd_raw = 0, w_cmd_raw = 0;

        if (gAligning) {
            float errPhi = wrapPi(gAlignTargetPhi - nowPhi);
            gAlignT += dt;
            if (fabsf(errPhi) <= ALIGN_TOL || gAlignT > ALIGN_TIMEOUT_S) {
                gAligning = false;
                gStartX = nowX; gStartY = nowY;
                gTraj.trajTimer = 0.0f;
            } else {
                w_cmd_raw = constrain(ALIGN_KP * errPhi, -ALIGN_W_MAX, ALIGN_W_MAX);
                v_cmd_raw = 0.0f;
            }
        }
        else if (gVwActive) {
            v_cmd_raw = gVw.v;
            w_cmd_raw = gVw.w;
        }
        else if (gCmd.startCircle || gCmd.startEight || gCmd.startPaint) {
            if (drawMode) {
                gTraj.paint(gTraj.lineTimer, gPaintPts, gPaintTotal, gPaintIdx);
                legacyPointLaw(gTraj.xOut, gTraj.yOut, dt, v_cmd_raw, w_cmd_raw);
            } else if (encMode) {
                if (gCmd.startCircle) gTraj.encCircle(gTraj.trajTimer);
                else                  gTraj.encEight(gTraj.trajTimer);
                runOuterController(gTraj.curRamp, dt, v_cmd_raw, w_cmd_raw);
            } else {
                if (gCmd.startCircle) gTraj.circle(gTraj.trajTimer);
                else                  gTraj.eight(gTraj.trajTimer);
                runOuterController(gTraj.curRamp, dt, v_cmd_raw, w_cmd_raw);
            }
        }

        if ((bypassFilter || gCmd.useCam) && !gAligning && !gVwActive) {
            gFilteredV = v_cmd_raw; gFilteredW = w_cmd_raw;
        } else {
            slewRateAndEMA(v_cmd_raw, w_cmd_raw, dt, gFilteredV, gFilteredW);
        }

        ivKinematics(gFilteredV, gFilteredW, vRightTraj, vLeftTraj, wheelLim);

        uint32_t nowMicros = micros();
        float dtEnc = (gLastEncMicros > 0) ? ((nowMicros - gLastEncMicros) * 1e-6f) : dt;
        gLastEncMicros = nowMicros;
        if (dtEnc < 0.005f || dtEnc > 0.15f) dtEnc = dt;

        noInterrupts();
        long cntR = gEncR; gEncR = 0;
        long cntL = gEncL; gEncL = 0;
        interrupts();

        float vR_raw = velCalc(cntR, dtEnc);
        float vL_raw = velCalc(cntL, dtEnc);
        gFiltVR = 0.75f * vR_raw + 0.25f * gFiltVR;
        gFiltVL = 0.75f * vL_raw + 0.25f * gFiltVL;
        float vR = gFiltVR, vL = gFiltVL;

        float pwmR = gRightPid.calc(vRightTraj, vR, dtEnc);
        float pwmL = gLeftPid .calc(vLeftTraj,  vL, dtEnc);

        if      (pwmR >  PWM_DEADBAND) motor1(1,0,(int)fabsf(pwmR));
        else if (pwmR < -PWM_DEADBAND) motor1(0,1,(int)fabsf(pwmR));
        else                            motor1(0,0,0);

        if      (pwmL >  PWM_DEADBAND) motor2(0,1,(int)fabsf(pwmL));
        else if (pwmL < -PWM_DEADBAND) motor2(1,0,(int)fabsf(pwmL));
        else                            motor2(0,0,0);

        float w_enc = (vR - vL) / (2.0f * HALF_AXLE);
        gWEncF = 0.3f * w_enc + 0.7f * gWEncF;
        nowPhi = wrapPi(nowPhi + w_enc * dtEnc);
        float v_act = (vR + vL) * 0.5f;
        float ptOff = gCmd.useCam ? CAM_PT_OFFSET : C_DIST;
        nowX += (v_act * cosf(nowPhi) - w_enc * ptOff * sinf(nowPhi)) * dtEnc;
        nowY += (v_act * sinf(nowPhi) + w_enc * ptOff * cosf(nowPhi)) * dtEnc;

        // Đóng gói và gửi dữ liệu phản hồi Telemetry 50Hz qua UDP thẳng về PC
        bool refValid = (gCmd.startCircle || gCmd.startEight || (gCmd.startPaint && !gAligning));
        char refX[12], refY[12], refT[12];
        if (!refValid) { strcpy(refX, "nan"); strcpy(refY, "nan"); strcpy(refT, "nan"); }
        else {
            snprintf(refX, sizeof(refX), "%.2f", gTraj.xOut);
            snprintf(refY, sizeof(refY), "%.2f", gTraj.yOut);
            snprintf(refT, sizeof(refT), "%.4f", gTraj.thetaRef);
        }

        uint8_t flags = (refValid ? 1 : 0) | (gCmd.useCam ? 2 : 0) | (gAligning ? 4 : 0) | ((gCtrlType & 7) << 3);

        char telemStr[220];
        snprintf(telemStr, sizeof(telemStr),
            "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%lu,%.4f,%s,%s,%s,%.2f,%.3f,%u\n",
            nowX, nowY, vR, vL, vRightTraj, vLeftTraj,
            (unsigned long)millis(), nowPhi, refX, refY, refT,
            gFilteredV, gFilteredW, (unsigned)flags);

        if (gHasClient) {
            gUdp.beginPacket(gClientIp, gClientPort);
            gUdp.print(telemStr);
            gUdp.endPacket();
        }
        Serial.print(telemStr);
    }
}
