/*
 * Slave_RF.ino — ONBOARD DUAL FEEDBACK CONTROL (Encoder Odometry + Camera Vision)
 * ==============================================================================
 * BẢN FULL ĐÃ VÁ:
 * 1. ENCODER: Lần 1 xuất phát tại tâm (0,0,0). Lần 2 trở đi tiếp tục tại điểm dừng.
 *    Quỹ đạo encCircle/encEight khởi động mềm từ điểm dừng nhập vào đường cong.
 * 2. CAMERA: Nhận toạ độ xuất phát tuyệt đối theo mắt Camera (gCam), không ép về 0.
 * 3. DỪNG XE (STOP): Khóa cứng PWM và Driver motor khi có lệnh Stop hoặc dừng chế độ.
 * ==============================================================================
 */
#include <SPI.h>
#include <nRF24L01.h>
#include <RF24.h>
#include <MPU6050_tockn.h>
#include <Wire.h>
#include <math.h>
#include <Preferences.h>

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

#define PIN_CE      4
#define PIN_CSN     5

// =================== THÔNG SỐ CƠ KHÍ VÀ ĐIỀU KHIỂN ===================
static const float WHEEL_R     = 3.4f;   // Bán kính bánh xe (cm)
static const float GEAR_RATIO  = 30.0f;  // Tỷ số hộp số
static const float C_DIST      = 4.0f;   // Khoảng cách tâm quay → điểm điều khiển (cm)
static const float HALF_AXLE   = 8.55f;  // Nửa trục hiệu dụng (cm) - hiệu chỉnh từ R đo 28.5/30 tại 9.0; PHẢI khớp C.HALF_AXLE trong Robotguide.m
static const float SAMPLE_TIME = 0.02f;  // Chu kỳ vòng điều khiển (s) = 50Hz
static const float ENC_PPR     = 11.0f;  
static const float ENC_RES     = 4.0f;   
static const float PWM_DEADBAND= 10.0f;  
static const float PWM_MAX     = 250.0f; 
static const int   MAX_PAINT_PTS  = 512;        // Cố định bộ đệm tĩnh 512 điểm, triệt tiêu phân mảnh Heap
static const float ALIGN_W_MAX = 1.2f;   
static const float ALIGN_KP    = 2.0f;   
static const float ALIGN_TOL   = 0.05f;  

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
static const float RAMP_TIME_S     = 1.5f;   // Thời gian khởi động mềm từ điểm dừng ra quỹ đạo
static const float WHEEL_SPEED_MAX = 60.0f;  // Đồng bộ 60 cm/s cho cả Encoder và Camera tránh bão hòa bánh khi cua gấp

static const bool  ENC_HEADING_FROM_GYRO = false;  
static const float CAM_KY_MAX        = 0.010f; 
static const float CAM_PHI_LAG_S     = 0.0f;   // 0: bù trễ chỉ làm MỘT chỗ (camera_server.py predict_lead). >0 sẽ cộng thêm góc dự báo lần 2
// Hợp nhất camera + encoder (bộ lọc bù): odometry lan truyền 50Hz, camera chỉ hiệu chỉnh dần mỗi khung.
// Góc camera (cặp marker rất gần nhau) nhiễu vài độ -> hệ số góc nhỏ, góc chủ yếu lấy từ encoder (encoder mode bám 0.5cm).
// Đặt CAM_FUSION = 0 để quay lại kiểu cũ (0.85 camera) khi cần so sánh A/B.
#define CAM_FUSION 0
static const float CAM_FUSE_K_POS    = 0.30f;
static const float CAM_FUSE_K_PHI    = 0.10f;  
static const float CAM_W_CORR_MAX    = 1.2f;   
static const float CAM_VCORR_FRAC    = 0.60f;  

static const float ENC_WHEEL_MAX         = 60.0f;  
static const bool  ENC_USE_FILTER        = false;  
static const bool  ENC_EIGHT_V_IS_OMEGA  = false;  

// ============================== ĐỊA CHỈ RF ============================
static const byte ADDR_RX[6] = "NODE1";  
static const byte ADDR_TX[6] = "NODE2";  

// ========================= CẤU TRÚC GÓI TIN RF ========================
struct CmdPacket   { bool stop, startCircle, startEight, startPaint, endPaint, useCam, camStarted; uint8_t ctrlType; };
extern CmdPacket   gCmd;
struct CamPacket   { float x, y, phi; };          // trạng thái nội bộ (float)
struct __attribute__((packed)) VwPacket { float v, w; }; // ID 8: setpoint trực tiếp từ PC/RL (cm/s, rad/s)
// ---- Gói trên sóng RF (nén int16, mọi gói <= 30 byte) ----
struct __attribute__((packed)) CamWire   { int16_t x, y, phi; };   // ID 7 : x,y [0.01 cm], phi [1e-4 rad] (6 byte, trước 12)
struct __attribute__((packed)) PaintWire { int16_t x, y; };        // ID 5 : điểm vẽ [0.01 cm] (4 byte, trước 16)

static const int16_t REF_INVALID = INT16_MIN;
// ID 6 (Slave->Master, 50Hz): đúng 30 byte. Bỏ 4 byte gain "live" (không ai dùng) + đổi x,y từ float sang int16 để thêm theta_ref, v_cmd, w_cmd
struct __attribute__((packed)) FeedPacket {
    int16_t  vRight, vLeft, vRightRef, vLeftRef;   // 0.01 cm/s
    int16_t  x, y;                                 // 0.01 cm
    int16_t  phi;                                  // 1e-4 rad
    int16_t  xRef, yRef, thRef;                    // 0.01 cm, 0.01 cm, 1e-4 rad (REF_INVALID khi không có tham chiếu)
    uint32_t tSlaveMs;                             // millis() lúc lấy mẫu
    int16_t  vCmd, wCmd;                           // lệnh sau bộ điều khiển ngoài: 0.01 cm/s, 1e-3 rad/s
    uint8_t  flags;                                // bit0 refValid | bit1 useCam | bit2 aligning | bit3-4 ctrlType(1..3)
    uint8_t  ramp_x200;                            // hệ số ramp 0..1 (x200)
};
static_assert(sizeof(FeedPacket) == 30, "FeedPacket must be 30 bytes");

// ID 2: cấu hình tĩnh gộp (quỹ đạo + gain bám ngoài + tham số PID thích nghi) = 22 byte, thay cho TrajGain(28)+Adapt(16)
struct __attribute__((packed)) CfgPacket {
    uint16_t r_x100, a_x100, b_x100, vel_x100;                 // cm, cm, cm, cm/s
    uint16_t kx_x1000, ky_x10000, kth_x1000;                   // gain nền Kx, Ky, Ktheta
    uint16_t adBx_x1000, adBth_x1000, adKi_x10000, adAlpha_x1000; // PID thích nghi: boost Kx/Ky, boost Ktheta, Ki, alpha
};
static_assert(sizeof(CfgPacket) <= 30, "CfgPacket overflows");

struct __attribute__((packed)) DualPidPacket {
    uint16_t kpL_x100, kiL_x100, kdL_x1000, nL_x100; 
    uint16_t kpR_x100, kiR_x100, kdR_x1000, nR_x100; 
    uint8_t  flags;                                  
};

struct RfFrame     { uint8_t id; uint8_t data[30]; };

// ========================= BỘ ĐIỀU KHIỂN PID ===========================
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

// ======================== BIẾN TRẠNG THÁI TOÀN CỤC =====================
// Tham số PID thích nghi (mặc định; MATLAB ghi đè qua RF id 9 trước mỗi lần Start)
static float gAdBx    = 0.720f;  // tăng tương đối tối đa cho Kx và Ky khi sai số lớn (kp1)
static float gAdBth   = 0.100f;  // tăng tương đối tối đa cho Ktheta khi sai số hướng lớn (kd1)
static float gAdKi0   = 0.048f;  // hệ số tích phân sai số ngang e_y (alpha_p)
static float gAdAlpha = 2.50f;   // độ dốc chuyển đổi (k0_adapt)
static const float AD_EX0  = 2.0f;   // cm   - thang chuẩn hoá e_x
static const float AD_EY0  = 2.0f;   // cm   - thang chuẩn hoá e_y
static const float AD_ETH0 = 0.20f;  // rad  - thang chuẩn hoá e_theta
static const float AD_IU_MAX = 0.25f;// rad/s - biên đóng góp tối đa của khâu tích phân

static uint8_t gCtrlType = 1;
static float gIntEx = 0.0f, gIntEy = 0.0f;
static float gPrevEx = 0.0f, gPrevEy = 0.0f;
static float gDeFiltX = 0.0f, gDeFiltY = 0.0f;

static float gCurrentKp = gAdaptKp0;
static float gCurrentKi = gAdaptKi0;
static float gCurrentKd = gAdaptKd0;
static float gCurrentN  = gAdaptN0;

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

static float nowX = 0, nowY = 0, nowPhi = 0;
static float vRightTraj = 0, vLeftTraj = 0;
static float gFilteredV = 0, gFilteredW = 0, gWEncF = 0;
static float gTrajDt = SAMPLE_TIME;
static float gHeadBias = 0.0f;

static float preXTraj = 0, preYTraj = 0;
static float gStartX = 0.0f, gStartY = 0.0f, gPhi0 = 0.0f, gStartPhi = 0.0f;

static float wrapPi(float a) { return atan2f(sinf(a), cosf(a)); }

static int16_t q100(float v) {
    long q = lroundf(v * 100.0f);
    if (q > 32700) q = 32700;
    if (q < -32700) q = -32700;
    return (int16_t)q;
}

static void ivKinematics(float v_cmd, float w_cmd, float &vR_ref, float &vL_ref, float wheelLim = WHEEL_SPEED_MAX) {
    vR_ref = v_cmd + HALF_AXLE * w_cmd;
    vL_ref = v_cmd - HALF_AXLE * w_cmd;
    vR_ref = constrain(vR_ref, -wheelLim, wheelLim);
    vL_ref = constrain(vL_ref, -wheelLim, wheelLim);
}

static inline float headTerm(float e) {
    return (fabsf(e) <= (float)M_PI_2) ? sinf(e) : (e > 0.0f ? 1.0f : -1.0f);
}

// Khoảng cách (cm) từ tâm trục bánh tới điểm camera đo (marker đỏ-trắng). Camera mode trước đây = 0 -> bộ điều khiển thấy lệch hướng
// giả atan(C*w/v) (~8-10deg trên vòng r=30, đúng bằng diag_heading_bias) và bẻ lái sai. CHỈNH theo diag_heading_bias_deg sau mỗi lần chạy.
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

static float gLastEx = 0.0f;
static float gExF    = 0.0f;   // gLastEx đã lọc thông thấp + vùng chết 2cm để nhiễu camera không làm đồng hồ giật
static inline float clockScale() {
#if !TRAJ_CLOCK_WAIT
    return 1.0f;
#else
    gExF += 0.1f * (gLastEx - gExF);
    float e = (fabsf(gExF) > 2.0f) ? (gExF - copysignf(2.0f, gExF)) : 0.0f;
    return constrain(1.0f - 0.06f * e, 0.3f, 1.1f);
#endif
}
// Hàm tính thời gian khởi động mềm thích nghi theo vận tốc v
static inline float getRampTime(float v) {
    if (v <= 15.0f) return 1.50f;
    return 1.50f + (v - 15.0f) * 0.10f;
}

// Pha quỹ đạo khi khởi động mềm: tốc độ pha tăng tuyến tính 0->1 trong ramp_time (tau = t^2/2T), sau đó tau = t - T/2.
static inline float rampTau(float t, float ramp_time = RAMP_TIME_S) {
    return (t < ramp_time) ? (t * t / (2.0f * ramp_time)) : (t - 0.5f * ramp_time);
}

// ===================== BỘ ĐIỀU KHIỂN ==========================
static void kanayamaController(
    float x_ref, float y_ref, float theta_ref,
    float v_ref, float w_ref,
    float x_now, float y_now, float theta_now,
    float ramp,
    float &v_cmd, float &w_cmd)
{
    float cosT = cosf(theta_now);
    float sinT = sinf(theta_now);

    float dx = x_ref - x_now;
    float dy = y_ref - y_now;
    float e_x =  cosT * dx + sinT * dy;
    gLastEx = e_x;
    float e_y = -sinT * dx + cosT * dy;
    float offAng = ptOffAng(v_ref, w_ref);
    float e_theta = wrapPi(theta_ref - theta_now - offAng);

    float err_scale = 0.25f + 0.75f * ramp;
    float e_x_scaled = e_x * err_scale;
    float e_y_scaled = e_y * err_scale;

    float v_corr_x = limVcorr(v_ref, gKanaKx * e_x_scaled);
    float v_raw = v_ref * cosf(offAng) * cosf(e_theta) + v_corr_x;
    float w_corr = v_ref * effKy() * e_y_scaled + gKanaKtheta * headTerm(e_theta);
    w_corr = constrain(w_corr, -(gCmd.useCam ? CAM_W_CORR_MAX : 1.80f), (gCmd.useCam ? CAM_W_CORR_MAX : 1.80f));
    float w_raw = w_ref + w_corr;

    float v_min = vFloor(v_ref, ramp, e_theta);
    v_cmd = constrain(v_raw, v_min, V_CMD_MAX);
    w_cmd = constrain(w_raw, -W_CMD_MAX, W_CMD_MAX);

    gCurrentKp = gKanaKx; gCurrentKi = 0.0f; gCurrentKd = gKanaKtheta; gCurrentN  = 0.0f;
}

static void adaptivePidController(
    float x_ref, float y_ref, float theta_ref,
    float v_ref, float w_ref,
    float x_now, float y_now, float theta_now,
    float dt, float ramp,
    float &v_cmd, float &w_cmd)
{
    float cosT = cosf(theta_now);
    float sinT = sinf(theta_now);

    float dx = x_ref - x_now;
    float dy = y_ref - y_now;
    float e_x =  cosT * dx + sinT * dy;
    gLastEx = e_x;
    float e_y = -sinT * dx + cosT * dy;
    float offAng = ptOffAng(v_ref, w_ref);
    float e_theta = wrapPi(theta_ref - theta_now - offAng);
    float e_norm = hypotf(e_x, e_y);

    float err_scale = 0.25f + 0.75f * ramp;
    float e_x_scaled = e_x * err_scale;
    float e_y_scaled = e_y * err_scale;

    // Gain thích nghi: gain nền (cùng bộ với Fixed PID) tăng dần theo từng sai số riêng (e_x, e_y, e_theta)
    float sx  = tanhf(gAdAlpha * fabsf(e_x)     / AD_EX0);
    float sy  = tanhf(gAdAlpha * fabsf(e_y)     / AD_EY0);
    float sth = tanhf(gAdAlpha * fabsf(e_theta) / AD_ETH0);
    float Kx_eff  = gKanaKx * (1.0f + gAdBx * sx);
    float Ky_eff  = effKy() * (1.0f + gAdBx * sy);
    if (gCmd.useCam) Ky_eff = fminf(Ky_eff, CAM_KY_MAX);
    float Kth_eff = gKanaKtheta * (1.0f + gAdBth * sth);
    float Ki_eff  = gAdKi0 / (1.0f + 0.1f * e_norm * e_norm);

    float dtTraj = (dt > 0.001f) ? dt : SAMPLE_TIME;
    float iMax = (gAdKi0 > 1e-4f) ? (AD_IU_MAX / gAdKi0) : 0.0f;   // đóng góp Ki*I tối đa AD_IU_MAX rad/s (trước đây chỉ 0.005)
    if (ramp >= 1.0f && e_norm < 3.0f) {
        gIntEy = constrain(gIntEy + e_y * dtTraj, -iMax, iMax);
    } else {
        gIntEy *= 0.80f;
    }

    float v_corr_x = limVcorr(v_ref, Kx_eff * e_x_scaled);
    float v_raw = v_ref * cosf(offAng) * cosf(e_theta) + v_corr_x;
    float w_corr = v_ref * Ky_eff * e_y_scaled + Kth_eff * headTerm(e_theta) + Ki_eff * gIntEy;
    w_corr = constrain(w_corr, -(gCmd.useCam ? CAM_W_CORR_MAX : 1.80f), (gCmd.useCam ? CAM_W_CORR_MAX : 1.80f));
    float w_raw = w_ref + w_corr;

    float v_min = vFloor(v_ref, ramp, e_theta);
    v_cmd = constrain(v_raw, v_min, V_CMD_MAX);
    w_cmd = constrain(w_raw, -W_CMD_MAX, W_CMD_MAX);

    gCurrentKp = Kx_eff; gCurrentKi = Ki_eff; gCurrentKd = Kth_eff; gCurrentN = 0.0f;
}

static void fixedPidController(
    float x_ref, float y_ref, float theta_ref,
    float v_ref, float w_ref,
    float x_now, float y_now, float theta_now,
    float dt, float ramp,
    float &v_cmd, float &w_cmd)
{
    float cosT = cosf(theta_now);
    float sinT = sinf(theta_now);

    float dx = x_ref - x_now;
    float dy = y_ref - y_now;
    float e_x =  cosT * dx + sinT * dy;
    gLastEx = e_x;
    float e_y = -sinT * dx + cosT * dy;
    float offAng = ptOffAng(v_ref, w_ref);
    float e_theta = wrapPi(theta_ref - theta_now - offAng);
    float e_norm = hypotf(e_x, e_y);

    float err_scale = 0.25f + 0.75f * ramp;
    float e_x_scaled = e_x * err_scale;
    float e_y_scaled = e_y * err_scale;

    float Kx_eff  = gKanaKx; float Ky_eff  = effKy(); float Kth_eff = gKanaKtheta;
    float Ki_eff  = gAdaptKi0; float N_eff   = gAdaptN0;
    float Kd_eff  = gAdaptKd0;

    float dtTraj = (dt > 0.001f) ? dt : SAMPLE_TIME;
    if (ramp >= 1.0f && e_norm < 3.0f) {
        gIntEy = constrain(gIntEy + e_y * dtTraj, -0.5f, 0.5f);
    } else {
        gIntEy *= 0.80f;
    }

    // Khâu vi phân có lọc thông thấp tần số cao N cho sai số hướng
    float fd_th = (Kd_eff * headTerm(e_theta) - gDeFiltY) * N_eff;
    gDeFiltY += dtTraj * fd_th;
    float d_term = gDeFiltY;

    float v_corr_x = limVcorr(v_ref, Kx_eff * e_x_scaled);
    float v_raw = v_ref * cosf(offAng) * cosf(e_theta) + v_corr_x;
    float w_corr = v_ref * Ky_eff * e_y_scaled + Kth_eff * headTerm(e_theta) + Ki_eff * gIntEy + d_term;
    w_corr = constrain(w_corr, -(gCmd.useCam ? CAM_W_CORR_MAX : 1.80f), (gCmd.useCam ? CAM_W_CORR_MAX : 1.80f));
    float w_raw = w_ref + w_corr;

    float v_min = vFloor(v_ref, ramp, e_theta);
    v_cmd = constrain(v_raw, v_min, V_CMD_MAX);
    w_cmd = constrain(w_raw, -W_CMD_MAX, W_CMD_MAX);

    gCurrentKp = Kx_eff; gCurrentKi = Ki_eff; gCurrentKd = Kd_eff; gCurrentN  = N_eff;
}

static void robustAdaptiveController(
    float x_ref, float y_ref, float theta_ref,
    float v_ref, float w_ref,
    float x_now, float y_now, float theta_now,
    float dt, float ramp,
    float &v_cmd, float &w_cmd)
{
    float cosT = cosf(theta_now);
    float sinT = sinf(theta_now);

    float dx = x_ref - x_now;
    float dy = y_ref - y_now;
    float e_x =  cosT * dx + sinT * dy;
    gLastEx = e_x;
    float e_y = -sinT * dx + cosT * dy;
    float offAng = ptOffAng(v_ref, w_ref);
    float e_theta = wrapPi(theta_ref - theta_now - offAng);

    // Vùng chết chống nhiễu tối ưu từ Simulink (ROBUST_DB = 0.2812 cm, 0.02 rad)
    float ex_f = (fabsf(e_x) > 0.2812f) ? copysignf(fabsf(e_x) - 0.2812f, e_x) : 0.0f;
    float ey_f = (fabsf(e_y) > 0.2812f) ? copysignf(fabsf(e_y) - 0.2812f, e_y) : 0.0f;
    float eth_f = (fabsf(e_theta) > 0.02f) ? copysignf(fabsf(e_theta) - 0.02f, e_theta) : 0.0f;
    float ef_norm = hypotf(ex_f, ey_f);

    float err_scale = 0.25f + 0.75f * ramp;
    float ex_scaled = ex_f * err_scale;
    float ey_scaled = ey_f * err_scale;

    float sx  = tanhf(gAdAlpha * fabsf(ex_f) / AD_EX0);
    float sy  = tanhf(gAdAlpha * fabsf(ey_f) / AD_EY0);
    float sth = tanhf(gAdAlpha * fabsf(eth_f) / AD_ETH0);
    float Kx_eff  = gKanaKx * (1.0f + gAdBx * sx);
    float Ky_eff  = effKy() * (1.0f + gAdBx * sy);
    if (gCmd.useCam) Ky_eff = fminf(Ky_eff, CAM_KY_MAX);
    // Bù độ cong quỹ đạo bền vững (ROBUST_WR = 0.0384)
    float Kth_eff = gKanaKtheta * (1.0f + gAdBth * sth) + 0.0384f * fabsf(w_ref);
    float Ki_eff  = gAdKi0 / (1.0f + 0.1f * ef_norm * ef_norm);

    float dtTraj = (dt > 0.001f) ? dt : SAMPLE_TIME;
    float iMax = (gAdKi0 > 1e-4f) ? (AD_IU_MAX / gAdKi0) : 0.0f;
    if (ramp >= 1.0f && ef_norm < 3.0f) {
        gIntEy = constrain(gIntEy + ey_f * dtTraj, -iMax, iMax);
    } else {
        gIntEy *= 0.80f;
    }

    float v_corr_x = limVcorr(v_ref, Kx_eff * ex_scaled);
    float v_raw = v_ref * cosf(offAng) * cosf(e_theta) + v_corr_x;
    float w_corr = v_ref * Ky_eff * ey_scaled + Kth_eff * headTerm(e_theta) + Ki_eff * gIntEy;
    w_corr = constrain(w_corr, -(gCmd.useCam ? CAM_W_CORR_MAX : 1.80f), (gCmd.useCam ? CAM_W_CORR_MAX : 1.80f));
    float w_raw = w_ref + w_corr;

    float v_min = vFloor(v_ref, ramp, e_theta);
    v_cmd = constrain(v_raw, v_min, V_CMD_MAX);
    w_cmd = constrain(w_raw, -W_CMD_MAX, W_CMD_MAX);

    gCurrentKp = Kx_eff; gCurrentKi = Ki_eff; gCurrentKd = Kth_eff; gCurrentN = 0.0f;
}

static bool gTrajFirst = true;
static void legacyPointLaw(float xRef, float yRef, float dt, float &v_cmd, float &w_cmd) {
    float vx = 0.0f, vy = 0.0f;
    if (!gTrajFirst && dt > 1e-4f) {
        vx = (xRef - preXTraj) / dt;
        vy = (yRef - preYTraj) / dt;
    }
    gTrajFirst = false;
    float ux = vx + (xRef - nowX);
    float uy = vy + (yRef - nowY);
    preXTraj = xRef; preYTraj = yRef;
    v_cmd = ux * cosf(nowPhi) + uy * sinf(nowPhi);
    w_cmd = (-ux * sinf(nowPhi) + uy * cosf(nowPhi)) / C_DIST;
}

static void slewRateAndEMA(float v_raw, float w_raw, float dt, float &v_filt, float &w_filt) {
    float dv_max = V_ACCEL_MAX * dt;
    float dw_max = W_ACCEL_MAX * dt;
    float v_slewed = v_filt + constrain(v_raw - v_filt, -dv_max, dv_max);
    float w_slewed = w_filt + constrain(w_raw - w_filt, -dw_max, dw_max);
    v_filt = EMA_ALPHA_V * v_slewed + (1.0f - EMA_ALPHA_V) * v_filt;
    w_filt = EMA_ALPHA_W * w_slewed + (1.0f - EMA_ALPHA_W) * w_filt;
}

// ===================== SINH QUỸ ĐẠO ========================
struct TrajState {
    float r=30.0f, a=30.0f, b=30.0f, v=10.0f;
    float trajTimer=0, lineTimer=0;
    float xOut=0, yOut=0;
    float thetaRef=0;
    float vRef=0, wRef=0;
    float curRamp=1.0f;

    // VÒNG TRÒN ENCODER: Khởi động mềm từ điểm dừng (gStartX, gStartY) nhập mượt ra vành
    void encCircle(float t) {
        float r_time = getRampTime(v);
        float w = (fabsf(r) > 1e-4f) ? (v / r) : 0.0f;
        float phi = w * rampTau(t, r_time);
        float x_circ = r * cosf(phi);
        float y_circ = r * sinf(phi);

        curRamp = (t < r_time) ? (t / r_time) : 1.0f;
        xOut = gStartX + (x_circ - gStartX) * curRamp;
        yOut = gStartY + (y_circ - gStartY) * curRamp;
        float th_traj = wrapPi(phi + (w >= 0.0f ? (float)M_PI_2 : -(float)M_PI_2));
        if (curRamp < 1.0f) {
            thetaRef = wrapPi(gStartPhi + wrapPi(th_traj - gStartPhi) * curRamp);
        } else {
            thetaRef = th_traj;
        }
        vRef = v * curRamp; 
        wRef = w * curRamp;
        trajTimer += gTrajDt * clockScale();
    }

    // SỐ 8 ENCODER: Khởi động mềm từ điểm dừng
    void encEight(float t) {
        float r_time = getRampTime(v);
        float wf  = ENC_EIGHT_V_IS_OMEGA ? v : ((fabsf(a) > 1e-4f) ? (v / a) : 0.0f);
        float phi = wf * rampTau(t, r_time);
        float x_t = a * sinf(phi);
        float y_t = (b / 2.0f) * sinf(2.0f * phi);
        float dx  = a * wf * cosf(phi);
        float dy  = b * wf * cosf(2.0f * phi);
        float ddx = -a * wf * wf * sinf(phi);
        float ddy = -2.0f * b * wf * wf * sinf(2.0f * phi);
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

    // VÒNG TRÒN CAMERA: Khởi động từ vị trí camera phát hiện
    void circle(float t) {
        float r_time = getRampTime(v);
        float w = (fabsf(r) > 1e-4f) ? (v / r) : 0.0f;
        float phi = gPhi0 + w * rampTau(t, r_time);
        float x_target = r * cosf(phi);
        float y_target = r * sinf(phi);

        curRamp = (t < r_time) ? (t / r_time) : 1.0f;
        xOut = gStartX + (x_target - gStartX) * curRamp;
        yOut = gStartY + (y_target - gStartY) * curRamp;
        float th_traj = wrapPi(phi + (float)M_PI_2);
        if (curRamp < 1.0f) {
            thetaRef = wrapPi(gStartPhi + wrapPi(th_traj - gStartPhi) * curRamp);
        } else {
            thetaRef = th_traj;
        }
        vRef = v * curRamp;
        wRef = w * curRamp;
        trajTimer += gTrajDt * clockScale();
    }

    // SỐ 8 CAMERA
    void eight(float t) {
        float r_time = getRampTime(v);
        float w_fund = (fabsf(a) > 1e-4f) ? (v / a) : 0.0f;
        float phi = w_fund * rampTau(t, r_time);
        float x_target = a * sinf(phi);
        float y_target = (b / 2.0f) * sinf(2.0f * phi);
        float dx  = a * w_fund * cosf(phi);
        float dy  = b * w_fund * cosf(2.0f * phi);
        float ddx = -a * w_fund * w_fund * sinf(phi);
        float ddy = -2.0f * b * w_fund * w_fund * sinf(2.0f * phi);
        float v_sq = dx * dx + dy * dy;

        curRamp = (t < r_time) ? (t / r_time) : 1.0f;
        xOut = gStartX + (x_target - gStartX) * curRamp;
        yOut = gStartY + (y_target - gStartY) * curRamp;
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
            xOut = (numPts > 0) ? pts[numPts-1][0] : 0;
            yOut = (numPts > 0) ? pts[numPts-1][1] : 0;
            vRef = 0; wRef = 0; curRamp = 1.0f;
            return;
        }
        float x1 = pts[idx][0],   y1 = pts[idx][1];
        float x2 = pts[idx+1][0], y2 = pts[idx+1][1];
        float s   = sqrtf(powf(x2-x1,2) + powf(y2-y1,2));
        float dur = (s > 0) ? s / v : 0.001f;
        float t2  = t1 / dur;
        xOut = x1 + (x2-x1)*t2; yOut = y1 + (y2-y1)*t2;
        thetaRef = atan2f(y2 - y1, x2 - x1);
        curRamp = (t1 < RAMP_TIME_S && idx == 0) ? (t1 / RAMP_TIME_S) : 1.0f;
        vRef = v * curRamp;
        wRef = 0;
        lineTimer += gTrajDt;
        if (t1 >= dur) { idx++; lineTimer = 0; }
    }
} gTraj;

static void runOuterController(float ramp, float dt, float &v, float &w) {
    if (gCtrlType == 1) {
        fixedPidController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef,
                           nowX, nowY, nowPhi, dt, ramp, v, w);
    } else if (gCtrlType == 2) {
        adaptivePidController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef,
                              nowX, nowY, nowPhi, dt, ramp, v, w);
    } else if (gCtrlType == 3) {
        robustAdaptiveController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef,
                                 nowX, nowY, nowPhi, dt, ramp, v, w);
    } else if (gCtrlType == 4) {
        kanayamaController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef,
                           nowX, nowY, nowPhi, ramp, v, w);
    } else {
        fixedPidController(gTraj.xOut, gTraj.yOut, gTraj.thetaRef, gTraj.vRef, gTraj.wRef,
                           nowX, nowY, nowPhi, dt, ramp, v, w);
    }
}

// ============ KHỞI TẠO ĐỐI TƯỢNG ============
RF24    gRF(PIN_CE, PIN_CSN);
MPU6050 gMpu(Wire);
bool    gMpuOk = false;
RfFrame gFrame;

CmdPacket      gCmd      = {};
DualPidPacket  gDualPid  = {};
CamPacket      gCam      = {};
VwPacket       gVw       = {};
bool           gVwActive = false;

PidCtrl gRightPid = {16.822f, 42.609f, 1.360f, 26.788f};
PidCtrl gLeftPid  = {21.091f, 43.548f, 2.160f, 26.788f};
static float gGyroOffset = 0.0f;

volatile long gEncR=0, gEncL=0;
bool gRunning = false;

float         gPaintPts[MAX_PAINT_PTS][2]; // Bộ đệm tĩnh an toàn, không phân mảnh Heap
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

struct { double now=0, previous=0, delta=0; } velTime;

static uint32_t gLastCmdMs = 0;
static uint32_t gLastVwMs  = 0;
static const uint32_t VW_WATCHDOG_MS = 300; // Watchdog an toàn 300ms cho lệnh (v,w) từ PC
static float    gFiltVR = 0, gFiltVL = 0;
static uint32_t gLastEncMicros = 0;

// [CỜ QUẢN LÝ KHỞI TẠO ENCODER]: Lần 1 = (0,0,0), Lần 2 tiếp tục vị trí dừng
static bool gEncPoseInit = false;

static void encPoseOnStart() {
    if (gMpuOk) gMpu.update();
    if (!gEncPoseInit) {
        nowX = 0.0f; 
        nowY = 0.0f; 
        nowPhi = 0.0f;
        if (gMpuOk) gGyroOffset = -gMpu.getAngleZ() * ((float)M_PI / 180.0f);
        gEncPoseInit = true; // Đánh dấu đã qua lần khởi tạo đầu tiên
    }
    // Ở các lần chạy tiếp theo: giữ nguyên toạ độ nowX, nowY, nowPhi tại điểm dừng
}

static const float DRAW_END_TOL    = 1.5f;
static const float DRAW_END_HOLD_S = 1.5f;
static float gDrawHold = 0.0f;
static float gAlignT   = 0.0f;
static const float ALIGN_TIMEOUT_S = 6.0f;
static bool  gDrawDone = false;

static void finishDraw() {
    motorsStop();
    vRightTraj = 0; vLeftTraj = 0;
    gFilteredV = 0; gFilteredW = 0;
    gRightPid.reset(); gLeftPid.reset();
    gRunning = false; gDrawDone = true;
}

static bool gCamNeedInit = false;

void IRAM_ATTR isrEncA1() { gEncL += (digitalRead(PIN_ENC_A1)==digitalRead(PIN_ENC_B1))? 1:-1; }
void IRAM_ATTR isrEncB1() { gEncL += (digitalRead(PIN_ENC_A1)!=digitalRead(PIN_ENC_B1))? 1:-1; }
void IRAM_ATTR isrEncA2() { gEncR += (digitalRead(PIN_ENC_A2)==digitalRead(PIN_ENC_B2))? 1:-1; }
void IRAM_ATTR isrEncB2() { gEncR += (digitalRead(PIN_ENC_A2)!=digitalRead(PIN_ENC_B2))? 1:-1; }

static bool gListening = false;

// FEED_NOACK=1: Feed gửi kiểu "không chờ ACK" -> không bao giờ bị chặn vòng điều khiển bởi retry (mặc định RF24 có thể chặn ~22 ms). Gói rớt thì gói 20 ms sau thay thế.
#define FEED_NOACK 1
static void sendRF(uint8_t id, void* src, size_t sz, bool noAck = false) {
    gRF.stopListening();
    gListening = false;
    gFrame.id = id;
    memcpy(gFrame.data, src, sz);
    gRF.write(&gFrame, sizeof(gFrame), noAck);
}

static void beep(int n, int ms=200) {
    for (int i=0; i<n; i++) {
        digitalWrite(PIN_BUZZER,1); delay(ms);
        digitalWrite(PIN_BUZZER,0); delay(ms);
    }
}

// [HÀM DỪNG XE TRIỆT ĐỂ]: Không xóa toạ độ về 0 để giữ điểm dừng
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
    gCamNeedInit     = false; gDrawDone = false; gDrawHold = 0.0f;
    vRightTraj       = 0; vLeftTraj       = 0;
    gFilteredV       = 0; gFilteredW      = 0;
    gWEncF           = 0;
    gFiltVR          = 0; gFiltVL         = 0;
    gLastEncMicros   = 0;
    gVwActive        = false; gVw         = {};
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

static void camStartInit() {
    gRightPid.reset(); gLeftPid.reset();
    gFilteredV = 0; gFilteredW = 0;
    gIntEx = 0; gIntEy = 0; gPrevEx = 0; gPrevEy = 0; gDeFiltX = 0; gDeFiltY = 0; gKanaIntEy = 0;
    noInterrupts(); gEncR = 0; gEncL = 0; interrupts();
    velTime.previous = millis() / 1000.0;
    gLastEncMicros = 0;
    gTraj.trajTimer = 0.0f; gTraj.lineTimer = 0.0f;
    gTrajFirst = true;
    gLastEx = 0.0f; gExF = 0.0f;

    // Vị trí xuất phát Camera neo chuẩn xác theo điểm Camera phát hiện
    gStartX = nowX; gStartY = nowY; gStartPhi = nowPhi;
    float d0 = hypotf(nowX, nowY);
    if (d0 >= 3.0f && fabsf(gTraj.r) > 1e-4f) {
        gPhi0 = atan2f(nowY, nowX);
    } else {
        gPhi0 = wrapPi(nowPhi - (float)M_PI_2);
    }

    gTraj.xOut = gStartX; gTraj.yOut = gStartY;
    preXTraj = gStartX; preYTraj = gStartY;
    gTraj.thetaRef = nowPhi; gTraj.vRef = 0.0f; gTraj.wRef = 0.0f; gTraj.curRamp = 0.0f;
    gAligning = false;
    gCamNeedInit = false;
}

static void receiveRF() {
    if (!gListening) {
        gRF.startListening();
        gListening = true;
    }
    if (!gRF.available()) return;
    gRF.read(&gFrame, sizeof(gFrame));
    switch (gFrame.id) {
        case 1: {
            const CmdPacket prev = gCmd;
            memcpy(&gCmd, gFrame.data, sizeof(gCmd));
            if (gCmd.ctrlType >= 1 && gCmd.ctrlType <= 4) {
                gCtrlType = gCmd.ctrlType;
            }
            gLastCmdMs = millis();

            // Lệnh STOP tường minh -> dừng xe và xóa toàn bộ trạng thái (kể cả điểm vẽ)
            if (gCmd.stop) {
                doStop();
                gVwActive = false;
                return;
            }

            // Bắt đầu thu thập điểm vẽ (PAINT): xóa điểm cũ
            if (gCmd.endPaint && !prev.endPaint) {
                gPaintTotal = 0; gPaintIdx = 0;
                gTraj.lineTimer = 0; gTraj.trajTimer = 0;
            }

            // Gói không bật chế độ chạy nào (PAINT, ENDPAINT, ENCODER, CAMERA, STARTCAM, CTRL...):
            // trước đây gói nào cũng gọi doStop() nên ENDPAINT/CAMERA/STARTCAM xóa sạch điểm vẽ -> Draw không chạy được.
            // Giờ chỉ dừng xe nếu đang chạy một quỹ đạo, TUYỆT ĐỐI không xóa điểm vẽ.
            if (!gCmd.startCircle && !gCmd.startEight && !gCmd.startPaint) {
                if (!gVwActive) {
                    if (gRunning) { doStop(); }
                    else          { motorsStop(); }
                }
                return;
            }
            const bool newPaint = gCmd.startPaint  && (!prev.startPaint  || (!gRunning && !gDrawDone));
            const bool newTraj  = (gCmd.startCircle && (!prev.startCircle || !gRunning)) ||
                                  (gCmd.startEight  && (!prev.startEight  || !gRunning));

            if (newPaint) {
                gPaintIdx = 0; gTraj.lineTimer = 0; gTraj.trajTimer = 0;
                gRightPid.reset(); gLeftPid.reset();
                gFilteredV = 0; gFilteredW = 0;
                gIntEx = 0; gIntEy = 0; gPrevEx = 0; gPrevEy = 0; gDeFiltX = 0; gDeFiltY = 0; gKanaIntEy = 0;
                noInterrupts(); gEncR = 0; gEncL = 0; interrupts();
                velTime.previous = millis() / 1000.0;
                gLastEncMicros = 0;
                gTrajFirst = true; gDrawHold = 0.0f; gDrawDone = false;
                gAligning = false; gAlignTargetSet = false;
                if (!gCmd.useCam) encPoseOnStart(); else gCamNeedInit = true;
                preXTraj = nowX; preYTraj = nowY;
                if (gPaintTotal >= 2) gRunning = true;
            }

            if (newTraj) {
                gRightPid.reset(); gLeftPid.reset();
                gFilteredV = 0; gFilteredW = 0;
                gIntEx = 0; gIntEy = 0; gPrevEx = 0; gPrevEy = 0; gDeFiltX = 0; gDeFiltY = 0; gKanaIntEy = 0;
                noInterrupts(); gEncR = 0; gEncL = 0; interrupts();
                velTime.previous = millis() / 1000.0;
                gLastEncMicros = 0;
                gTraj.trajTimer = 0.0f;
                gTraj.lineTimer = 0.0f;
                gTrajFirst = true;
                gLastEx = 0.0f; gExF = 0.0f;

                if (!gCmd.useCam) {
                    // CHẾ ĐỘ ENCODER: Lần 1 gán (0,0,0), Lần 2 giữ nguyên điểm vừa dừng
                    encPoseOnStart();
                    gStartX = nowX; 
                    gStartY = nowY;
                    gStartPhi = nowPhi;
                    gPhi0   = 0.0f;
                    gAligning = false; 
                    gAlignTargetSet = false;
                    gTraj.xOut = nowX; 
                    gTraj.yOut = nowY;
                } else {
                    // CHẾ ĐỘ CAMERA: Nhận vị trí thực tế mắt camera đo được
                    nowX = gCam.x;
                    nowY = gCam.y;
                    nowPhi = gCam.phi;
                    gStartX = nowX;
                    gStartY = nowY;
                    gStartPhi = nowPhi;
                    float d0 = hypotf(nowX, nowY);
                    if (d0 >= 3.0f && fabsf(gTraj.r) > 1e-4f) {
                        gPhi0 = atan2f(nowY, nowX);
                    } else {
                        gPhi0 = wrapPi(nowPhi - (float)M_PI_2);
                    }
                    gTraj.xOut = nowX;
                    gTraj.yOut = nowY;
                    gCamNeedInit = false;
                }
                preXTraj = gTraj.xOut;
                preYTraj = gTraj.yOut;
                gTraj.thetaRef = nowPhi;
                gTraj.vRef = 0.0f;
                gTraj.wRef = 0.0f;
                gTraj.curRamp = 0.0f;

                gRunning = true;
            }
        } break;
        case 2: {
            CfgPacket c;
            memcpy(&c, gFrame.data, sizeof(c));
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
            memcpy(&dp, gFrame.data, sizeof(dp));
            float kpL = dp.kpL_x100 * 0.01f;
            float kiL = dp.kiL_x100 * 0.01f;
            float kdL = dp.kdL_x1000 * 0.001f;
            float nL  = dp.nL_x100 * 0.01f;
            float kpR = dp.kpR_x100 * 0.01f;
            float kiR = dp.kiR_x100 * 0.01f;
            float kdR = dp.kdR_x1000 * 0.001f;
            float nR  = dp.nR_x100 * 0.01f;
            if (kpL > 0.1f) gLeftPid.setGains(kpL, kiL, kdL, nL);
            if (kpR > 0.1f) gRightPid.setGains(kpR, kiR, kdR, nR);
            beep(1, 35);
            break;
        }
        case 5: {
            PaintWire pw;
            memcpy(&pw, gFrame.data, sizeof(pw));
            if (gCmd.endPaint) paintAdd(pw.x * 0.01f, pw.y * 0.01f);
        } break;
        case 7:
            if (gCmd.useCam) {
                CamWire cw;
                memcpy(&cw, gFrame.data, sizeof(cw));
                gCam.x = cw.x * 0.01f; gCam.y = cw.y * 0.01f; gCam.phi = cw.phi * 1e-4f;
                gCam.phi = wrapPi(gCam.phi + gWEncF * CAM_PHI_LAG_S);

                if (!gRunning) {
                    nowX   = gCam.x;
                    nowY   = gCam.y;
                    nowPhi = gCam.phi;
                } else {
                    float dCam = hypotf(gCam.x - nowX, gCam.y - nowY);
                    if (dCam < 25.0f) {
#if CAM_FUSION
                        nowX   += CAM_FUSE_K_POS * (gCam.x - nowX);
                        nowY   += CAM_FUSE_K_POS * (gCam.y - nowY);
                        nowPhi  = wrapPi(nowPhi + CAM_FUSE_K_PHI * wrapPi(gCam.phi - nowPhi));
#else
                        nowX   = 0.15f * nowX   + 0.85f * gCam.x;
                        nowY   = 0.15f * nowY   + 0.85f * gCam.y;
                        nowPhi = wrapPi(nowPhi + 0.85f * wrapPi(gCam.phi - nowPhi));
#endif
                    } else {
                        nowX   = gCam.x;
                        nowY   = gCam.y;
                        nowPhi = gCam.phi;
                    }
                }
                if (gRunning && gCamNeedInit) {
                    nowX = gCam.x; nowY = gCam.y; nowPhi = gCam.phi;
                    camStartInit();
                }
                gLastCmdMs = millis();
            }
            break;
        case 8: {
            // Setpoint trực tiếp (v_cmd [cm/s], w_cmd [rad/s]) từ bộ điều khiển PC/RL
            if (gCmd.stop) break;
            VwPacket vw;
            memcpy(&vw, gFrame.data, sizeof(vw));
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

void setup() {
    Serial.begin(115200);
    int outPins[] = {PIN_EN_A,PIN_EN_B,PIN_IN1,PIN_IN2,PIN_IN3,PIN_IN4,PIN_LED,PIN_BUZZER};
    for (int p : outPins) { pinMode(p,OUTPUT); digitalWrite(p,0); }
    motorsStop();

    gRF.begin();
    gRF.setPALevel(RF24_PA_LOW);
    gRF.setDataRate(RF24_2MBPS);   // 2 Mbps: nửa thời gian trên sóng so với 1 Mbps (PHẢI giống Master)
    gRF.setRetries(2, 5);          // ARD 750us x 5 lần: chặn tối đa ~4 ms thay vì ~22 ms mặc định
    gRF.enableDynamicAck();        // cho phép write(...,noAck=true) của gói Feed
    gRF.openWritingPipe(ADDR_TX);
    gRF.openReadingPipe(1, ADDR_RX);
    gRF.startListening();
    gListening = true;

    Wire.setPins(PIN_SDA, PIN_SCL); Wire.begin();
    int encPins[] = {PIN_ENC_A1,PIN_ENC_B1,PIN_ENC_A2,PIN_ENC_B2};
    for (int p : encPins) pinMode(p, INPUT);
    attachInterrupt(digitalPinToInterrupt(PIN_ENC_A1), isrEncA1, CHANGE);
    attachInterrupt(digitalPinToInterrupt(PIN_ENC_B1), isrEncB1, CHANGE);
    attachInterrupt(digitalPinToInterrupt(PIN_ENC_A2), isrEncA2, CHANGE);
    attachInterrupt(digitalPinToInterrupt(PIN_ENC_B2), isrEncB2, CHANGE);

    Wire.beginTransmission(0x68);
    byte mpuErr = Wire.endTransmission();
    if (mpuErr == 0) {
        gMpu.begin();
        gMpu.calcGyroOffsets(false);
        gMpuOk = true;
    } else {
        gMpuOk = false;
    }
    gCmd = {};
    beep(1, 400);
}

void loop() {
    receiveRF();

    // KHÓA CỨNG ĐỘNG CƠ LIÊN TỤC KHI KHÔNG CHẠY
    if (!gRunning || gCmd.stop) {
        motorsStop();
        vRightTraj = 0; vLeftTraj = 0;
        gFilteredV = 0; gFilteredW = 0;
        return;
    }

    bool camReady = gCmd.useCam && gCmd.camStarted;
    if (!gVwActive && gCmd.useCam && !camReady) {
        motorsStop();
        vRightTraj = 0; vLeftTraj = 0;
        return;
    }

    // Watchdog 300ms cho chế độ điều khiển từ xa (v_cmd, w_cmd)
    if (gVwActive && (millis() - gLastVwMs > VW_WATCHDOG_MS)) {
        gVw.v = 0.0f; gVw.w = 0.0f;
        gVwActive = false;
        gRunning = false;
        motorsStop();
        vRightTraj = 0; vLeftTraj = 0;
        gFilteredV = 0; gFilteredW = 0;
        return;
    }

    // Tự động ngắt an toàn nếu mất tín hiệu Camera/RF quá 500ms
    if (!gVwActive && gCmd.useCam && gRunning && (millis() - gLastCmdMs > 500)) {
        motorsStop();
        vRightTraj = 0; vLeftTraj = 0;
        gFilteredV = 0; gFilteredW = 0;
        gVwActive  = false;
        return;
    }

    velTime.now = millis() / 1000.0;
    if (velTime.now - velTime.previous >= SAMPLE_TIME && gRunning) {
        velTime.delta    = velTime.now - velTime.previous;
        velTime.previous = velTime.now;
        float dt = (float)velTime.delta;
        gTrajDt = constrain(dt, 0.005f, 0.1f);

        if (!gVwActive && gCmd.useCam && gCamNeedInit) {
            motorsStop(); vRightTraj = 0; vLeftTraj = 0;
            return;
        }

        const bool encMode  = !gCmd.useCam;
        const bool drawMode = gCmd.startPaint;
        const bool  bypassFilter = drawMode || (encMode && !ENC_USE_FILTER);
        const float wheelLim     = ENC_WHEEL_MAX; // 60.0f cho tat ca cac che do tranh bao hoa vanh banh khi re

        float v_cmd_raw = 0, w_cmd_raw = 0;

        if (gAligning) {
            if (!gAlignTargetSet) {
                gAligning = false;
            } else {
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
        }
        else if (gVwActive) {
            v_cmd_raw = gVw.v;
            w_cmd_raw = gVw.w;
        }
        else if (gCmd.startCircle || gCmd.startEight || gCmd.startPaint) {
            if (drawMode) {
                if (gPaintTotal >= 2 && gPaintIdx >= gPaintTotal - 1) {
                    gDrawHold += dt;
                    float dEnd = hypotf((float)gPaintPts[gPaintTotal-1][0] - nowX, (float)gPaintPts[gPaintTotal-1][1] - nowY);
                    if (dEnd < DRAW_END_TOL || gDrawHold > DRAW_END_HOLD_S) { finishDraw(); return; }
                } else gDrawHold = 0.0f;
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
        float vR = gFiltVR;
        float vL = gFiltVL;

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
        if (!gCmd.useCam) {
            if (gMpuOk && ENC_HEADING_FROM_GYRO) {
                gMpu.update();
                nowPhi = wrapPi(gMpu.getAngleZ() * ((float)M_PI / 180.0f) + gGyroOffset);
            } else {
                nowPhi = wrapPi(nowPhi + w_enc * dtEnc);
            }
        } else {
            nowPhi = wrapPi(nowPhi + w_enc * dtEnc);
        }
        float v_act = (vR + vL) * 0.5f;
        if (!gCmd.useCam) {
            nowX += (v_act * cosf(nowPhi) - w_enc * C_DIST * sinf(nowPhi)) * dtEnc;
            nowY += (v_act * sinf(nowPhi) + w_enc * C_DIST * cosf(nowPhi)) * dtEnc;
        } else {
            nowX += (v_act * cosf(nowPhi) - w_enc * CAM_PT_OFFSET * sinf(nowPhi)) * dtEnc;
            nowY += (v_act * sinf(nowPhi) + w_enc * CAM_PT_OFFSET * cosf(nowPhi)) * dtEnc;
        }

        bool refValid = (gCmd.startCircle || gCmd.startEight || (gCmd.startPaint && !gAligning));
        FeedPacket feed;
        feed.vRight    = q100(vR);
        feed.vLeft     = q100(vL);
        feed.vRightRef = q100(vRightTraj);
        feed.vLeftRef  = q100(vLeftTraj);
        feed.x         = q100(nowX);
        feed.y         = q100(nowY);
        feed.phi       = (int16_t)lroundf(wrapPi(nowPhi) * 10000.0f);
        feed.xRef      = refValid ? q100(gTraj.xOut) : REF_INVALID;
        feed.yRef      = refValid ? q100(gTraj.yOut) : REF_INVALID;
        feed.thRef     = refValid ? (int16_t)lroundf(wrapPi(gTraj.thetaRef) * 10000.0f) : REF_INVALID;
        feed.tSlaveMs  = millis();
        feed.vCmd      = q100(gFilteredV);
        feed.wCmd      = (int16_t)constrain(lroundf(gFilteredW * 1000.0f), -32700, 32700);
        feed.flags     = (refValid ? 1 : 0) | (gCmd.useCam ? 2 : 0) | (gAligning ? 4 : 0) | ((gCtrlType & 7) << 3);
        feed.ramp_x200 = (uint8_t)constrain(lroundf(gTraj.curRamp * 200.0f), 0, 255);
        gRF.stopListening();
        sendRF(6, &feed, sizeof(feed), FEED_NOACK);
    }
}