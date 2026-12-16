# Control Theory, Safety Shield Feasibility & Multi-Loop Separation

This document addresses the formal control-theoretic properties of `mobile_robot_tracking_rl` (`v3.0`), specifically:
1. **Closed-form analytical feasibility** of the `Predictive Cone CBF` safety shield (zero QP-solver infeasibility risk).
2. **Time-scale and bandwidth separation** across the `50 Hz` wheel PID, `20 Hz` `DOB`, `MM2M` Residual PPO, `Spatial ILC`, and `Online Steering-Gain Calibration`.
3. **Scope & domain boundaries** for `Mobile_Robot_1` (`R = 0.034 m`, `L = 0.171 m`) vs multi-size AGV generalization.

---

## 1. Closed-Form Predictive Cone CBF (No QP Infeasibility)

Standard optimization-based CBFs formulate a Quadratic Program (QP) via `OSQP` or `CVXPY` at every timestep. Under high approach velocity toward a boundary paired with tight actuator bounds (`V_CMD_MIN = -0.10 m/s`, `dynamic_w_max(v)`), numerical QP solvers can fail with **infeasible status**, returning zero or stale commands.

In [`models/physics_residual_core.py`](../models/physics_residual_core.py), `apply_cbf_safety_shield()` avoids numerical QP solvers altogether by using a **closed-form analytical braking-cone projection** (`< 0.02 ms/step` deterministic worst-case latency):

1. **Delay-Compensated Pose & Predictive Arc:**
   - Current state $(x_{\text{obs}}, y_{\text{obs}}, \theta_{\text{obs}})$ is propagated forward by `BS_DELAY_COMP_S = 0.045 s` using `(v_prev, w_prev)` to obtain $(x_c, y_c, \theta_c)$.
   - Candidate control `(v_cand, w_cand)` is integrated along a circular arc over horizon `CBF_PRED_HORIZON_S = 0.22 s` to yield $(x_{\text{pred}}, y_{\text{pred}}, \theta_{\text{pred}})$.
2. **Braking-Cone Clearance Margin:**
   - Required stopping distance at speed $v$:
     $$d_{\text{safe}}(v) = d_{\text{margin}} + \frac{v^2}{2\,a_{\text{brake}}}, \qquad d_{\text{margin}} = 0.075\text{ m},\quad a_{\text{brake}} = 0.78\text{ m/s}^2$$
   - Activation threshold: $d_{\text{trig}} = \max(0.145,\; d_{\text{safe}}(v) + 0.045)\text{ m}$.
   - Minimum wall clearance across all 4 arena boundaries ($\pm 0.50\text{ m}$) is evaluated at both $(x_c, y_c)$ and $(x_{\text{pred}}, y_{\text{pred}})$:
     $$h_{\min}(x_c, x_{\text{pred}}) = \min_{i \in \{+x, -x, +y, -y\}} \min\big(c_i(x_c),\; c_i(x_{\text{pred}})\big)$$
3. **Analytical Fallback & Slew-Rate Bound:**
   - Whenever $h_{\min} < d_{\text{trig}}$, the shield computes analytical outward-normal velocity bounds directly from the barrier derivative $\dot{h}_i \ge -\gamma\,h_i$, clamps `v_safe` into `[V_CMD_MIN, V_CMD_MAX]`, steers `w_safe` away from the active wall within `dynamic_w_max(v_safe)`, and enforces step-to-step slew limits (`CBF_DV_MAX`, `1.40 rad/s` when active).
   - **Result:** Every input `(v_cand, w_cand)` yields a **guaranteed finite, actuator-feasible command** in constant $O(1)$ time with `OOB = 0%`.

---

## 2. Time-Scale & Bandwidth Separation Across Adaptive Loops

Running multiple adaptive loops simultaneously without separation causes "loop fighting" (oscillations or windup). `v3.0` isolates each layer by **frequency, deadband, and trajectory gating**:

| Loop / Layer | Rate / Time Scale | What It Compensates | Anti-Conflict Safeguard |
| :--- | :---: | :--- | :--- |
| **ESP32 Wheel PID** | `50 Hz` (`20 ms`) | Motor back-EMF, gearbox drag, battery sag | Inner-loop only; receives smooth `(v_cmd, w_cmd)` |
| **Delay-Matched DOB** | `20 Hz` (`τ = 0.35 s`) | Fast steady yaw bias & wheel asymmetry | Freezes immediately on heading spikes (`\|Δω\| > 1.20 rad/s`) |
| **MM2M PPO Residual** | `20 Hz` (`50 ms`) | Nonlinear cornering, wheel-graph lookahead, lag | Bounded residual (`±0.12 m/s, ±0.60 rad/s`) around Base Law |
| **Spatial ILC** | **Lap-scale** (`s`-indexed) | Recurring periodic errors at fixed path coordinates | **Disabled on open paths (`closed=False`)**; `4 mm` noise deadzone (`ilc_ey_deadzone_m`) avoids fitting `±4 mm` camera jitter; freezes during `cam_stale` |
| **Online GainCal ($\hat{g}_\omega$)** | **Slow** (`8 s` warmup → `α=0.004`) | Severe real-floor understeer (`> 12%`) | **`0.12` deadband** around `1.0` keeps it idle under nominal `DOB` operation; slows to near-lock after warmup when `ILC` is active |
| **Adaptive EMA → Anti-Stiction** | `20 Hz` (post-gain) | Straightaway jitter & tight-apex inner-wheel stall | EMA strictly precedes Anti-Stiction (`\|ω\| ≥ 1.65 rad/s`); both sit **upstream of CBF** |

---

## 3. Scope & Scale-Invariance Boundary

- `mobile_robot_tracking_rl` (`v3.0`) intentionally locks physical geometry (`R = 0.034 m`, `L = 0.171 m`, `1.0 × 1.0 m` arena) to guarantee **1:1 Sim-to-Real parity** with `Mobile_Robot_1` CAD, ESP32 `50 Hz` PID firmware, and pre-trained `38D` ONNX weights.
- Generalizing to **arbitrary differential-drive AGV sizes (`L ∈ [0.14, 0.85] m`) and dynamic payload variations** requires dimensionless state/action normalization (`e/L`, `κ·L`, `v/v_max`) and history-conditioned adaptation (`RMA`), which is specified as a separate successor architecture in [`../aegisdrive/ARCHITECTURE.md`](../aegisdrive/ARCHITECTURE.md).
