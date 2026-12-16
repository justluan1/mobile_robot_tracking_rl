"""20 Hz Sim-to-Real ONNX Deployment Runner for Mobile_Robot_1 (ESP32 Serial / Wi-Fi UDP / Dry-Run).

Protocol (matches firmware/Master_RF1, Master_WiFi, Slave_RF, Slave_WiFi):
  - Start:   "STARTVW\\n"
  - Stream:  "v:<v_cm_s>,w:<w_rad_s>\\n" at 20 Hz (watchdog timeout = 300 ms)
  - Stop:    "STOP\\n" (guaranteed via try...finally on exit or Ctrl+C)
"""

import argparse
import csv
import json
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deploy.camera_bridge import AdaptiveKalman6D
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from envs.trajectories import ReferenceTrajectory, TrajectorySpec
from models.onnx_controller import OnnxTrackingController
from models.parallel_enhancer import ParallelEnhancerConfig


V_CMD_MAX_CMS = 50.0
W_CMD_MAX_RADS = 3.0


def format_vw_command(v_cmd_cms: float, w_cmd_rads: float) -> str:
    """Format safe clipped ASCII setpoint command for ESP32 STARTVW mode."""
    v = float(np.clip(v_cmd_cms, -V_CMD_MAX_CMS, V_CMD_MAX_CMS))
    w = float(np.clip(w_cmd_rads, -W_CMD_MAX_RADS, W_CMD_MAX_RADS))
    return f"v:{v:.2f},w:{w:.4f}\n"


def parse_pose_packet(raw: str) -> Optional[Dict[str, float]]:
    """Parse JSON or CSV camera pose packet: {'x_cm', 'y_cm', 'phi_deg', 'quality'}."""
    txt = raw.strip()
    if not txt:
        return None
    if txt.startswith("{"):
        try:
            obj = json.loads(txt)
            return {
                "x_cm": float(obj["x_cm"]),
                "y_cm": float(obj["y_cm"]),
                "phi_deg": float(obj["phi_deg"]),
                "quality": float(obj.get("quality", 1.0)),
            }
        except (KeyError, ValueError, TypeError):
            return None
    parts = [p.strip() for p in txt.split(",")]
    if len(parts) >= 3:
        try:
            return {
                "x_cm": float(parts[0]),
                "y_cm": float(parts[1]),
                "phi_deg": float(parts[2]),
                "quality": float(parts[3]) if len(parts) >= 4 else 1.0,
            }
        except ValueError:
            return None
    return None


class RobotTransport(Protocol):
    def start(self) -> None: ...
    def send_vw(self, v_cmd_cms: float, w_cmd_rads: float) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


class SerialTransport:
    """USB Serial transport to ESP32 Master_RF1 / Master_WiFi (115200 baud)."""

    def __init__(self, port: str, baud: int = 115200) -> None:
        import serial  # type: ignore[import-untyped]

        self.ser = serial.Serial(port, baudrate=baud, timeout=0.01)
        time.sleep(0.2)

    def start(self) -> None:
        self.ser.write(b"STARTVW\n")
        self.ser.flush()

    def send_vw(self, v_cmd_cms: float, w_cmd_rads: float) -> None:
        self.ser.write(format_vw_command(v_cmd_cms, w_cmd_rads).encode("ascii"))

    def stop(self) -> None:
        for _ in range(3):
            self.ser.write(b"STOP\n")
            self.ser.flush()
            time.sleep(0.01)

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self.ser.close()


class UdpTransport:
    """Direct Wi-Fi UDP transport to ESP32 Slave_WiFi (default port 5005)."""

    def __init__(self, host: str, port: int = 5005) -> None:
        self.addr = (str(host), int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def start(self) -> None:
        self.sock.sendto(b"STARTVW\n", self.addr)

    def send_vw(self, v_cmd_cms: float, w_cmd_rads: float) -> None:
        self.sock.sendto(format_vw_command(v_cmd_cms, w_cmd_rads).encode("ascii"), self.addr)

    def stop(self) -> None:
        for _ in range(3):
            self.sock.sendto(b"STOP\n", self.addr)

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self.sock.close()


class DryRunTransport:
    """In-memory mock transport for hardware-free verification and CI."""

    def __init__(self) -> None:
        self.history: List[str] = []

    def start(self) -> None:
        self.history.append("STARTVW\n")

    def send_vw(self, v_cmd_cms: float, w_cmd_rads: float) -> None:
        self.history.append(format_vw_command(v_cmd_cms, w_cmd_rads))

    def stop(self) -> None:
        self.history.append("STOP\n")

    def close(self) -> None:
        self.stop()


def run_dry_run_episode(
    onnx_path: Path,
    traj_type: str = "rounded_rect",
    steps: int = 300,
    v_nom: float = 0.32,
    use_enhancer: bool = True,
    log_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run closed-loop simulation using the real deployment controller & transport protocol."""
    scale = 0.29 if traj_type == "rounded_rect" else 0.27
    sc = {
        "traj_type": traj_type,
        "scale_x": scale,
        "scale_y": scale,
        "center_x": 0.0,
        "center_y": 0.0,
        "v_nom": v_nom,
        "cam_delay_s": 0.04,
        "deadzone_pwm": 4.0,
        "lat_slip_coeff": 0.04,
        "slip_depth": 0.06,
        "motor_lag_s": 0.05,
        "rf_p_drop": 0.02,
        "cam_p_drop": 0.02,
        "init_pos_err_m": 0.0,
        "init_ang_err_rad": 0.0,
    }
    env = MobileRobotTrackingEnv(max_episode_steps=steps, fixed_scenario=sc, ang_spike_prob=0.0, seed=4203)
    env.reset(seed=4203)
    assert env.traj is not None

    enh_cfg = ParallelEnhancerConfig() if use_enhancer else None
    ctrl = OnnxTrackingController(onnx_path, enhancer_config=enh_cfg)
    ctrl.reset()
    transport = DryRunTransport()

    ctes: List[float] = []
    rows: List[List[Any]] = []
    oob = False
    try:
        transport.start()
        for k in range(steps):
            v_cms, w_rads = ctrl.step_from_akf_telemetry(
                x_cm=env._akf_x * 100.0,
                y_cm=env._akf_y * 100.0,
                phi_deg=float(np.degrees(env._akf_th)),
                vx_cms=env._akf_vx * 100.0,
                vy_cms=env._akf_vy * 100.0,
                w_rads=env._akf_w,
                traj=env.traj,
                t_sec=env._t_sec,
                cam_stale=(env._missed_cam_frames > 0),
            )
            transport.send_vw(v_cms, w_rads)
            _, _, term, trunc, info = env.step_vw(v_cms / 100.0, w_rads)
            cte = float(info["cte_cm"])
            ctes.append(cte)
            oob = oob or bool(info.get("out_of_bounds", False))
            rows.append([
                round(float(info["t_sec"]), 3),
                round(float(info["x_true"]) * 100.0, 3),
                round(float(info["y_true"]) * 100.0, 3),
                round(cte, 3),
                round(v_cms, 3),
                round(w_rads, 4),
            ])
            if term or trunc:
                break
    finally:
        transport.close()
        env.close()

    if log_csv is not None:
        log_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(log_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t_sec", "x_cm", "y_cm", "cte_cm", "v_cmd_cms", "w_cmd_rads"])
            writer.writerows(rows)

    arr = np.asarray(ctes, dtype=np.float64)
    return {
        "steps": len(ctes),
        "cte_rmse_cm": float(np.sqrt(np.mean(arr ** 2))),
        "cte_p95_cm": float(np.percentile(arr, 95)),
        "cte_max_cm": float(np.max(arr)),
        "oob": oob,
        "commands_sent": len(transport.history),
        "started": transport.history[0] == "STARTVW\n",
        "stopped": transport.history[-1] == "STOP\n",
    }


def run_live_udp_camera_loop(
    onnx_path: Path,
    transport: RobotTransport,
    traj_type: str = "circle",
    v_nom: float = 0.32,
    duration_s: float = 30.0,
    cam_udp_port: int = 5006,
    use_enhancer: bool = True,
    log_csv: Optional[Path] = None,
) -> None:
    """20 Hz live deployment loop receiving camera pose packets over local UDP and driving ESP32."""
    scale = 0.29 if traj_type == "rounded_rect" else 0.27
    traj = ReferenceTrajectory(
        TrajectorySpec(traj_type=traj_type, scale_x=scale, scale_y=scale, v_nom=v_nom, closed=True)
    )
    ctrl = OnnxTrackingController(onnx_path, enhancer_config=ParallelEnhancerConfig() if use_enhancer else None)
    ctrl.reset()
    akf = AdaptiveKalman6D(dt=1.0 / 30.0)

    cam_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cam_sock.bind(("0.0.0.0", int(cam_udp_port)))
    cam_sock.setblocking(False)

    rows: List[List[Any]] = []
    last_cam_ts = time.perf_counter()
    t0 = last_cam_ts
    next_tick = t0
    dt_outer = 0.05

    try:
        transport.start()
        while True:
            now = time.perf_counter()
            if now - t0 >= duration_s:
                break

            got_pose = False
            while True:
                try:
                    data, _ = cam_sock.recvfrom(1024)
                except BlockingIOError:
                    break
                pkt = parse_pose_packet(data.decode("utf-8", errors="ignore"))
                if pkt is not None:
                    akf.update(pkt["x_cm"], pkt["y_cm"], pkt["phi_deg"], quality=pkt["quality"])
                    last_cam_ts = now
                    got_pose = True

            if not got_pose and (now - last_cam_ts) > 0.045:
                akf.predict_only(dt=dt_outer)

            if now >= next_tick:
                cam_stale = (now - last_cam_ts) > 0.08
                x_cm, y_cm, phi_deg, vx_cms, vy_cms, w_rads = akf.get_akf_telemetry()
                v_cms, w_rads_cmd = ctrl.step_from_akf_telemetry(
                    x_cm=x_cm,
                    y_cm=y_cm,
                    phi_deg=phi_deg,
                    vx_cms=vx_cms,
                    vy_cms=vy_cms,
                    w_rads=w_rads,
                    traj=traj,
                    t_sec=now - t0,
                    cam_stale=cam_stale,
                )
                transport.send_vw(v_cms, w_rads_cmd)
                rows.append([round(now - t0, 3), round(x_cm, 3), round(y_cm, 3), round(phi_deg, 2), round(v_cms, 3), round(w_rads_cmd, 4), int(cam_stale)])
                next_tick += dt_outer
            else:
                time.sleep(min(0.002, max(0.0, next_tick - now)))
    finally:
        transport.close()
        cam_sock.close()
        if log_csv is not None and rows:
            log_csv.parent.mkdir(parents=True, exist_ok=True)
            with open(log_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["t_sec", "x_cm", "y_cm", "phi_deg", "v_cmd_cms", "w_cmd_rads", "cam_stale"])
                writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="20 Hz Sim-to-Real ONNX Runner for Mobile_Robot_1.")
    parser.add_argument("--onnx", type=str, default=str(PROJECT_ROOT / "models" / "tracking_policy.onnx"))
    parser.add_argument("--traj", type=str, default="rounded_rect", choices=["circle", "butterfly", "rounded_rect", "eight"])
    parser.add_argument("--v-nom", type=float, default=0.32)
    parser.add_argument("--steps", type=int, default=300, help="Steps for --dry-run (20 Hz)")
    parser.add_argument("--duration", type=float, default=30.0, help="Duration [s] for live mode")
    parser.add_argument("--dry-run", action="store_true", help="Run closed-loop simulation without hardware")
    parser.add_argument("--transport", type=str, default="serial", choices=["serial", "udp"])
    parser.add_argument("--port", type=str, default="COM3", help="Serial port for ESP32 Master")
    parser.add_argument("--host", type=str, default="192.168.4.1", help="ESP32 Slave_WiFi IP")
    parser.add_argument("--udp-port", type=int, default=5005)
    parser.add_argument("--cam-udp-port", type=int, default=5006)
    parser.add_argument("--no-enhancer", action="store_true", help="Disable 4-layer parallel enhancer (pure v2.0)")
    parser.add_argument("--log-csv", type=str, default=str(PROJECT_ROOT / "outputs" / "sim2real_log.csv"))
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    log_path = Path(args.log_csv) if args.log_csv else None

    if args.dry_run:
        res = run_dry_run_episode(
            onnx_path=onnx_path,
            traj_type=args.traj,
            steps=args.steps,
            v_nom=args.v_nom,
            use_enhancer=not args.no_enhancer,
            log_csv=log_path,
        )
        print(
            f"[Dry-Run] traj={args.traj} | steps={res['steps']} | "
            f"RMSE={res['cte_rmse_cm']:.3f} cm | P95={res['cte_p95_cm']:.2f} cm | "
            f"Max={res['cte_max_cm']:.2f} cm | OOB={int(res['oob'])} | "
            f"protocol_ok={res['started'] and res['stopped']}"
        )
        return

    transport: RobotTransport = (
        SerialTransport(args.port) if args.transport == "serial" else UdpTransport(args.host, args.udp_port)
    )
    run_live_udp_camera_loop(
        onnx_path=onnx_path,
        transport=transport,
        traj_type=args.traj,
        v_nom=args.v_nom,
        duration_s=args.duration,
        cam_udp_port=args.cam_udp_port,
        use_enhancer=not args.no_enhancer,
        log_csv=log_path,
    )


if __name__ == "__main__":
    main()
