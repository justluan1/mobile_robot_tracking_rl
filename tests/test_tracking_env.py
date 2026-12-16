"""Unit tests for Omega (46M): MPCC 32D Actor / 46D Critic, Arc-Length KF, Cone CBF, gSDE & ONNX."""

import math
from pathlib import Path
import time

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from controllers.advanced_baselines import BacksteppingController, NMPCTracker, RobustAdaptiveSMC
from envs.baseline_controllers import MobileRobotBaselineController
from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv, compute_preview_feedforward
from envs.trajectories import (
    PROCEDURAL_TRAJECTORY_TYPES,
    TRAJECTORY_TYPES,
    UNSEEN_TRAJECTORY_TYPES,
    ReferenceTrajectory,
    TrajectorySpec,
)
from models.physics_residual_core import PhysicsResidualCore, W_DYN_MAX, W_DYN_MIN, dynamic_w_max


@pytest.mark.parametrize("traj_type", TRAJECTORY_TYPES + UNSEEN_TRAJECTORY_TYPES)
def test_omega_46d_and_32d_obs_and_trajectory_bounds(traj_type: str) -> None:
    env = MobileRobotTrackingEnv(
        fixed_scenario={"traj_type": traj_type, "init_pos_err_m": 0.0, "init_ang_err_rad": 0.0},
        seed=7,
    )
    obs, info = env.reset()
    assert obs.shape == (52,)
    assert env.get_actor_38_observation().shape == (38,)
    assert env.get_actor_32_observation().shape == (32,)
    assert env.get_legacy_26_observation().shape == (26,)
    assert np.all(np.isfinite(obs))
    assert np.allclose(obs[:38], env.get_actor_38_observation())
    assert np.allclose(obs[:32], env.get_actor_32_observation())
    assert -1.001 <= obs[24] <= 1.001
    assert 0.0 <= obs[31] <= 3.001
    for _ in range(40):
        obs, rew, term, trunc, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert obs.shape == (52,)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(rew)
        assert abs(info["x_ref"]) <= 0.381
        assert abs(info["y_ref"]) <= 0.381
        assert abs(info["w_cmd_rads"]) <= W_DYN_MAX + 1e-6
    env.close()


def test_dynamic_w_max_envelope() -> None:
    assert math.isclose(dynamic_w_max(0.0), W_DYN_MAX, abs_tol=1e-6)
    assert math.isclose(dynamic_w_max(0.04), 3.046, abs_tol=1e-3)
    assert math.isclose(dynamic_w_max(0.35), 2.24, abs_tol=1e-3)
    assert math.isclose(dynamic_w_max(0.50), W_DYN_MIN, abs_tol=1e-6)


def test_delay_matched_dob_and_spike_freeze_and_integral_cte() -> None:
    traj = ReferenceTrajectory(TrajectorySpec(traj_type="circle", scale_x=0.27, scale_y=0.27, v_nom=0.22))
    core = PhysicsResidualCore(alpha_bs=1.0)
    core.reset()

    xr0, yr0, th0, _, _ = traj.query(0.0)
    # 1) Conditional Anti-Windup Integral CTE (< 0.02 accumulates, 0.02..0.04 holds, > 0.04 resets)
    x_obs = xr0 + math.sin(th0) * 0.01
    y_obs = yr0 - math.cos(th0) * 0.01
    for _ in range(10):
        i_ey, k_max, _ = core.update_telemetry_state(x_obs, y_obs, th0, 0.0, traj, 0.0, dt=0.05)
    assert i_ey > 0.004 and k_max > 3.0

    i_held, _, _ = core.update_telemetry_state(
        xr0 + math.sin(th0) * 0.03, yr0 - math.cos(th0) * 0.03, th0, 0.0, traj, 0.0, dt=0.05
    )
    assert math.isclose(i_held, i_ey, abs_tol=1e-9)

    i_reset, _, _ = core.update_telemetry_state(
        xr0 + math.sin(th0) * 0.05, yr0 - math.cos(th0) * 0.05, th0, 0.0, traj, 0.0, dt=0.05
    )
    assert i_reset == 0.0

    # 2) Delay-matched DOB tracks +0.35 rad/s bias cleanly when commands are recorded with 0.045s queue
    for _ in range(30):
        core.record_command(0.20, 0.0)
        _, _, d_hat = core.update_telemetry_state(xr0, yr0, th0, 0.35, traj, 0.0, dt=0.05)
    assert not core.last_dob_frozen
    assert 0.20 < d_hat <= 0.45

    # 3) Sudden angular measurement spike (|dw| > 1.2 rad/s) MUST freeze DOB verbatim!
    prev_d_hat = d_hat
    _, _, d_hat_after_spike = core.update_telemetry_state(xr0, yr0, th0, 2.50, traj, 0.0, dt=0.05)
    assert core.last_dob_frozen is True
    assert d_hat_after_spike == prev_d_hat


def test_predictive_cone_cbf_oob_zero_percent_and_fast() -> None:
    core = PhysicsResidualCore(alpha_bs=1.0)
    core.reset()
    core.record_command(0.45, 0.0)

    # Predicting collision within +0.18s arc even before hitting margin triggers smooth cushion braking
    v_safe, w_safe = core.apply_cbf_safety_shield(0.48, 0.0, x_obs=0.41, y_obs=0.0, theta_obs=0.0)
    assert core.last_cbf_active is True
    assert v_safe < 0.48
    assert abs(w_safe) <= dynamic_w_max(v_safe) + 1e-6

    # Closed-loop wall rush with max forward action stays inside arena [-0.49, +0.49] (OOB = 0%)
    for heading_deg in (0.0, 35.0, 90.0, -45.0):
        env = MobileRobotTrackingEnv(
            max_episode_steps=120,
            fixed_scenario={
                "traj_type": "circle",
                "scale_x": 0.30,
                "scale_y": 0.30,
                "v_nom": 0.34,
                "init_pos_err_m": 0.08,
                "init_ang_err_rad": math.radians(heading_deg),
            },
            enable_cbf=True,
            seed=22,
        )
        env.reset()
        for _ in range(120):
            _, _, term, _, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
            assert not term, f"Unexpected OOB at heading={heading_deg}"
            assert max(abs(info["x_true"]), abs(info["y_true"])) < 0.49
        env.close()

    # Runtime speed guarantee < 0.02 ms/step
    t0 = time.perf_counter()
    for _ in range(5000):
        core.apply_cbf_safety_shield(0.35, 1.2, x_obs=0.35, y_obs=0.10, theta_obs=0.3)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 5000.0
    assert dt_ms < 0.02


def test_camera_blackout_arc_length_kf_and_resync() -> None:
    env = MobileRobotTrackingEnv(
        fixed_scenario={
            "traj_type": "butterfly",
            "v_nom": 0.32,
            "lat_slip_coeff": 0.06,
            "motor_lag_s": 0.09,
            "forced_blackout_steps": (10,),
            "forced_blackout_dur_s": 0.25,
            "init_pos_err_m": 0.0,
            "init_ang_err_rad": 0.0,
        },
        seed=101,
    )
    obs, _ = env.reset()
    assert obs.shape == (52,)
    blackout_count = 0
    max_missed = 0
    missed_after_recovery = None
    for step_idx in range(40):
        obs, rew, term, trunc, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert np.all(np.isfinite(obs))
        assert np.isfinite(rew)
        assert not term
        max_missed = max(max_missed, int(info.get("missed_cam_frames", 0)))
        if info["cam_blackout"]:
            blackout_count += 1
        elif blackout_count >= 4 and step_idx > 20:
            missed_after_recovery = int(info.get("missed_cam_frames", 99))
    assert blackout_count >= 4  # 250ms burst spans >= 4 50ms outer ticks
    assert max_missed >= 4
    assert missed_after_recovery == 0  # dynamic outlier gate must re-lock camera after blackout!
    env.close()


def test_preview_feedforward_tracks_smoothly() -> None:
    env = MobileRobotTrackingEnv(
        fixed_scenario={
            "traj_type": "circle",
            "scale_x": 0.28,
            "scale_y": 0.28,
            "center_x": 0.0,
            "center_y": 0.0,
            "v_nom": 0.20,
            "reverse": False,
            "phase_offset": 0.0,
            "init_pos_err_m": 0.0,
            "init_ang_err_rad": 0.0,
            "slip_depth": 0.0,
            "load_kg": 0.0,
            "deadzone_pwm": 0.0,
            "motor_lag_s": 0.04,
            "lat_slip_coeff": 0.0,
        },
        seed=5,
    )
    env.reset()
    ctes = []
    for _ in range(150):
        v_ff, w_ff = compute_preview_feedforward(
            env._akf_x, env._akf_y, env._akf_th, env.traj, env._t_sec, preview_s=env.PREVIEW_S
        )
        assert np.isfinite(v_ff) and np.isfinite(w_ff)
        _, _, term, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert not term
        ctes.append(info["cte_cm"])
    assert float(np.mean(ctes)) < 2.0
    env.close()


def test_baseline_and_advanced_controllers_track_circle() -> None:
    sc = {
        "traj_type": "circle",
        "scale_x": 0.27,
        "scale_y": 0.27,
        "center_x": 0.0,
        "center_y": 0.0,
        "v_nom": 0.22,
        "reverse": False,
        "phase_offset": 0.0,
        "init_pos_err_m": 0.0,
        "init_ang_err_rad": 0.0,
        "slip_depth": 0.02,
        "load_kg": 0.2,
        "deadzone_pwm": 2.0,
    }
    for name, ctrl in [
        ("kanayama", MobileRobotBaselineController(mode="kanayama", use_cam=True)),
        ("backstepping", BacksteppingController()),
        ("nmpc", NMPCTracker(horizon=8, maxiter=10)),
        ("smc", RobustAdaptiveSMC()),
    ]:
        env = MobileRobotTrackingEnv(fixed_scenario=sc, ang_spike_prob=0.0, seed=12)
        env.reset()
        ctrl.reset()
        ctes = []
        for _ in range(60):
            xo, yo, tho = env.get_observed_pose()
            if name == "kanayama":
                xr, yr, thr, vr, wr = env.traj.query(env._t_sec)
                vc, wc = ctrl.compute(xr, yr, thr, vr, wr, xo, yo, tho, dt=0.05)
            else:
                v_obs = math.cos(env._akf_th) * env._akf_vx + math.sin(env._akf_th) * env._akf_vy
                vc, wc = ctrl.compute(env.traj, env._t_sec, xo, yo, tho, v_obs=v_obs, w_obs=env._akf_w)
            _, _, term, _, info = env.step_vw(vc, wc)
            ctes.append(info["cte_cm"])
            assert not term
        assert float(np.mean(ctes)) < 8.0
        env.close()


def test_mpcc_spatial_projection_and_midpoint_arc() -> None:
    from models.physics_residual_core import integrate_arc_state

    traj = ReferenceTrajectory(TrajectorySpec(traj_type="butterfly", scale_x=0.28, scale_y=0.28, v_nom=0.26))
    xr, yr, thr, vr, wr = traj.query(1.5)
    s_star, t_star, xp, yp, thp, _, _, _ = traj.project_spatial(xr + 0.004, yr - 0.003, t_hint=1.5)
    assert math.hypot(xp - (xr + 0.004), yp - (yr - 0.003)) <= 0.006
    look = traj.query_spatial_lookahead_body(s_star, xr, yr, thp, np.array([0.06, 0.14, 0.24]))
    assert look.shape == (6,)
    assert np.all(np.isfinite(look))

    # Midpoint arc-length integration on pure rotation preserves tangent arc accuracy
    nx, ny, nth = integrate_arc_state(0.0, 0.0, 0.0, 0.20, 1.0, dt=0.05)
    assert abs(nth - 0.05) < 1e-9
    assert nx > 0.0099 and ny > 0.0002


def test_onnx_deployment_controller_runs(tmp_path: Path) -> None:
    base_zip = Path(r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl\archive_40M\best_sub1cm_40M.zip")
    base_norm = Path(r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl\archive_40M\vec_normalize_40M.pkl")
    if not (base_zip.exists() and base_norm.exists()):
        pytest.skip("archive_40M checkpoint not present")

    import importlib
    from scripts.curriculum_utils import build_warm_started_omega_ppo
    export_mod = importlib.import_module("scripts.03_export_onnx")
    export_actor_onnx = export_mod.export_actor_onnx
    from models.onnx_controller import OnnxTrackingController

    vec = VecNormalize(DummyVecEnv([lambda: MobileRobotTrackingEnv()]), training=True, norm_obs=True, norm_reward=True, clip_obs=10.0)
    omega_model = build_warm_started_omega_ppo(
        vec_env=vec, old_zip=base_zip, old_norm_pkl=base_norm,
        learning_rate=1.5e-5, ent_coef=0.0003, device="cpu", seed=42,
        use_sde=True, sde_sample_freq=4,
    )
    test_onnx = tmp_path / "omega_test_32d.onnx"
    max_diff, dt_ms = export_actor_onnx(omega_model, vec, test_onnx)
    assert max_diff < 1e-5
    assert dt_ms < 0.08

    ctrl = OnnxTrackingController(test_onnx, enhancer_config=None)
    ctrl.reset()
    env = MobileRobotTrackingEnv(fixed_scenario={"traj_type": "circle", "v_nom": 0.24, "init_pos_err_m": 0.01, "init_ang_err_rad": 0.05}, seed=99)
    env.reset()
    v_cm, w_rad = ctrl.step_from_akf_telemetry(
        x_cm=env._akf_x * 100.0,
        y_cm=env._akf_y * 100.0,
        phi_deg=np.degrees(env._akf_th),
        vx_cms=env._akf_vx * 100.0,
        vy_cms=env._akf_vy * 100.0,
        w_rads=env._akf_w,
        traj=env.traj,
        t_sec=env._t_sec,
        cam_stale=True,
    )
    assert np.isfinite(v_cm) and np.isfinite(w_rad)
    assert -10.0 <= v_cm <= 50.0
    assert -W_DYN_MAX <= w_rad <= W_DYN_MAX
    env.close()
    vec.close()


def test_omega_asymmetric_transfer_and_gsde_actor_freeze() -> None:
    base_zip = Path(r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl\archive_40M\best_sub1cm_40M.zip")
    base_norm = Path(r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl\archive_40M\vec_normalize_40M.pkl")
    if not (base_zip.exists() and base_norm.exists()):
        pytest.skip("archive_40M checkpoint not present")

    import importlib
    from scripts.curriculum_utils import build_warm_started_omega_ppo, load_legacy_26_vec_norm
    train_mod = importlib.import_module("scripts.01_train_tracking_ppo")
    _set_actor_trainable = train_mod._set_actor_trainable

    vec = VecNormalize(DummyVecEnv([lambda: MobileRobotTrackingEnv()]), training=True, norm_obs=True, norm_reward=True, clip_obs=10.0)
    old_model = PPO.load(str(base_zip), device="cpu")
    old_vec = load_legacy_26_vec_norm(base_norm)

    omega = build_warm_started_omega_ppo(
        vec_env=vec, old_zip=base_zip, old_norm_pkl=base_norm,
        learning_rate=1.5e-5, ent_coef=0.0003, device="cpu", seed=42,
        use_sde=True, sde_sample_freq=4,
    )
    assert omega.use_sde is True
    assert np.allclose(vec.obs_rms.mean[:25], old_vec.obs_rms.mean[:25])
    assert omega.policy.mlp_extractor.policy_net[0].weight.shape == (256, 32)
    assert omega.policy.mlp_extractor.value_net[0].weight.shape == (256, 46)

    w_new_pi = omega.policy.mlp_extractor.policy_net[0].weight.detach().cpu().numpy()
    w_old_pi = old_model.policy.mlp_extractor.policy_net[0].weight.detach().cpu().numpy()
    assert np.allclose(w_new_pi[:, :25], w_old_pi[:, :25])
    assert np.allclose(w_new_pi[:, 25:], 0.0)

    _set_actor_trainable(omega, False)
    assert not any(p.requires_grad for p in omega.policy.mlp_extractor.policy_net.parameters())
    assert not any(p.requires_grad for p in omega.policy.action_net.parameters())
    assert any(p.requires_grad for p in omega.policy.mlp_extractor.value_net.parameters())

    _set_actor_trainable(omega, True)
    assert all(p.requires_grad for p in omega.policy.mlp_extractor.policy_net.parameters())
    vec.close()
    old_vec.close()


def test_windowed_project_spatial_no_phase_jump_circle() -> None:
    traj = ReferenceTrajectory(TrajectorySpec(traj_type="circle", scale_x=0.27, scale_y=0.27, v_nom=0.32))
    s_prev, _, _, _, _, _, _, _ = traj.project_spatial(0.27, 0.0, t_hint=0.0)
    # Perturb inward toward opposite arc side; windowed search keeps s* near right side, never jumping across!
    for k in range(1, 20):
        xr, yr, _, _, _, _, _ = traj.query_at_s(s_prev + 0.016)
        x_inward = xr * 0.75
        y_inward = yr * 0.75
        s_next, _, _, _, _, _, _, _ = traj.project_spatial(x_inward, y_inward, s_prev=s_prev)
        ds_diff = abs(((s_next - s_prev + 0.5 * traj.total_length) % traj.total_length) - 0.5 * traj.total_length)
        assert ds_diff <= 0.18 + 1e-6
        s_prev = s_next


def test_curvature_speed_governor_slows_before_rounded_rect_corner() -> None:
    traj = ReferenceTrajectory(TrajectorySpec(traj_type="rounded_rect", scale_x=0.29, scale_y=0.29, v_nom=0.32))
    core = PhysicsResidualCore(alpha_bs=1.0)
    core.reset()
    # Find straight section before high-curvature corner (|kappa| > 8)
    idx_corner = int(np.argmax(traj.abs_kappa > 8.0))
    s_before = ((idx_corner * traj.ds) - 0.12) % traj.total_length
    v_gov = 0.32
    for step_s in np.linspace(0.0, 0.14, 8):
        v_gov, kap = core.compute_governed_speed(0.32, traj, (s_before + step_s) % traj.total_length)
    assert kap > 8.0
    assert v_gov < 0.26


def test_bounded_step_reward_anti_inflation() -> None:
    for traj_type in ("circle", "rounded_rect", "butterfly"):
        env = MobileRobotTrackingEnv(
            fixed_scenario={"traj_type": traj_type, "v_nom": 0.32, "init_pos_err_m": 0.02, "init_ang_err_rad": 0.15},
            seed=19,
        )
        env.reset(seed=19)
        for _ in range(40):
            _, rew, term, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
            if not term:
                assert -1.5 - 1e-6 <= rew <= 1.0 + 1e-6
        env.close()


def test_time_warped_t_ref_no_phase_drift_rounded_rect() -> None:
    env = MobileRobotTrackingEnv(
        max_episode_steps=300,
        fixed_scenario={
            "traj_type": "rounded_rect",
            "v_nom": 0.32,
            "cam_delay_s": 0.04,
            "init_pos_err_m": 0.0,
            "init_ang_err_rad": 0.0,
            "slip_depth": 0.0,
            "load_kg": 0.0,
            "deadzone_pwm": 0.0,
            "lat_slip_coeff": 0.0,
            "rf_drop": 0.0,
            "cam_drop": 0.0,
        },
        ang_spike_prob=0.0,
        seed=4203,
    )
    env.reset(seed=4203)
    period = env.traj.period
    lap2_phase_diffs = []
    for _ in range(300):
        _, _, term, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert not term
        t_sec = info["t_sec"]
        t_ref = info["t_ref"]
        if env._s_prev_true is not None:
            _, _, _, _, _, _, t_s = env.traj.query_at_s(env._s_prev_true)
        else:
            t_s = 0.0
        phase_diff = abs(((t_ref - t_s + 0.5 * period) % period) - 0.5 * period)
        if t_sec >= 7.0:
            lap2_phase_diffs.append(phase_diff)
    assert len(lap2_phase_diffs) > 100
    assert max(lap2_phase_diffs) < 2.0
    assert float(np.mean(lap2_phase_diffs)) < 0.75
    assert env.core.t_ref < env._t_sec  # time-warped clock slowed at corners
    env.close()


@pytest.mark.parametrize("proc_type", PROCEDURAL_TRAJECTORY_TYPES)
def test_procedural_6_families_bounds_curvature_and_open_path(proc_type: str) -> None:
    for sd in (11, 22, 33, 44, 55):
        traj = ReferenceTrajectory(TrajectorySpec(traj_type=proc_type, v_nom=0.32, traj_seed=sd))
        assert traj.num_samples == 800
        assert float(np.max(np.abs(traj.x))) <= 0.3401
        assert float(np.max(np.abs(traj.y))) <= 0.3401
        assert float(np.max(traj.abs_kappa)) <= (1.0 / 0.075) + 0.05  # R_min >= 0.075 m

        if proc_type == "open_point_to_point":
            assert traj.closed is False
            assert traj.v[-1] <= 0.025  # linear deceleration down to 0.02 m/s at goal
            # Verify no wrap-around when projecting past endpoint
            s_end, _, _, _, _, _, _, _ = traj.project_spatial(float(traj.x[-1]), float(traj.y[-1]), s_prev=traj.total_length - 0.02)
            assert s_end >= traj.total_length - 0.05
            look = traj.query_spatial_lookahead_body(traj.total_length - 0.01, 0.0, 0.0, 0.0, np.array([0.06, 0.14, 0.24]))
            # All clamped lookaheads beyond total_length should match endpoint B
            assert np.allclose(look[2:4], look[4:6], atol=1e-4)
        else:
            assert traj.closed is True

    # Query speed check (< 0.02 ms/query)
    traj_fast = ReferenceTrajectory(TrajectorySpec(traj_type=proc_type, v_nom=0.32, traj_seed=77))
    t0 = time.perf_counter()
    for _ in range(2000):
        traj_fast.project_spatial(0.10, -0.08, s_prev=0.25)
        traj_fast.query_spatial_lookahead_body(0.25, 0.10, -0.08, 0.2, np.array([0.06, 0.14, 0.24]))
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 2000.0
    assert dt_ms < 0.15

    # Env rollout stability check with 11-weight procedural pool
    env = MobileRobotTrackingEnv(
        max_episode_steps=80,
        fixed_scenario={"traj_type": proc_type, "v_nom": 0.30, "traj_seed": 123},
        seed=123,
    )
    obs, _ = env.reset(seed=123)
    assert obs.shape == (52,)
    assert np.all(np.isfinite(obs))
    for _ in range(40):
        obs, rew, term, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert np.all(np.isfinite(obs)) and np.isfinite(rew)
        assert not term
    env.close()


def test_circle_blackout_spike_no_phase_jump_and_zero_oob() -> None:
    env = MobileRobotTrackingEnv(
        max_episode_steps=160,
        fixed_scenario={
            "traj_type": "circle",
            "scale_x": 0.28,
            "scale_y": 0.28,
            "v_nom": 0.34,
            "lat_slip_coeff": 0.05,
            "motor_lag_s": 0.08,
            "forced_blackout_steps": (20, 60, 100),
            "forced_blackout_dur_s": 0.25,
            "init_pos_err_m": 0.0,
            "init_ang_err_rad": 0.0,
        },
        ang_spike_prob=0.15,
        seed=20007,
    )
    env.reset(seed=20007)
    L = env.traj.total_length
    s_last = env.core.s_prev
    for _ in range(160):
        _, _, term, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert not term, "Unexpected OOB during Circle blackout + spike stress test"
        s_cur = env.core.s_prev
        if s_last is not None and s_cur is not None:
            ds = abs(((s_cur - s_last + 0.5 * L) % L) - 0.5 * L)
            assert ds < 0.28, f"Phase jump detected during blackout/resync: ds={ds:.3f} m"
        s_last = s_cur
    env.close()


def test_onnx_core_closed_loop_parity_zero() -> None:
    from models.onnx_controller import OnnxTrackingController

    repo_root = Path(__file__).resolve().parent.parent
    onnx_p = repo_root / "models" / "tracking_policy.onnx"
    zip_p = repo_root / "models" / "checkpoints" / "best_sub1cm_MM2M.zip"
    norm_p = repo_root / "models" / "checkpoints" / "vec_normalize_MM2M.pkl"
    if not (zip_p.exists() and norm_p.exists()):
        zip_p = repo_root / "models" / "checkpoints" / "best_sub1cm_105M.zip"
        norm_p = repo_root / "models" / "checkpoints" / "vec_normalize_105M.pkl"
    if not (onnx_p.exists() and zip_p.exists() and norm_p.exists()):
        pytest.skip("promoted checkpoint/ONNX not present")

    model = PPO.load(str(zip_p), device="cpu")
    dv = DummyVecEnv([
        lambda: MobileRobotTrackingEnv(
            max_episode_steps=100,
            fixed_scenario={
                "traj_type": "chicane_slalom",
                "traj_seed": 77,
                "v_nom": 0.32,
                "cam_delay_s": 0.04,
                "cam_p_drop": 0.0,
                "rf_p_drop": 0.0,
            },
            ang_spike_prob=0.0,
            seed=77,
        )
    ])
    vn = VecNormalize.load(str(norm_p), dv)
    vn.training = False
    vn.norm_reward = False
    obs = vn.reset()
    env = dv.envs[0]

    ctrl = OnnxTrackingController(onnx_p, enhancer_config=None)
    ctrl.reset()
    for _ in range(60):
        cam_stale = env._missed_cam_frames > 0
        v_cm, w_rad = ctrl.step_from_akf_telemetry(
            x_cm=env._akf_x * 100.0,
            y_cm=env._akf_y * 100.0,
            phi_deg=float(np.degrees(env._akf_th)),
            vx_cms=env._akf_vx * 100.0,
            vy_cms=env._akf_vy * 100.0,
            w_rads=env._akf_w,
            traj=env.traj,
            t_sec=env._t_sec,
            cam_stale=cam_stale,
        )
        act, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = vn.step(act)
        if dones[0]:
            break
        assert abs(ctrl.core.t_ref - env.core.t_ref) < 1e-9
        assert abs(v_cm / 100.0 - infos[0]["v_cmd_ms"]) < 1e-4
        assert abs(w_rad - infos[0]["w_cmd_rads"]) < 2e-3
    vn.close()


def test_wheel38_weight_surgery_and_onnx_parity(tmp_path: Path) -> None:
    base_zip = Path(r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl\archive_88M\best_sub1cm_88M.zip")
    base_norm = Path(r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl\archive_88M\vec_normalize_88M.pkl")
    if not (base_zip.exists() and base_norm.exists()):
        pytest.skip("archive_88M checkpoint not present")

    import importlib
    from scripts.curriculum_utils import build_warm_started_wheel38_ppo, load_46_vec_norm
    from models.onnx_controller import OnnxTrackingController

    export_mod = importlib.import_module("scripts.03_export_onnx")
    export_actor_onnx = export_mod.export_actor_onnx

    vec = VecNormalize(DummyVecEnv([lambda: MobileRobotTrackingEnv()]), training=True, norm_obs=True, norm_reward=True, clip_obs=10.0)
    old_model = PPO.load(str(base_zip), device="cpu")
    old_vec = load_46_vec_norm(base_norm)

    w38 = build_warm_started_wheel38_ppo(
        vec_env=vec, old_zip=base_zip, old_norm_pkl=base_norm,
        learning_rate=4.0e-6, ent_coef=2e-5, device="cpu", seed=42,
    )
    assert w38.policy.mlp_extractor.policy_net[0].weight.shape == (256, 38)
    assert w38.policy.mlp_extractor.value_net[0].weight.shape == (256, 52)
    assert np.allclose(vec.obs_rms.mean[:32], old_vec.obs_rms.mean[:32])
    assert np.allclose(vec.obs_rms.mean[38:52], old_vec.obs_rms.mean[32:46])

    test_onnx = tmp_path / "wheel38_test.onnx"
    max_diff, _ = export_actor_onnx(w38, vec, test_onnx)
    assert max_diff < 1e-6

    ctrl = OnnxTrackingController(test_onnx, enhancer_config=None)
    ctrl.reset()
    vec.training = False
    vec.norm_reward = False
    obs = vec.reset()
    env = vec.venv.envs[0]
    for _ in range(25):
        v_cm, w_rad = ctrl.step_from_akf_telemetry(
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
        act, _ = w38.predict(obs, deterministic=True)
        obs, _, dones, infos = vec.step(act)
        if dones[0]:
            break
        assert abs(v_cm / 100.0 - infos[0]["v_cmd_ms"]) < 1e-4
        assert abs(w_rad - infos[0]["w_cmd_rads"]) < 2e-3
    vec.close()
    old_vec.close()


def test_parallel_enhancer_off_matches_vanilla_mm2m() -> None:
    from models.onnx_controller import OnnxTrackingController
    from models.parallel_enhancer import ParallelEnhancerConfig

    onnx_path = Path("models/tracking_policy.onnx")
    if not onnx_path.exists():
        pytest.skip("models/tracking_policy.onnx not present")

    sc = {
        "traj_type": "eight",
        "scale_x": 0.27,
        "scale_y": 0.27,
        "center_x": 0.0,
        "center_y": 0.0,
        "v_nom": 0.32,
        "reverse": False,
        "phase_offset": 0.0,
        "slip_depth": 0.05,
        "cam_delay_s": 0.04,
        "load_kg": 0.4,
        "deadzone_pwm": 4.0,
        "rf_p_drop": 0.0,
        "cam_p_drop": 0.0,
        "motor_lag_s": 0.05,
        "lat_slip_coeff": 0.02,
        "init_pos_err_m": 0.0,
        "init_ang_err_rad": 0.0,
    }
    env_a = MobileRobotTrackingEnv(fixed_scenario=sc, ang_spike_prob=0.0, seed=101)
    env_b = MobileRobotTrackingEnv(fixed_scenario=sc, ang_spike_prob=0.0, seed=101)
    env_a.reset()
    env_b.reset()
    ctrl_a = OnnxTrackingController(onnx_path, enhancer_config=None)
    ctrl_b = OnnxTrackingController(
        onnx_path,
        enhancer_config=ParallelEnhancerConfig(
            enable_ilc=False,
            enable_gain_cal=False,
            enable_adaptive_ema=False,
            enable_anti_stiction=False,
        ),
    )
    ctrl_a.reset()
    ctrl_b.reset()
    for _ in range(40):
        va, wa = ctrl_a.step_from_akf_telemetry(
            x_cm=env_a._akf_x * 100.0,
            y_cm=env_a._akf_y * 100.0,
            phi_deg=float(np.degrees(env_a._akf_th)),
            vx_cms=env_a._akf_vx * 100.0,
            vy_cms=env_a._akf_vy * 100.0,
            w_rads=env_a._akf_w,
            traj=env_a.traj,
            t_sec=env_a._t_sec,
            cam_stale=(env_a._missed_cam_frames > 0),
        )
        vb, wb = ctrl_b.step_from_akf_telemetry(
            x_cm=env_b._akf_x * 100.0,
            y_cm=env_b._akf_y * 100.0,
            phi_deg=float(np.degrees(env_b._akf_th)),
            vx_cms=env_b._akf_vx * 100.0,
            vy_cms=env_b._akf_vy * 100.0,
            w_rads=env_b._akf_w,
            traj=env_b.traj,
            t_sec=env_b._t_sec,
            cam_stale=(env_b._missed_cam_frames > 0),
        )
        assert abs(va - vb) < 1e-6
        assert abs(wa - wb) < 1e-6
        _, _, ta, _, _ = env_a.step_vw(va / 100.0, wa)
        _, _, tb, _, _ = env_b.step_vw(vb / 100.0, wb)
        assert not ta and not tb
    env_a.close()
    env_b.close()


def test_parallel_enhancer_all_4_layers_closed_loop_stability() -> None:
    from models.onnx_controller import OnnxTrackingController
    from models.parallel_enhancer import ParallelEnhancerConfig

    onnx_path = Path("models/tracking_policy.onnx")
    if not onnx_path.exists():
        pytest.skip("models/tracking_policy.onnx not present")

    sc = {
        "traj_type": "eight",
        "scale_x": 0.27,
        "scale_y": 0.27,
        "center_x": 0.0,
        "center_y": 0.0,
        "v_nom": 0.32,
        "reverse": False,
        "phase_offset": 0.0,
        "slip_depth": 0.05,
        "cam_delay_s": 0.04,
        "load_kg": 0.4,
        "deadzone_pwm": 4.0,
        "rf_p_drop": 0.02,
        "cam_p_drop": 0.02,
        "motor_lag_s": 0.05,
        "lat_slip_coeff": 0.04,
        "init_pos_err_m": 0.0,
        "init_ang_err_rad": 0.0,
    }
    env = MobileRobotTrackingEnv(fixed_scenario=sc, ang_spike_prob=0.0, seed=7)
    env.reset()
    ctrl = OnnxTrackingController(onnx_path, enhancer_config=ParallelEnhancerConfig())
    ctrl.reset()
    ctes = []
    for _ in range(120):
        v_cm, w_rad = ctrl.step_from_akf_telemetry(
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
        assert math.isfinite(v_cm) and math.isfinite(w_rad)
        _, _, term, _, info = env.step_vw(v_cm / 100.0, w_rad)
        assert not term
        ctes.append(info["cte_cm"])
    assert ctrl.enhancer is not None
    assert 0.75 <= ctrl.enhancer.steering_gain_hat <= 1.35
    assert float(np.mean(ctes)) < 3.0
    env.close()


def test_sim2real_protocol_akf_and_dry_run(tmp_path: Path) -> None:
    from deploy.camera_bridge import AdaptiveKalman6D
    from deploy.run_sim2real import format_vw_command, parse_pose_packet, run_dry_run_episode

    assert format_vw_command(120.0, -9.0) == "v:50.00,w:-3.0000\n"
    pkt = parse_pose_packet('{"x_cm": 12.5, "y_cm": -4.0, "phi_deg": 45.0, "quality": 0.9}')
    assert pkt is not None and abs(pkt["x_cm"] - 12.5) < 1e-6
    pkt_csv = parse_pose_packet("12.5, -4.0, 45.0")
    assert pkt_csv is not None and abs(pkt_csv["phi_deg"] - 45.0) < 1e-6

    akf = AdaptiveKalman6D(dt=1.0 / 30.0)
    for k in range(10):
        akf.update(float(k) * 0.5, 0.0, 0.0, quality=1.0)
    x_cm, y_cm, phi_deg, vx_cms, _, _ = akf.get_akf_telemetry()
    assert math.isfinite(x_cm) and math.isfinite(y_cm) and math.isfinite(phi_deg)
    assert vx_cms > 0.0

    onnx_path = Path("models/tracking_policy.onnx")
    if not onnx_path.exists():
        pytest.skip("models/tracking_policy.onnx not present")

    log_csv = tmp_path / "dry_run.csv"
    res = run_dry_run_episode(onnx_path=onnx_path, traj_type="circle", steps=80, log_csv=log_csv)
    assert res["started"] and res["stopped"]
    assert not res["oob"]
    assert res["cte_rmse_cm"] < 2.0
    assert log_csv.exists()
