"""Warm-Start / Weight-Transfer utilities for 18D -> 24D Residual RL curriculum."""

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv
from models.asymmetric_policy import AsymmetricActorCriticPolicy


def linear_schedule(
    initial_value: float, final_value: float, start_steps: int = 0, target_steps: int = 1
) -> Callable[[float], float]:
    """Exact stage-aware LR schedule safe with SB3 reset_num_timesteps=False."""
    span = max(1, int(target_steps) - int(start_steps))

    def _func(progress_remaining: float) -> float:
        cur_steps = float(target_steps) * (1.0 - float(progress_remaining))
        frac = min(1.0, max(0.0, (cur_steps - float(start_steps)) / float(span)))
        return float(initial_value + (final_value - initial_value) * frac)

    return _func


def load_legacy_18_vec_norm(norm_pkl: Path) -> VecNormalize:
    """Load an 18-dim VecNormalize pickle cleanly even when env defaults to 24 dims."""
    import gymnasium as gym

    old_dummy = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    old_dummy.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(18,), dtype=np.float32)
    old_vec = VecNormalize.load(str(norm_pkl), old_dummy)
    old_vec.training = False
    old_vec.norm_reward = False
    return old_vec


def load_legacy_24_vec_norm(norm_pkl: Path) -> VecNormalize:
    """Load a 24-dim VecNormalize pickle cleanly when env defaults to 26 dims."""
    import gymnasium as gym

    old_dummy = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    old_dummy.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(24,), dtype=np.float32)
    old_vec = VecNormalize.load(str(norm_pkl), old_dummy)
    old_vec.training = False
    old_vec.norm_reward = False
    return old_vec


def build_warm_started_ppo_24to26(
    vec_env: VecNormalize,
    old_zip: Path,
    old_norm_pkl: Path,
    learning_rate: float | Callable[[float], float],
    ent_coef: float,
    device: str = "cuda",
    seed: int = 42,
    n_steps: int = 512,
    batch_size: int = 1024,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    tensorboard_log: str | None = None,
) -> PPO:
    """Zero-padded transfer of 18M 24-dim PPO & VecNormalize into 26-dim Safe Physics RL."""
    old_vec = load_legacy_24_vec_norm(old_norm_pkl)
    old_model = PPO.load(str(old_zip), device="cpu")
    old_vec.close()

    # Copy first 24 stats; initialize new dims [24:26] to mean=0.0, var=1.0
    vec_env.obs_rms.mean[:24] = old_vec.obs_rms.mean[:24].copy()
    vec_env.obs_rms.var[:24] = old_vec.obs_rms.var[:24].copy()
    vec_env.obs_rms.mean[24:] = 0.0
    vec_env.obs_rms.var[24:] = 1.0
    vec_env.obs_rms.count = float(old_vec.obs_rms.count)
    vec_env.ret_rms.mean = float(old_vec.ret_rms.mean)
    vec_env.ret_rms.var = float(old_vec.ret_rms.var)
    vec_env.ret_rms.count = float(old_vec.ret_rms.count)

    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        log_std_init=float(old_model.policy.log_std.detach().mean().cpu().item()),
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )
    new_model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        device=device,
        seed=seed,
        verbose=1,
    )

    with torch.no_grad():
        old_pi0 = old_model.policy.mlp_extractor.policy_net[0]
        new_pi0 = new_model.policy.mlp_extractor.policy_net[0]
        new_pi0.weight[:, :24].copy_(old_pi0.weight.to(new_pi0.weight.device))
        new_pi0.weight[:, 24:].zero_()
        new_pi0.bias.copy_(old_pi0.bias.to(new_pi0.bias.device))

        old_vf0 = old_model.policy.mlp_extractor.value_net[0]
        new_vf0 = new_model.policy.mlp_extractor.value_net[0]
        new_vf0.weight[:, :24].copy_(old_vf0.weight.to(new_vf0.weight.device))
        new_vf0.weight[:, 24:].zero_()
        new_vf0.bias.copy_(old_vf0.bias.to(new_vf0.bias.device))

        for idx in (2,):
            new_model.policy.mlp_extractor.policy_net[idx].weight.copy_(
                old_model.policy.mlp_extractor.policy_net[idx].weight.to(new_pi0.weight.device)
            )
            new_model.policy.mlp_extractor.policy_net[idx].bias.copy_(
                old_model.policy.mlp_extractor.policy_net[idx].bias.to(new_pi0.bias.device)
            )
            new_model.policy.mlp_extractor.value_net[idx].weight.copy_(
                old_model.policy.mlp_extractor.value_net[idx].weight.to(new_vf0.weight.device)
            )
            new_model.policy.mlp_extractor.value_net[idx].bias.copy_(
                old_model.policy.mlp_extractor.value_net[idx].bias.to(new_vf0.bias.device)
            )

        new_model.policy.action_net.weight.copy_(
            old_model.policy.action_net.weight.to(new_model.policy.action_net.weight.device)
        )
        new_model.policy.action_net.bias.copy_(
            old_model.policy.action_net.bias.to(new_model.policy.action_net.bias.device)
        )
        new_model.policy.value_net.weight.copy_(
            old_model.policy.value_net.weight.to(new_model.policy.value_net.weight.device)
        )
        new_model.policy.value_net.bias.copy_(
            old_model.policy.value_net.bias.to(new_model.policy.value_net.bias.device)
        )
        new_model.policy.log_std.copy_(old_model.policy.log_std.to(new_model.policy.log_std.device))

    return new_model


def build_warm_started_ppo(
    vec_env: VecNormalize,
    old_zip: Path,
    old_norm_pkl: Path,
    learning_rate: float | Callable[[float], float],
    ent_coef: float,
    device: str = "cuda",
    seed: int = 42,
    n_steps: int = 512,
    batch_size: int = 1024,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    tensorboard_log: str | None = None,
) -> PPO:
    """Transfer 2.5M 18-dim PPO weights & VecNormalize stats into a 24-dim Residual PPO."""
    old_vec = load_legacy_18_vec_norm(old_norm_pkl)
    old_model = PPO.load(str(old_zip), device="cpu")
    old_vec.close()

    # Transfer running normalization stats for original 18 dims; leave dims 18:24 unit-initialized
    vec_env.obs_rms.mean[:18] = old_vec.obs_rms.mean[:18].copy()
    vec_env.obs_rms.var[:18] = old_vec.obs_rms.var[:18].copy()
    vec_env.obs_rms.count = float(old_vec.obs_rms.count)
    vec_env.ret_rms.mean = float(old_vec.ret_rms.mean)
    vec_env.ret_rms.var = float(old_vec.ret_rms.var)
    vec_env.ret_rms.count = float(old_vec.ret_rms.count)

    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        log_std_init=-1.6,
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )
    new_model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        device=device,
        seed=seed,
        verbose=1,
    )

    rng = np.random.default_rng(seed)
    with torch.no_grad():
        old_pi0 = old_model.policy.mlp_extractor.policy_net[0]
        new_pi0 = new_model.policy.mlp_extractor.policy_net[0]
        new_pi0.weight[:, :18].copy_(old_pi0.weight.to(new_pi0.weight.device))
        extra_pi = torch.tensor(rng.normal(0.0, 1e-3, size=(new_pi0.weight.shape[0], 6)), dtype=torch.float32)
        new_pi0.weight[:, 18:].copy_(extra_pi.to(new_pi0.weight.device))
        new_pi0.bias.copy_(old_pi0.bias.to(new_pi0.bias.device))

        old_vf0 = old_model.policy.mlp_extractor.value_net[0]
        new_vf0 = new_model.policy.mlp_extractor.value_net[0]
        new_vf0.weight[:, :18].copy_(old_vf0.weight.to(new_vf0.weight.device))
        extra_vf = torch.tensor(rng.normal(0.0, 1e-3, size=(new_vf0.weight.shape[0], 6)), dtype=torch.float32)
        new_vf0.weight[:, 18:].copy_(extra_vf.to(new_vf0.weight.device))
        new_vf0.bias.copy_(old_vf0.bias.to(new_vf0.bias.device))

        # Copy deeper hidden layers verbatim (layer index 2 is Linear(256, 256) after Tanh)
        for idx in (2,):
            new_model.policy.mlp_extractor.policy_net[idx].weight.copy_(
                old_model.policy.mlp_extractor.policy_net[idx].weight.to(new_pi0.weight.device)
            )
            new_model.policy.mlp_extractor.policy_net[idx].bias.copy_(
                old_model.policy.mlp_extractor.policy_net[idx].bias.to(new_pi0.bias.device)
            )
            new_model.policy.mlp_extractor.value_net[idx].weight.copy_(
                old_model.policy.mlp_extractor.value_net[idx].weight.to(new_vf0.weight.device)
            )
            new_model.policy.mlp_extractor.value_net[idx].bias.copy_(
                old_model.policy.mlp_extractor.value_net[idx].bias.to(new_vf0.bias.device)
            )

        # Gentle scaling of action head for smooth transition to Residual control around v_ff, w_ff
        new_model.policy.action_net.weight.copy_(
            0.05 * old_model.policy.action_net.weight.to(new_model.policy.action_net.weight.device)
        )
        new_model.policy.action_net.bias.zero_()

        # Value head re-scaled cleanly for multi-scale sub-cm reward
        new_model.policy.value_net.weight.copy_(
            old_model.policy.value_net.weight.to(new_model.policy.value_net.weight.device)
        )
        new_model.policy.value_net.bias.copy_(
            old_model.policy.value_net.bias.to(new_model.policy.value_net.bias.device)
        )

    return new_model


def load_legacy_26_vec_norm(norm_pkl: Path) -> VecNormalize:
    """Load a 26-dim VecNormalize pickle cleanly when env outputs 46 dims."""
    import gymnasium as gym

    old_dummy = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    old_dummy.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(26,), dtype=np.float32)
    old_vec = VecNormalize.load(str(norm_pkl), old_dummy)
    old_vec.training = False
    old_vec.norm_reward = False
    return old_vec


def build_warm_started_omega_ppo(
    vec_env: VecNormalize,
    old_zip: Path,
    old_norm_pkl: Path,
    learning_rate,
    ent_coef: float,
    device: str = "cuda",
    seed: int = 42,
    n_steps: int = 512,
    batch_size: int = 1024,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    use_sde: bool = True,
    sde_sample_freq: int = 4,
    tensorboard_log: str | None = None,
) -> PPO:
    """Transfer 40M 26-dim PPO -> Omega 32D Actor / 46D Privileged Critic with gSDE."""
    old_vec = load_legacy_26_vec_norm(old_norm_pkl)
    old_model = PPO.load(str(old_zip), device="cpu")
    old_vec.close()

    vec_env.obs_rms.mean[:25] = old_vec.obs_rms.mean[:25].copy()
    vec_env.obs_rms.var[:25] = old_vec.obs_rms.var[:25].copy()
    vec_env.obs_rms.mean[25:] = 0.0
    vec_env.obs_rms.var[25:] = 1.0
    vec_env.obs_rms.count = float(old_vec.obs_rms.count)
    vec_env.ret_rms.mean = float(old_vec.ret_rms.mean)
    vec_env.ret_rms.var = float(old_vec.ret_rms.var)
    vec_env.ret_rms.count = float(old_vec.ret_rms.count)

    policy_kwargs = dict(
        actor_dim=32,
        activation_fn=torch.nn.Tanh,
        log_std_init=-5.4,
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )
    new_model = PPO(
        policy=AsymmetricActorCriticPolicy,
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        use_sde=use_sde,
        sde_sample_freq=sde_sample_freq,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        device=device,
        seed=seed,
        verbose=1,
    )

    with torch.no_grad():
        old_pi0 = old_model.policy.mlp_extractor.policy_net[0]
        new_pi0 = new_model.policy.mlp_extractor.policy_net[0]
        new_pi0.weight[:, :25].copy_(old_pi0.weight[:, :25].to(new_pi0.weight.device))
        new_pi0.weight[:, 25:32].zero_()
        new_pi0.bias.copy_(old_pi0.bias.to(new_pi0.bias.device))

        old_vf0 = old_model.policy.mlp_extractor.value_net[0]
        new_vf0 = new_model.policy.mlp_extractor.value_net[0]
        new_vf0.weight[:, :25].copy_(old_vf0.weight[:, :25].to(new_vf0.weight.device))
        new_vf0.weight[:, 25:46].zero_()
        new_vf0.bias.copy_(old_vf0.bias.to(new_vf0.bias.device))

        for idx in (2,):
            new_model.policy.mlp_extractor.policy_net[idx].weight.copy_(
                old_model.policy.mlp_extractor.policy_net[idx].weight.to(new_pi0.weight.device)
            )
            new_model.policy.mlp_extractor.policy_net[idx].bias.copy_(
                old_model.policy.mlp_extractor.policy_net[idx].bias.to(new_pi0.bias.device)
            )
            new_model.policy.mlp_extractor.value_net[idx].weight.copy_(
                old_model.policy.mlp_extractor.value_net[idx].weight.to(new_vf0.weight.device)
            )
            new_model.policy.mlp_extractor.value_net[idx].bias.copy_(
                old_model.policy.mlp_extractor.value_net[idx].bias.to(new_vf0.bias.device)
            )

        new_model.policy.action_net.weight.copy_(
            old_model.policy.action_net.weight.to(new_model.policy.action_net.weight.device)
        )
        new_model.policy.action_net.bias.copy_(
            old_model.policy.action_net.bias.to(new_model.policy.action_net.bias.device)
        )
        new_model.policy.value_net.weight.copy_(
            old_model.policy.value_net.weight.to(new_model.policy.value_net.weight.device)
        )
        new_model.policy.value_net.bias.copy_(
            old_model.policy.value_net.bias.to(new_model.policy.value_net.bias.device)
        )

    return new_model


def load_46_vec_norm(norm_pkl: Path) -> VecNormalize:
    """Load a 46-dim VecNormalize pickle cleanly when env outputs 52 dims."""
    import gymnasium as gym

    old_dummy = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    old_dummy.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(46,), dtype=np.float32)
    old_vec = VecNormalize.load(str(norm_pkl), old_dummy)
    old_vec.training = False
    old_vec.norm_reward = False
    return old_vec


def build_warm_started_wheel38_ppo(
    vec_env: VecNormalize,
    old_zip: Path,
    old_norm_pkl: Path,
    learning_rate,
    ent_coef: float,
    device: str = "cuda",
    seed: int = 42,
    n_steps: int = 512,
    batch_size: int = 1024,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.10,
    target_kl: float | None = 0.010,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    use_sde: bool = True,
    sde_sample_freq: int = 4,
    log_std_init: float = -5.75,
    tensorboard_log: str | None = None,
) -> PPO:
    """Transfer 88M (32D Actor / 46D Critic) -> 38D Actor / 52D Privileged Critic with weight surgery."""
    old_vec = load_46_vec_norm(old_norm_pkl)
    old_model = PPO.load(str(old_zip), device="cpu")
    old_vec.close()

    vec_env.obs_rms.mean[:32] = old_vec.obs_rms.mean[:32].copy()
    vec_env.obs_rms.var[:32] = old_vec.obs_rms.var[:32].copy()
    vec_env.obs_rms.mean[32:38] = 0.0
    vec_env.obs_rms.var[32:38] = 1.0
    vec_env.obs_rms.mean[38:52] = old_vec.obs_rms.mean[32:46].copy()
    vec_env.obs_rms.var[38:52] = old_vec.obs_rms.var[32:46].copy()
    vec_env.obs_rms.count = float(old_vec.obs_rms.count)
    vec_env.ret_rms.mean = float(old_vec.ret_rms.mean)
    vec_env.ret_rms.var = float(old_vec.ret_rms.var)
    vec_env.ret_rms.count = float(old_vec.ret_rms.count)

    policy_kwargs = dict(
        actor_dim=38,
        activation_fn=torch.nn.Tanh,
        log_std_init=float(log_std_init),
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )
    new_model = PPO(
        policy=AsymmetricActorCriticPolicy,
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        target_kl=target_kl,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        use_sde=use_sde,
        sde_sample_freq=sde_sample_freq,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        device=device,
        seed=seed,
        verbose=1,
    )

    rng = np.random.default_rng(seed)
    with torch.no_grad():
        old_pi0 = old_model.policy.mlp_extractor.policy_net[0]
        new_pi0 = new_model.policy.mlp_extractor.policy_net[0]
        new_pi0.weight[:, :32].copy_(old_pi0.weight[:, :32].to(new_pi0.weight.device))
        extra_pi = torch.tensor(rng.normal(0.0, 1e-3, size=(new_pi0.weight.shape[0], 6)), dtype=torch.float32)
        new_pi0.weight[:, 32:38].copy_(extra_pi.to(new_pi0.weight.device))
        new_pi0.bias.copy_(old_pi0.bias.to(new_pi0.bias.device))

        old_vf0 = old_model.policy.mlp_extractor.value_net[0]
        new_vf0 = new_model.policy.mlp_extractor.value_net[0]
        new_vf0.weight[:, :32].copy_(old_vf0.weight[:, :32].to(new_vf0.weight.device))
        extra_vf = torch.tensor(rng.normal(0.0, 1e-3, size=(new_vf0.weight.shape[0], 6)), dtype=torch.float32)
        new_vf0.weight[:, 32:38].copy_(extra_vf.to(new_vf0.weight.device))
        new_vf0.weight[:, 38:52].copy_(old_vf0.weight[:, 32:46].to(new_vf0.weight.device))
        new_vf0.bias.copy_(old_vf0.bias.to(new_vf0.bias.device))

        for idx in (2,):
            new_model.policy.mlp_extractor.policy_net[idx].weight.copy_(
                old_model.policy.mlp_extractor.policy_net[idx].weight.to(new_pi0.weight.device)
            )
            new_model.policy.mlp_extractor.policy_net[idx].bias.copy_(
                old_model.policy.mlp_extractor.policy_net[idx].bias.to(new_pi0.bias.device)
            )
            new_model.policy.mlp_extractor.value_net[idx].weight.copy_(
                old_model.policy.mlp_extractor.value_net[idx].weight.to(new_vf0.weight.device)
            )
            new_model.policy.mlp_extractor.value_net[idx].bias.copy_(
                old_model.policy.mlp_extractor.value_net[idx].bias.to(new_vf0.bias.device)
            )

        new_model.policy.action_net.weight.copy_(
            old_model.policy.action_net.weight.to(new_model.policy.action_net.weight.device)
        )
        new_model.policy.action_net.bias.copy_(
            old_model.policy.action_net.bias.to(new_model.policy.action_net.bias.device)
        )
        new_model.policy.value_net.weight.copy_(
            old_model.policy.value_net.weight.to(new_model.policy.value_net.weight.device)
        )
        new_model.policy.value_net.bias.copy_(
            old_model.policy.value_net.bias.to(new_model.policy.value_net.bias.device)
        )
        if hasattr(old_model.policy, "log_std") and hasattr(new_model.policy, "log_std"):
            new_model.policy.log_std.copy_(old_model.policy.log_std.to(new_model.policy.log_std.device))

    return new_model
