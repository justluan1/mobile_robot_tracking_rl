"""Asymmetric Actor-Critic Policy (Actor 32D -> Critic 46D) compatible with SB3 PPO & gSDE."""

from typing import Tuple, Type

import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy


class AsymmetricMlpExtractor(nn.Module):
    """Slices features[:, :actor_dim] for Actor MLP and passes full features to Critic MLP."""

    def __init__(
        self,
        feature_dim: int,
        actor_dim: int = 32,
        hidden_dim: int = 256,
        activation_fn: Type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(feature_dim)
        self.latent_dim_pi = int(hidden_dim)
        self.latent_dim_vf = int(hidden_dim)

        self.policy_net = nn.Sequential(
            nn.Linear(self.actor_dim, hidden_dim),
            activation_fn(),
            nn.Linear(hidden_dim, hidden_dim),
            activation_fn(),
        )
        self.value_net = nn.Sequential(
            nn.Linear(self.critic_dim, hidden_dim),
            activation_fn(),
            nn.Linear(hidden_dim, hidden_dim),
            activation_fn(),
        )

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features[:, : self.actor_dim])

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features[:, : self.critic_dim])


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """Actor observes clean 32D sensor/preview state; Critic accesses 46D privileged truth."""

    def __init__(self, *args, actor_dim: int = 32, **kwargs) -> None:
        self.actor_dim = int(actor_dim)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        hidden_dim = 256
        if isinstance(self.net_arch, dict) and "pi" in self.net_arch and len(self.net_arch["pi"]) > 0:
            hidden_dim = int(self.net_arch["pi"][0])
        self.mlp_extractor = AsymmetricMlpExtractor(
            feature_dim=self.features_dim,
            actor_dim=self.actor_dim,
            hidden_dim=hidden_dim,
            activation_fn=self.activation_fn,
        ).to(self.device)
