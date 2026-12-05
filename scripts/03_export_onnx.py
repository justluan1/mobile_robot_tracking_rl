"""Export 10M Sub-1cm Residual PPO Actor + VecNormalize stats to ONNX and verify latency."""

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.mobile_robot_tracking_env import MobileRobotTrackingEnv


class FusedTrackingActor(nn.Module):
    """Wraps actor-slice VecNormalize + SB3 deterministic Mean Actor MLP into a single ONNX graph."""

    def __init__(
        self,
        policy: nn.Module,
        obs_mean: np.ndarray,
        obs_var: np.ndarray,
        epsilon: float,
        clip_obs: float,
    ) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_inv_std", torch.tensor(1.0 / np.sqrt(obs_var + epsilon), dtype=torch.float32))
        self.clip_obs = float(clip_obs)

        self.features_extractor = policy.features_extractor
        self.pi_mlp = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, raw_obs: torch.Tensor) -> torch.Tensor:
        norm_obs = torch.clamp((raw_obs - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        feats = self.features_extractor(norm_obs)
        latent_pi = self.pi_mlp(feats)
        actions = torch.clamp(self.action_net(latent_pi), -1.0, 1.0)
        return actions


def export_actor_onnx(
    model: PPO,
    vec_norm: VecNormalize,
    onnx_path: Path,
    repo_onnx_path: Path | None = None,
) -> tuple[float, float]:
    """Export Deterministic Mean Actor (32D on Omega) to ONNX and verify SB3-vs-ORT parity & speed."""
    model.policy.eval()
    critic_dim = int(model.observation_space.shape[0])
    actor_dim = int(getattr(model.policy, "actor_dim", critic_dim))

    fused = FusedTrackingActor(
        policy=model.policy,
        obs_mean=vec_norm.obs_rms.mean[:actor_dim],
        obs_var=vec_norm.obs_rms.var[:actor_dim],
        epsilon=vec_norm.epsilon,
        clip_obs=vec_norm.clip_obs,
    ).eval()

    dummy_in = torch.zeros((1, actor_dim), dtype=torch.float32)
    torch.onnx.export(
        fused,
        dummy_in,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["raw_obs"],
        output_names=["residual_action"],
        dynamic_axes={"raw_obs": {0: "batch"}, "residual_action": {0: "batch"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    if repo_onnx_path is not None:
        shutil.copy2(onnx_path, repo_onnx_path)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    raw_samples = rng.normal(0.0, 1.5, size=(128, actor_dim)).astype(np.float32)

    max_diff = 0.0
    for i in range(len(raw_samples)):
        raw_i = raw_samples[i : i + 1]
        pad_raw = np.zeros((1, critic_dim), dtype=np.float32)
        pad_raw[:, :actor_dim] = raw_i
        norm_i = vec_norm.normalize_obs(pad_raw)
        sb3_act, _ = model.predict(norm_i, deterministic=True)
        sb3_act = np.clip(sb3_act, -1.0, 1.0)
        ort_act = sess.run(["residual_action"], {"raw_obs": raw_i})[0]
        max_diff = max(max_diff, float(np.max(np.abs(sb3_act - ort_act))))

    single = raw_samples[0:1]
    for _ in range(300):
        sess.run(["residual_action"], {"raw_obs": single})
    n_iters = 5000
    t0 = time.perf_counter()
    for _ in range(n_iters):
        sess.run(["residual_action"], {"raw_obs": single})
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    return max_diff, dt_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fused ONNX policy for Mobile_Robot_1 deployment.")
    parser.add_argument("--weights-dir", type=str, default=r"D:\02_Projects\Control_RL\03_datasets_weights\mobile_robot_tracking_rl")
    parser.add_argument("--repo-models-dir", type=str, default=str(PROJECT_ROOT / "models"))
    parser.add_argument("--tag", type=str, default="46M", help="Checkpoint tag suffix (e.g. 46M or 40M).")
    args = parser.parse_args()

    wdir = Path(args.weights_dir)
    repo_models = Path(args.repo_models_dir)
    repo_models.mkdir(parents=True, exist_ok=True)

    model_path = wdir / f"best_sub1cm_{args.tag}.zip"
    norm_path = wdir / f"vec_normalize_{args.tag}.pkl"
    onnx_path = wdir / "tracking_policy.onnx"
    repo_onnx_path = repo_models / "tracking_policy.onnx"

    dummy_vec = DummyVecEnv([lambda: MobileRobotTrackingEnv()])
    vec_norm = VecNormalize.load(str(norm_path), dummy_vec)
    vec_norm.training = False
    vec_norm.norm_reward = False
    model = PPO.load(str(model_path), device="cpu")

    max_diff, dt_ms = export_actor_onnx(model, vec_norm, onnx_path, repo_onnx_path)
    actor_dim = int(getattr(model.policy, "actor_dim", model.observation_space.shape[0]))

    vec_norm.close()
    print(f"[ONNX] Exported {actor_dim}D Deterministic Actor: {onnx_path} ({onnx_path.stat().st_size} bytes)")
    print(f"[ONNX] Copied to repo: {repo_onnx_path} ({repo_onnx_path.stat().st_size} bytes)")
    print(f"[ONNX] Parity max |SB3 - ORT| = {max_diff:.2e}")
    print(f"[ONNX] Single-step CPU latency = {dt_ms:.4f} ms/step ({1000.0 / dt_ms:,.0f} Hz)")


if __name__ == "__main__":
    main()
