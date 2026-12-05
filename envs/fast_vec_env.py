"""Pure-NumPy SubprocVecEnv avoiding PyTorch DLL duplication across Windows workers."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import multiprocessing as mp
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices, VecEnvObs, VecEnvStepReturn


def _worker(
    remote: mp.connection.Connection,
    parent_remote: mp.connection.Connection,
    env_fns_pickled: List[Callable[[], Any]],
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    parent_remote.close()
    envs = [fn() for fn in env_fns_pickled]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                actions = data
                obs_list, rews, dones, infos = [], [], [], []
                for env, act in zip(envs, actions):
                    ob, rew, term, trunc, info = env.step(act)
                    done = bool(term or trunc)
                    if done:
                        info = dict(info)
                        info["terminal_observation"] = ob
                        ob, _ = env.reset()
                    obs_list.append(ob)
                    rews.append(rew)
                    dones.append(done)
                    infos.append(info)
                remote.send((np.asarray(obs_list, dtype=np.float32), np.asarray(rews, dtype=np.float32), np.asarray(dones, dtype=bool), infos))
            elif cmd == "reset":
                obs_list = []
                for env in envs:
                    ob, _ = env.reset()
                    obs_list.append(ob)
                remote.send(np.asarray(obs_list, dtype=np.float32))
            elif cmd == "close":
                for env in envs:
                    env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((envs[0].observation_space, envs[0].action_space))
            elif cmd == "env_method":
                m_name, m_args, m_kwargs = data
                res = [getattr(env, m_name)(*m_args, **m_kwargs) for env in envs]
                remote.send(res)
            elif cmd == "reset_batch":
                obs_list = [
                    env.reset_scenario(sc, sd, sp)
                    for env, (sc, sd, sp) in zip(envs, data)
                ]
                remote.send(np.asarray(obs_list, dtype=np.float32))
            else:
                raise NotImplementedError(f"Unknown command: {cmd}")
    except EOFError:
        pass


class FastSubprocVecEnv(VecEnv):
    """Shards multiple pure-NumPy environments across a controlled pool of worker processes."""

    def __init__(self, env_fns: Sequence[Callable[[], Any]], num_workers: int = 8) -> None:
        self.num_envs = len(env_fns)
        self.num_workers = max(1, min(num_workers, self.num_envs))
        ctx = mp.get_context("spawn")

        shards: List[List[Callable[[], Any]]] = [[] for _ in range(self.num_workers)]
        for idx, fn in enumerate(env_fns):
            shards[idx % self.num_workers].append(fn)
        self._shard_sizes = [len(s) for s in shards]

        self._remotes: List[mp.connection.Connection] = []
        self._work_remotes: List[mp.connection.Connection] = []
        self._procs: List[mp.Process] = []
        for shard in shards:
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child_conn, parent_conn, shard), daemon=True)
            proc.start()
            child_conn.close()
            self._remotes.append(parent_conn)
            self._work_remotes.append(child_conn)
            self._procs.append(proc)

        self._remotes[0].send(("get_spaces", None))
        obs_space, act_space = self._remotes[0].recv()
        super().__init__(self.num_envs, obs_space, act_space)
        self._pending_actions: Optional[np.ndarray] = None
        self.closed = False

    def reset(self) -> VecEnvObs:
        for rem in self._remotes:
            rem.send(("reset", None))
        obs_chunks = [rem.recv() for rem in self._remotes]
        return np.concatenate(obs_chunks, axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)
        offset = 0
        for rem, sz in zip(self._remotes, self._shard_sizes):
            rem.send(("step", self._pending_actions[offset : offset + sz]))
            offset += sz

    def step_wait(self) -> VecEnvStepReturn:
        obs_chunks, rew_chunks, done_chunks = [], [], []
        infos: List[Dict[str, Any]] = []
        for rem in self._remotes:
            obs_c, rew_c, done_c, info_c = rem.recv()
            obs_chunks.append(obs_c)
            rew_chunks.append(rew_c)
            done_chunks.append(done_c)
            infos.extend(info_c)
        return (
            np.concatenate(obs_chunks, axis=0),
            np.concatenate(rew_chunks, axis=0),
            np.concatenate(done_chunks, axis=0),
            infos,
        )

    def close(self) -> None:
        if self.closed:
            return
        for rem in self._remotes:
            try:
                rem.send(("close", None))
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
        self.closed = True

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        return [None] * self.num_envs

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        return None

    def env_method(self, method_name: str, *method_args: Any, indices: VecEnvIndices = None, **method_kwargs: Any) -> List[Any]:
        if self.closed:
            return []
        for rem in self._remotes:
            rem.send(("env_method", (method_name, method_args, method_kwargs)))
        out: List[Any] = []
        for rem in self._remotes:
            out.extend(rem.recv())
        return out

    def reset_scenarios_batch(self, batch: Sequence[Any]) -> np.ndarray:
        """Reset each env with its own (scenario, seed, ang_spike_prob) in 1 round-trip."""
        offset = 0
        for rem, sz in zip(self._remotes, self._shard_sizes):
            rem.send(("reset_batch", batch[offset : offset + sz]))
            offset += sz
        obs_chunks = [rem.recv() for rem in self._remotes]
        return np.concatenate(obs_chunks, axis=0)

    def env_is_wrapped(self, wrapper_class: Any, indices: VecEnvIndices = None) -> List[bool]:
        return [False] * self.num_envs
