"""Optional Gymnasium and PettingZoo wrappers built on top of SimEngineClient."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .client import SimEngineClient
from .protocol import DEFAULT_MAP_NAME

try:
    import gymnasium as gym
    from gymnasium import spaces

    _HAS_GYM = True
except ImportError:
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]
    _HAS_GYM = False

try:
    from pettingzoo import ParallelEnv as _PZParallelEnv  # type: ignore

    _HAS_PETTINGZOO = True
except ImportError:
    _PZParallelEnv = object  # type: ignore[assignment,misc]
    _HAS_PETTINGZOO = False


def _require_gym() -> None:
    if not _HAS_GYM:
        raise ImportError(
            "gymnasium is required for SimEngineGymEnv / spaces. Install with: pip install -e '.[gym]'"
        )


class SimEngineGymEnv(gym.Env if _HAS_GYM else object):  # type: ignore[misc]
    """
    Standard Gymnasium single-agent wrapper around `SimEngineClient`.
    Compatible with Stable-Baselines3:
      - `PPO("MlpPolicy", env)` when `include_image=False`
      - `PPO("MultiInputPolicy", env)` when `include_image=True`
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        map_name: str = DEFAULT_MAP_NAME,
        include_image: bool = False,
        agent_index: int = 0,
        image_shape: Optional[Tuple[int, int, int]] = None,
        connect_timeout: float = 25.0,
    ) -> None:
        _require_gym()
        super().__init__()

        self.client = SimEngineClient(
            map_name=map_name,
            camera=include_image,
            connect_timeout=connect_timeout,
        )
        self.include_image = include_image
        self.agent_index = agent_index
        self.agent_id = self.client.agent_ids[min(agent_index, self.client.num_agents - 1)]

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.client.action_dim,), dtype=np.float32
        )

        vec_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.client.obs_dim,), dtype=np.float32
        )
        if include_image:
            if image_shape is None:
                frame = self.client.read_camera()
                image_shape = frame.shape if frame is not None else (128, 128, 3)
            self._image_shape = image_shape
            self.observation_space = spaces.Dict(
                {
                    "vector": vec_space,
                    "image": spaces.Box(low=0, high=255, shape=image_shape, dtype=np.uint8),
                }
            )
        else:
            self._image_shape = None
            self.observation_space = vec_space

    def _wrap_obs(self, vec: np.ndarray, image: Optional[np.ndarray] = None):
        if not self.include_image:
            return vec
        if image is None:
            image = self.client.read_camera()
        if image is None or (self._image_shape is not None and image.shape != self._image_shape):
            image = np.zeros(self._image_shape or (128, 128, 3), dtype=np.uint8)
        return {"vector": vec, "image": image}

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            super().reset(seed=seed)
        obs_dict = self.client.reset()
        return self._wrap_obs(obs_dict[self.agent_id]), {}

    def step(self, action: np.ndarray):
        res = self.client.step({self.agent_id: action})
        obs = self._wrap_obs(res.obs[self.agent_id], res.image)
        rew = res.rewards[self.agent_id]
        term = res.terminated[self.agent_id]
        trunc = res.truncated[self.agent_id]
        return obs, rew, term, trunc, res.infos

    def close(self) -> None:
        self.client.close()


class SimEngineParallelEnv(_PZParallelEnv):  # type: ignore[misc]
    """
    Multi-agent ParallelEnv wrapper around `SimEngineClient`.
    Works natively with PettingZoo when installed, and degrades cleanly without a hard dependency.
    """

    metadata = {"name": "simengine_parallel_v1"}

    def __init__(self, map_name: str = DEFAULT_MAP_NAME, camera: bool = False, connect_timeout: float = 25.0) -> None:
        self.client = SimEngineClient(map_name=map_name, camera=camera, connect_timeout=connect_timeout)
        self.possible_agents: List[str] = list(self.client.agent_ids)
        self.agents: List[str] = list(self.possible_agents)

        if _HAS_GYM:
            self.observation_spaces = {
                aid: spaces.Box(low=-np.inf, high=np.inf, shape=(self.client.obs_dim,), dtype=np.float32)
                for aid in self.possible_agents
            }
            self.action_spaces = {
                aid: spaces.Box(low=-1.0, high=1.0, shape=(self.client.action_dim,), dtype=np.float32)
                for aid in self.possible_agents
            }

    def observation_space(self, agent: str):
        _require_gym()
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        _require_gym()
        return self.action_spaces[agent]

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        self.agents = list(self.possible_agents)
        obs = self.client.reset()
        infos = {aid: {} for aid in self.agents}
        return obs, infos

    def step(self, actions: Dict[str, np.ndarray]):
        res = self.client.step(actions)
        infos = {aid: dict(res.infos) for aid in self.possible_agents}
        if all(res.terminated.get(aid, False) or res.truncated.get(aid, False) for aid in self.possible_agents):
            self.agents = []
        return res.obs, res.rewards, res.terminated, res.truncated, infos

    def close(self) -> None:
        self.client.close()
