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
    Compatible with Stable-Baselines3 `MlpPolicy` (`include_image=False`)
    and `MultiInputPolicy` (`include_image=True`).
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
                if frame is not None and frame.ndim == 4:
                    image_shape = frame[min(agent_index, frame.shape[0] - 1)].shape
                elif frame is not None and frame.ndim == 3:
                    image_shape = frame.shape
                else:
                    image_shape = (128, 128, 3)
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
        if image is not None and image.ndim == 4:
            image = image[min(self.agent_index, image.shape[0] - 1)]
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
    Supports optional `include_image=True` for IMG1/IMG2 multi-agent vision.
    """

    metadata = {"name": "simengine_parallel_v2"}

    def __init__(
        self,
        map_name: str = DEFAULT_MAP_NAME,
        camera: bool = False,
        include_image: bool = False,
        image_shape: Optional[Tuple[int, int, int]] = None,
        connect_timeout: float = 25.0,
    ) -> None:
        self.include_image = include_image or camera
        self.client = SimEngineClient(
            map_name=map_name,
            camera=self.include_image,
            connect_timeout=connect_timeout,
        )
        self.possible_agents: List[str] = list(self.client.agent_ids)
        self.agents: List[str] = list(self.possible_agents)

        if self.include_image and image_shape is None:
            frame = self.client.read_camera()
            if frame is not None and frame.ndim == 4:
                image_shape = frame.shape[1:]
            elif frame is not None and frame.ndim == 3:
                image_shape = frame.shape
            else:
                image_shape = (64, 64, 3)
        self._image_shape = image_shape

        if _HAS_GYM:
            vec_spaces = {
                aid: spaces.Box(low=-np.inf, high=np.inf, shape=(self.client.obs_dim,), dtype=np.float32)
                for aid in self.possible_agents
            }
            if self.include_image and self._image_shape is not None:
                self.observation_spaces = {
                    aid: spaces.Dict(
                        {
                            "obs": vec_spaces[aid],
                            "image": spaces.Box(low=0, high=255, shape=self._image_shape, dtype=np.uint8),
                        }
                    )
                    for aid in self.possible_agents
                }
            else:
                self.observation_spaces = vec_spaces
            self.action_spaces = {
                aid: spaces.Box(low=-1.0, high=1.0, shape=(self.client.action_dim,), dtype=np.float32)
                for aid in self.possible_agents
            }

    def _pack_obs(self, obs_dict: Dict[str, np.ndarray], frame: Optional[np.ndarray]) -> Dict[str, Any]:
        if not self.include_image:
            return obs_dict
        if frame is None:
            frame = self.client.read_camera()
        out: Dict[str, Any] = {}
        fallback_shape = self._image_shape or (64, 64, 3)
        for i, aid in enumerate(self.possible_agents):
            if frame is not None and frame.ndim == 4 and i < frame.shape[0]:
                img = frame[i]
            elif frame is not None and frame.ndim == 3:
                img = frame
            else:
                img = np.zeros(fallback_shape, dtype=np.uint8)
            out[aid] = {"obs": obs_dict[aid], "image": img}
        return out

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
        return self._pack_obs(obs, None), infos

    def step(self, actions: Dict[str, np.ndarray]):
        res = self.client.step(actions)
        infos = {aid: dict(res.infos) for aid in self.possible_agents}
        if all(res.terminated.get(aid, False) or res.truncated.get(aid, False) for aid in self.possible_agents):
            self.agents = []
        return self._pack_obs(res.obs, res.image), res.rewards, res.terminated, res.truncated, infos

    def close(self) -> None:
        self.client.close()
