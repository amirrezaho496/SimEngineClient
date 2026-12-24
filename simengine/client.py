"""High-level, leak-proof SimEngineRL_v4 client with dynamic multi-agent discovery."""

from __future__ import annotations

import atexit
import mmap
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .camera import CameraFrameReader
from .protocol import (
    CMD_RESET,
    CMD_SHUTDOWN,
    CMD_STEP,
    DEFAULT_MAP_NAME,
    HEADER_SIZE,
    I32,
    OFF_ACTION_READY,
    OFF_COMMAND_TYPE,
    OFF_EPISODE_COUNT,
    OFF_GLOBAL_DONE,
    OFF_GLOBAL_TRUNCATED,
    OFF_STATE_READY,
    OFF_STEP_COUNT,
    OFF_TOTAL_COLLISIONS,
    U8,
    ProtocolError,
    compute_offsets,
    parse_and_validate_header,
)

ActionInput = Union[Mapping[str, Sequence[float] | np.ndarray], np.ndarray, Sequence[float]]


@dataclass
class StepResult:
    """Structured return value of `SimEngineClient.step()`."""

    obs: Dict[str, np.ndarray]
    rewards: Dict[str, float]
    terminated: Dict[str, bool]
    truncated: Dict[str, bool]
    infos: Dict[str, Any]
    image: Optional[np.ndarray] = None


class SimEngineClient:
    """
    Leak-proof, context-managed IPC client for SimEngineRL_v4.
    Dynamically discovers `num_agents`, `obs_dim`, `action_dim`, and `agent_ids` from the server header.
    """

    def __init__(
        self,
        map_name: str = DEFAULT_MAP_NAME,
        camera: bool = False,
        connect_timeout: float = 25.0,
        step_timeout: float = 10.0,
    ) -> None:
        self.map_name = map_name
        self.connect_timeout = connect_timeout
        self.step_timeout = step_timeout
        self.use_camera = camera

        self._shm: Optional[mmap.mmap] = None
        self._backing_file: Optional[Any] = None
        self._camera_reader: Optional[CameraFrameReader] = CameraFrameReader(map_name) if camera else None
        self._first_transact = True
        self._closed = False

        self.num_agents: int = 0
        self.obs_dim: int = 0
        self.action_dim: int = 0
        self.agent_ids: List[str] = []
        self.protocol_version: int = 0
        self.total_size: int = 0
        self._act_off: int = 0
        self._obs_off: int = 0
        self._rew_off: int = 0
        self._done_off: int = 0

        self._connect()
        atexit.register(self.close)

    def _connect(self) -> None:
        deadline = time.perf_counter() + self.connect_timeout

        if os.name == "nt":
            while True:
                try:
                    hdr_shm = mmap.mmap(-1, HEADER_SIZE, tagname=self.map_name, access=mmap.ACCESS_READ)
                    break
                except OSError:
                    if time.perf_counter() > deadline:
                        raise TimeoutError(
                            f"Timed out waiting for shared memory '{self.map_name}'. Is SimEngine.Core running?"
                        )
                    time.sleep(0.05)

            try:
                hdr = self._wait_for_valid_header(hdr_shm, deadline)
            finally:
                hdr_shm.close()

            self._set_geometry(hdr.version, hdr.agent_count, hdr.action_dim, hdr.obs_dim)
            self._shm = mmap.mmap(-1, self.total_size, tagname=self.map_name, access=mmap.ACCESS_WRITE)
        else:
            shm_path = os.path.join(tempfile.gettempdir(), f"{self.map_name}.shm")
            while not os.path.exists(shm_path):
                if time.perf_counter() > deadline:
                    raise TimeoutError(
                        f"Timed out waiting for shared memory file '{shm_path}'. Is SimEngine.Core running?"
                    )
                time.sleep(0.05)

            self._backing_file = open(shm_path, "r+b", buffering=0)
            hdr_shm = mmap.mmap(self._backing_file.fileno(), HEADER_SIZE, access=mmap.ACCESS_READ)
            try:
                hdr = self._wait_for_valid_header(hdr_shm, deadline)
            finally:
                hdr_shm.close()

            self._set_geometry(hdr.version, hdr.agent_count, hdr.action_dim, hdr.obs_dim)
            self._shm = mmap.mmap(self._backing_file.fileno(), self.total_size, access=mmap.ACCESS_WRITE)

    def _wait_for_valid_header(self, shm: mmap.mmap, deadline: float):
        while True:
            # Wait for non-zero magic before strictly validating version/geometry
            raw_magic = int.from_bytes(shm[0:4], "little")
            if raw_magic != 0:
                return parse_and_validate_header(shm, 0)
            if time.perf_counter() > deadline:
                raise TimeoutError(f"Timed out waiting for SimEngine header on '{self.map_name}'.")
            time.sleep(0.02)

    def _set_geometry(self, version: int, agent_count: int, action_dim: int, obs_dim: int) -> None:
        self.protocol_version = version
        self.num_agents = agent_count
        self.action_dim = action_dim
        self.obs_dim = obs_dim
        self.agent_ids = [f"agent_{i}" for i in range(agent_count)]
        self._act_off, self._obs_off, self._rew_off, self._done_off, self.total_size = compute_offsets(
            agent_count, action_dim, obs_dim
        )

    def _read_i32(self, offset: int) -> int:
        assert self._shm is not None
        return I32.unpack_from(self._shm, offset)[0]

    def _write_i32(self, offset: int, value: int) -> None:
        assert self._shm is not None
        I32.pack_into(self._shm, offset, value)

    def _read_u8(self, offset: int) -> int:
        assert self._shm is not None
        return U8.unpack_from(self._shm, offset)[0]

    def _pack_actions(self, actions: Optional[ActionInput]) -> np.ndarray:
        total_act = self.num_agents * self.action_dim
        if actions is None:
            return np.zeros(total_act, dtype=np.float32)

        if isinstance(actions, Mapping):
            buf = np.zeros((self.num_agents, self.action_dim), dtype=np.float32)
            for idx, aid in enumerate(self.agent_ids):
                if aid in actions:
                    vec = np.asarray(actions[aid], dtype=np.float32).reshape(-1)
                    if vec.shape[0] != self.action_dim:
                        raise ValueError(
                            f"Action for '{aid}' must have length {self.action_dim}, got {vec.shape[0]}."
                        )
                    buf[idx] = vec
            return buf.reshape(-1)

        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim == 1 and self.num_agents == 1 and arr.shape[0] == self.action_dim:
            return arr
        if arr.shape == (self.num_agents, self.action_dim):
            return arr.reshape(-1)
        if arr.size == total_act:
            return arr.reshape(-1)
        raise ValueError(
            f"Expected actions as dict, shape ({self.num_agents}, {self.action_dim}), "
            f"or flat length {total_act}; got shape {arr.shape}."
        )

    def _transact(
        self, command: int, actions_flat: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        if self._closed or self._shm is None:
            raise RuntimeError("SimEngineClient is closed.")

        self._write_i32(OFF_STATE_READY, 0)

        total_act = self.num_agents * self.action_dim
        act_view = np.frombuffer(self._shm, dtype=np.float32, count=total_act, offset=self._act_off)
        try:
            if actions_flat is not None:
                np.copyto(act_view, actions_flat)
            else:
                act_view.fill(0.0)
        finally:
            del act_view

        self._write_i32(OFF_COMMAND_TYPE, command)
        self._write_i32(OFF_ACTION_READY, 1)

        timeout = self.connect_timeout if self._first_transact else self.step_timeout
        deadline = time.perf_counter() + timeout
        while True:
            if self._read_i32(OFF_STATE_READY) != 0:
                self._first_transact = False
                step_count = self._read_i32(OFF_STEP_COUNT)
                episode_count = self._read_i32(OFF_EPISODE_COUNT)
                total_cols = self._read_i32(OFF_TOTAL_COLLISIONS)
                global_done = bool(self._read_u8(OFF_GLOBAL_DONE))
                global_trunc = bool(self._read_u8(OFF_GLOBAL_TRUNCATED))

                obs_view = np.frombuffer(
                    self._shm, dtype=np.float32, count=self.num_agents * self.obs_dim, offset=self._obs_off
                )
                rew_view = np.frombuffer(
                    self._shm, dtype=np.float32, count=self.num_agents, offset=self._rew_off
                )
                done_view = np.frombuffer(
                    self._shm, dtype=np.uint8, count=self.num_agents, offset=self._done_off
                )
                try:
                    obs_copy = obs_view.reshape(self.num_agents, self.obs_dim).copy()
                    rew_copy = rew_view.copy()
                    done_copy = done_view.copy()
                finally:
                    del obs_view, rew_view, done_view

                self._write_i32(OFF_STATE_READY, 0)

                info: Dict[str, Any] = {
                    "episode_step": int(step_count),
                    "episode_count": int(episode_count),
                    "total_collisions": int(total_cols),
                    "global_done": global_done,
                    "global_truncated": global_trunc,
                    "goal_reached": bool(global_done and not global_trunc),
                }
                return obs_copy, rew_copy, done_copy, info

            if self._read_i32(OFF_COMMAND_TYPE) == CMD_SHUTDOWN and command != CMD_SHUTDOWN:
                raise ConnectionError("SimEngine.Core signaled shutdown.")

            if time.perf_counter() > deadline:
                raise TimeoutError(f"Timed out waiting for SimEngineRL_v4 response (cmd={command}).")

            time.sleep(0.0005)

    def reset(self) -> Dict[str, np.ndarray]:
        """Reset the simulation and return `{agent_id: obs_copy}`."""
        obs_arr, _, _, _ = self._transact(CMD_RESET, None)
        return {aid: obs_arr[i].copy() for i, aid in enumerate(self.agent_ids)}

    def step(self, actions: ActionInput) -> StepResult:
        """Advance one simulation step and return a structured `StepResult`."""
        flat = self._pack_actions(actions)
        obs_arr, rew_arr, done_arr, info = self._transact(CMD_STEP, flat)

        global_trunc = bool(info["global_truncated"])
        obs = {aid: obs_arr[i].copy() for i, aid in enumerate(self.agent_ids)}
        rewards = {aid: float(rew_arr[i]) for i, aid in enumerate(self.agent_ids)}
        terminated = {aid: bool(done_arr[i]) and not global_trunc for i, aid in enumerate(self.agent_ids)}
        truncated = {aid: global_trunc for aid in self.agent_ids}
        image = self._camera_reader.read() if self._camera_reader is not None else None

        return StepResult(
            obs=obs,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            infos=info,
            image=image,
        )

    def read_camera(self) -> Optional[np.ndarray]:
        """Read the latest `(H, W, 3)` RGB uint8 frame from `<map_name>_img` (if available)."""
        if self._camera_reader is None:
            self._camera_reader = CameraFrameReader(self.map_name)
        return self._camera_reader.read()

    def close(self, send_shutdown: bool = True) -> None:
        if self._closed:
            return
        self._closed = True

        if send_shutdown and self._shm is not None:
            try:
                self._write_i32(OFF_COMMAND_TYPE, CMD_SHUTDOWN)
                self._write_i32(OFF_ACTION_READY, 1)
            except Exception:
                pass

        if self._camera_reader is not None:
            self._camera_reader.close()
            self._camera_reader = None

        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None

        if self._backing_file is not None:
            try:
                self._backing_file.close()
            except Exception:
                pass
            self._backing_file = None

    def __enter__(self) -> "SimEngineClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close(send_shutdown=False)
