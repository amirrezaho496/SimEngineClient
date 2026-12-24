"""
Version-tolerant binary protocol contract for:
  - SimEngineRL_v4 (64B numeric header)
  - IMG1 (24B single-agent vision header)
  - IMG2 (32B multi-agent vision header)

Every byte offset matches SimEngine.Core/SharedMemoryStructs.cs,
ImageSharedMemoryBridge.cs, and MultiAgentImageBridge.cs 100% verbatim.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Tuple

# --- Numeric IPC Protocol (SimEngineRL_v4) ---
DEFAULT_MAP_NAME = "SimEngineRL_v4"
NUMERIC_MAGIC = 0x53494D34  # ASCII "SIM4" (little-endian uint32)
NUMERIC_SUPPORTED_VERSIONS = frozenset({4})
SUPPORTED_PROTOCOL_VERSIONS = NUMERIC_SUPPORTED_VERSIONS

CMD_NONE = 0
CMD_STEP = 1
CMD_RESET = 2
CMD_SHUTDOWN = 3

HEADER_STRUCT = struct.Struct("<IIiiiiiiiiiBBBBiiii")
HEADER_SIZE = HEADER_STRUCT.size  # 64 bytes
ACTION_OFFSET = HEADER_SIZE

assert HEADER_SIZE == 64, f"Expected HEADER_SIZE=64, got {HEADER_SIZE}"

OFF_MAGIC = 0
OFF_VERSION = 4
OFF_ACTION_READY = 8
OFF_STATE_READY = 12
OFF_COMMAND_TYPE = 16
OFF_STEP_COUNT = 20
OFF_EPISODE_COUNT = 24
OFF_AGENT_COUNT = 28
OFF_OBS_DIM = 32
OFF_ACTION_DIM = 36
OFF_TOTAL_COLLISIONS = 40
OFF_GLOBAL_DONE = 44
OFF_GLOBAL_TRUNCATED = 45

I32 = struct.Struct("<i")
U8 = struct.Struct("<B")

# --- Single-Agent Vision IPC Protocol (IMG1, unchanged) ---
IMG_MAGIC = 0x494D4731  # ASCII "IMG1" (little-endian uint32)
IMG_SUPPORTED_VERSIONS = frozenset({1})
IMG_HEADER_STRUCT = struct.Struct("<Iiiiii")
IMG_HEADER_SIZE = IMG_HEADER_STRUCT.size  # 24 bytes

assert IMG_HEADER_SIZE == 24, f"Expected IMG_HEADER_SIZE=24, got {IMG_HEADER_SIZE}"

# --- Multi-Agent Vision IPC Protocol (IMG2) ---
IMG2_MAGIC = 0x494D4732  # ASCII "IMG2" (little-endian uint32)
IMG2_SUPPORTED_VERSIONS = frozenset({2})
IMG2_HEADER_STRUCT = struct.Struct("<IiiiiiQ")
IMG2_HEADER_SIZE = IMG2_HEADER_STRUCT.size  # 32 bytes

assert IMG2_HEADER_SIZE == 32, f"Expected IMG2_HEADER_SIZE=32, got {IMG2_HEADER_SIZE}"


class ProtocolError(RuntimeError):
    """Raised when the SimEngine server speaks an incompatible major magic or protocol version."""


@dataclass(frozen=True)
class ServerHeader:
    magic: int
    version: int
    agent_count: int
    obs_dim: int
    action_dim: int


def align4(n: int) -> int:
    return (n + 3) & ~3


def compute_offsets(agent_count: int, action_dim: int, obs_dim: int) -> Tuple[int, int, int, int, int]:
    """Return (act_off, obs_off, rew_off, done_off, total_size) in bytes."""
    act_off = ACTION_OFFSET
    obs_off = act_off + agent_count * action_dim * 4
    rew_off = obs_off + agent_count * obs_dim * 4
    done_off = rew_off + agent_count * 4
    total = done_off + align4(agent_count)
    return act_off, obs_off, rew_off, done_off, total


def compute_img2_payload_size(camera_count: int, width: int, height: int, channels: int = 3) -> int:
    return camera_count * width * height * channels


def compute_img2_total_size(camera_count: int, width: int, height: int, channels: int = 3) -> int:
    return IMG2_HEADER_SIZE + compute_img2_payload_size(camera_count, width, height, channels)


def parse_and_validate_header(buf: bytes | bytearray | memoryview, offset: int = 0) -> ServerHeader:
    """Unpack and validate the 64-byte SimEngineRL_v4 header."""
    hdr = HEADER_STRUCT.unpack_from(buf, offset)
    magic, version = int(hdr[0]), int(hdr[1])
    agent_count, obs_dim, action_dim = int(hdr[7]), int(hdr[8]), int(hdr[9])

    if magic != NUMERIC_MAGIC:
        raise ProtocolError(
            f"Incompatible SimEngine magic: got 0x{magic:08X}, expected 0x{NUMERIC_MAGIC:08X} ('SIM4')."
        )
    if version not in NUMERIC_SUPPORTED_VERSIONS:
        raise ProtocolError(
            f"Unsupported SimEngine protocol version: {version}. Supported: {sorted(NUMERIC_SUPPORTED_VERSIONS)}."
        )
    if agent_count <= 0 or obs_dim <= 0 or action_dim <= 0:
        raise ProtocolError(
            f"Invalid SimEngine header geometry: agents={agent_count}, obs_dim={obs_dim}, action_dim={action_dim}."
        )
    return ServerHeader(magic=magic, version=version, agent_count=agent_count, obs_dim=obs_dim, action_dim=action_dim)


def parse_and_validate_image_header(buf: bytes | bytearray | memoryview, offset: int = 0) -> Tuple[int, int, int, int]:
    """Unpack and validate the 24-byte IMG1 header -> (width, height, channels, frame_seq)."""
    magic, version, width, height, channels, frame_seq = IMG_HEADER_STRUCT.unpack_from(buf, offset)
    if magic != IMG_MAGIC:
        raise ProtocolError(
            f"Incompatible SimEngine image magic: got 0x{magic:08X}, expected 0x{IMG_MAGIC:08X} ('IMG1')."
        )
    if version not in IMG_SUPPORTED_VERSIONS:
        raise ProtocolError(
            f"Unsupported SimEngine image protocol version: {version}. Supported: {sorted(IMG_SUPPORTED_VERSIONS)}."
        )
    if width <= 0 or height <= 0 or channels != 3:
        raise ProtocolError(f"Invalid IMG1 dimensions: width={width}, height={height}, channels={channels}.")
    return int(width), int(height), int(channels), int(frame_seq)


def parse_and_validate_img2_header(buf: bytes | bytearray | memoryview, offset: int = 0) -> Tuple[int, int, int, int, int]:
    """Unpack and validate the 32-byte IMG2 header -> (camera_count, width, height, channels, frame_id)."""
    magic, version, camera_count, width, height, channels, frame_id = IMG2_HEADER_STRUCT.unpack_from(buf, offset)
    if magic != IMG2_MAGIC:
        raise ProtocolError(
            f"Incompatible SimEngine IMG2 magic: got 0x{magic:08X}, expected 0x{IMG2_MAGIC:08X} ('IMG2')."
        )
    if version not in IMG2_SUPPORTED_VERSIONS:
        raise ProtocolError(
            f"Unsupported SimEngine IMG2 protocol version: {version}. Supported: {sorted(IMG2_SUPPORTED_VERSIONS)}."
        )
    if camera_count <= 0 or width <= 0 or height <= 0 or channels != 3:
        raise ProtocolError(
            f"Invalid IMG2 geometry: cameras={camera_count}, width={width}, height={height}, channels={channels}."
        )
    return int(camera_count), int(width), int(height), int(channels), int(frame_id)
