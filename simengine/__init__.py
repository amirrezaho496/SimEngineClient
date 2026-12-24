"""Standalone, version-tolerant Python SDK for SimEngine (SimEngineRL_v4 + IMG1)."""

from .camera import CameraFrameReader
from .client import SimEngineClient, StepResult
from .envs import SimEngineGymEnv, SimEngineParallelEnv
from .protocol import (
    DEFAULT_MAP_NAME,
    IMG_SUPPORTED_VERSIONS,
    NUMERIC_SUPPORTED_VERSIONS,
    SUPPORTED_PROTOCOL_VERSIONS,
    ProtocolError,
    ServerHeader,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DEFAULT_MAP_NAME",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "NUMERIC_SUPPORTED_VERSIONS",
    "IMG_SUPPORTED_VERSIONS",
    "ProtocolError",
    "ServerHeader",
    "StepResult",
    "SimEngineClient",
    "SimEngineGymEnv",
    "SimEngineParallelEnv",
    "CameraFrameReader",
]
