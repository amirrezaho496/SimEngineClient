"""Unit tests for SimEngineRL_v4 (64B) and IMG1 (24B) binary protocol contracts."""

from __future__ import annotations

import pytest

from simengine.protocol import (
    HEADER_SIZE,
    HEADER_STRUCT,
    IMG_HEADER_SIZE,
    IMG_HEADER_STRUCT,
    IMG_MAGIC,
    NUMERIC_MAGIC,
    OFF_ACTION_DIM,
    OFF_ACTION_READY,
    OFF_AGENT_COUNT,
    OFF_COMMAND_TYPE,
    OFF_EPISODE_COUNT,
    OFF_GLOBAL_DONE,
    OFF_GLOBAL_TRUNCATED,
    OFF_OBS_DIM,
    OFF_STATE_READY,
    OFF_STEP_COUNT,
    OFF_TOTAL_COLLISIONS,
    ProtocolError,
    compute_offsets,
    parse_and_validate_header,
    parse_and_validate_image_header,
)


def test_numeric_header_size_and_offsets() -> None:
    assert HEADER_SIZE == 64
    assert (OFF_ACTION_READY, OFF_STATE_READY, OFF_COMMAND_TYPE) == (8, 12, 16)
    assert (OFF_STEP_COUNT, OFF_EPISODE_COUNT, OFF_AGENT_COUNT) == (20, 24, 28)
    assert (OFF_OBS_DIM, OFF_ACTION_DIM, OFF_TOTAL_COLLISIONS) == (32, 36, 40)
    assert (OFF_GLOBAL_DONE, OFF_GLOBAL_TRUNCATED) == (44, 45)
    assert compute_offsets(2, 3, 29) == (64, 88, 320, 328, 332)


def test_numeric_header_roundtrip_and_errors() -> None:
    raw = HEADER_STRUCT.pack(NUMERIC_MAGIC, 4, 0, 0, 0, 0, 1, 2, 29, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    hdr = parse_and_validate_header(raw)
    assert (hdr.magic, hdr.version, hdr.agent_count, hdr.obs_dim, hdr.action_dim) == (NUMERIC_MAGIC, 4, 2, 29, 3)

    with pytest.raises(ProtocolError):
        parse_and_validate_header(HEADER_STRUCT.pack(0xDEADBEEF, 4, 0, 0, 0, 0, 1, 1, 29, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    with pytest.raises(ProtocolError):
        parse_and_validate_header(HEADER_STRUCT.pack(NUMERIC_MAGIC, 99, 0, 0, 0, 0, 1, 1, 29, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0))


def test_image_header_roundtrip_and_errors() -> None:
    assert IMG_HEADER_SIZE == 24
    raw = IMG_HEADER_STRUCT.pack(IMG_MAGIC, 1, 84, 84, 3, 12)
    assert parse_and_validate_image_header(raw) == (84, 84, 3, 12)

    with pytest.raises(ProtocolError):
        parse_and_validate_image_header(IMG_HEADER_STRUCT.pack(0x00000000, 0, 0, 0, 0, 0))

    with pytest.raises(ProtocolError):
        parse_and_validate_image_header(IMG_HEADER_STRUCT.pack(0xCAFEBABE, 1, 84, 84, 3, 0))

    with pytest.raises(ProtocolError):
        parse_and_validate_image_header(IMG_HEADER_STRUCT.pack(IMG_MAGIC, 2, 84, 84, 3, 0))
