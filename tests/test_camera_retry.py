"""Cross-platform unit tests for CameraFrameReader (runs natively on Windows and Linux)."""

from __future__ import annotations

import time
import numpy as np
import pytest

from simengine.camera import CameraFrameReader
from simengine.protocol import (
    IMG2_HEADER_STRUCT,
    IMG2_MAGIC,
    IMG_HEADER_STRUCT,
    IMG_MAGIC,
    ProtocolError,
)


def test_camera_reader_retries_on_zero_magic_until_img1_ready() -> None:
    w, h, ch = 4, 4, 3
    payload = np.full((h, w, ch), 123, dtype=np.uint8)
    calls = {"n": 0}

    def _provider() -> bytes:
        calls["n"] += 1
        if calls["n"] < 3:
            return b"\x00" * (24 + w * h * ch)
        return IMG_HEADER_STRUCT.pack(IMG_MAGIC, 1, w, h, ch, 7) + payload.tobytes()

    with CameraFrameReader("test_img1", connect_timeout=2.0, _buffer_provider=_provider) as reader:
        frame = reader.read()
        assert frame is not None
        assert reader.protocol_tag == "IMG1"
        assert frame.shape == (h, w, ch)
        assert frame.dtype == np.uint8
        assert int(frame[0, 0, 0]) == 123
        assert reader.last_frame_seq == 7
        assert calls["n"] >= 3


def test_camera_reader_decodes_img2_multi_agent_frames() -> None:
    n_cams, w, h, ch = 2, 4, 4, 3
    cam0 = np.full((h, w, ch), 10, dtype=np.uint8)
    cam1 = np.full((h, w, ch), 200, dtype=np.uint8)
    raw = IMG2_HEADER_STRUCT.pack(IMG2_MAGIC, 2, n_cams, w, h, ch, 42) + cam0.tobytes() + cam1.tobytes()

    with CameraFrameReader("test_img2", connect_timeout=1.0, _buffer_provider=lambda: raw) as reader:
        frames = reader.read()
        assert frames is not None
        assert reader.protocol_tag == "IMG2"
        assert frames.shape == (n_cams, h, w, ch)
        assert int(frames[0, 0, 0, 0]) == 10
        assert int(frames[1, 0, 0, 0]) == 200
        assert reader.last_frame_seq == 42


def test_camera_reader_fails_fast_on_corrupt_nonzero_magic() -> None:
    bad = IMG_HEADER_STRUCT.pack(0xDEADBEEF, 1, 4, 4, 3, 1) + b"\x00" * (4 * 4 * 3)
    with CameraFrameReader("test_bad", connect_timeout=2.0, _buffer_provider=lambda: bad) as reader:
        t0 = time.perf_counter()
        with pytest.raises(ProtocolError):
            reader.read()
        assert (time.perf_counter() - t0) < 0.5
