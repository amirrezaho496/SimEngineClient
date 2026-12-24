"""Unit tests for CameraFrameReader zero-magic startup retry and corrupt-magic fast-fail."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import uuid

import numpy as np
import pytest

from simengine.camera import CameraFrameReader
from simengine.protocol import IMG_HEADER_STRUCT, IMG_MAGIC, ProtocolError


def test_camera_reader_retries_on_zero_magic_until_img1_ready() -> None:
    if os.name == "nt":
        pytest.skip("POSIX file-backed SHM unit test")

    map_name = f"simengine_retry_{uuid.uuid4().hex[:8]}"
    shm_path = os.path.join(tempfile.gettempdir(), f"{map_name}_img.shm")
    w, h, ch = 4, 4, 3
    payload = np.full((h, w, ch), 123, dtype=np.uint8)

    try:
        # Start with zero-initialized header (magic == 0x00000000)
        with open(shm_path, "wb") as f:
            f.write(b"\x00" * (24 + w * h * ch))

        def _write_header_later() -> None:
            time.sleep(0.08)
            with open(shm_path, "r+b") as f:
                f.write(IMG_HEADER_STRUCT.pack(IMG_MAGIC, 1, w, h, ch, 1))
                f.write(payload.tobytes())

        t = threading.Thread(target=_write_header_later, daemon=True)
        t.start()

        with CameraFrameReader(map_name=map_name, connect_timeout=2.0) as reader:
            frame = reader.read()
            assert frame is not None
            assert frame.shape == (h, w, ch)
            assert frame.dtype == np.uint8
            assert int(frame[0, 0, 0]) == 123
            assert reader.last_frame_seq == 1
        t.join(timeout=2.0)
    finally:
        if os.path.exists(shm_path):
            os.remove(shm_path)


def test_camera_reader_fails_fast_on_corrupt_nonzero_magic() -> None:
    if os.name == "nt":
        pytest.skip("POSIX file-backed SHM unit test")

    map_name = f"simengine_badmagic_{uuid.uuid4().hex[:8]}"
    shm_path = os.path.join(tempfile.gettempdir(), f"{map_name}_img.shm")

    try:
        with open(shm_path, "wb") as f:
            f.write(IMG_HEADER_STRUCT.pack(0xDEADBEEF, 1, 4, 4, 3, 1))
            f.write(b"\x00" * (4 * 4 * 3))

        with CameraFrameReader(map_name=map_name, connect_timeout=2.0) as reader:
            t0 = time.perf_counter()
            with pytest.raises(ProtocolError):
                reader.read()
            assert (time.perf_counter() - t0) < 0.5
    finally:
        if os.path.exists(shm_path):
            os.remove(shm_path)
