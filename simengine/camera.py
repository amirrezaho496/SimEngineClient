"""Leak-proof reader for SimEngine vision channels: IMG1 (single-agent) and IMG2 (multi-agent)."""

from __future__ import annotations

import mmap
import os
import tempfile
import time
from typing import Callable, Optional

import numpy as np

from .protocol import (
    DEFAULT_MAP_NAME,
    IMG2_HEADER_SIZE,
    IMG2_MAGIC,
    IMG_HEADER_SIZE,
    IMG_MAGIC,
    ProtocolError,
    parse_and_validate_image_header,
    parse_and_validate_img2_header,
)


class CameraFrameReader:
    """
    Auto-detects and reads RGB uint8 frames from `<map_name>_img`:
      - IMG1 (24B header, 0x494D4731): returns `(H, W, 3)` `np.uint8` copy.
      - IMG2 (32B header, 0x494D4732): returns `(camera_count, H, W, 3)` `np.uint8` copy.

    Retries cleanly on zero-initialized startup magic `0x00000000` until `connect_timeout`
    expires; fails fast with `ProtocolError` on non-zero incompatible magic.
    """

    def __init__(
        self,
        map_name: str = DEFAULT_MAP_NAME,
        connect_timeout: float = 5.0,
        _buffer_provider: Optional[Callable[[], Optional[bytes]]] = None,
    ) -> None:
        self.base_map_name = map_name
        self.map_name = map_name if map_name.endswith("_img") else f"{map_name}_img"
        self.connect_timeout = max(0.0, connect_timeout)
        self._buffer_provider = _buffer_provider
        self._shm: Optional[mmap.mmap] = None
        self._file = None

        self.protocol_tag: str = ""
        self.camera_count: int = 0
        self.width: int = 0
        self.height: int = 0
        self.channels: int = 3
        self.last_frame_seq: int = -1
        self._is_windows = os.name == "nt"
        self._posix_path = os.path.join(tempfile.gettempdir(), f"{self.map_name}.shm")

    def _decode_bytes(self, data: bytes) -> Optional[np.ndarray]:
        if len(data) < IMG_HEADER_SIZE:
            return None
        raw_magic = int.from_bytes(data[0:4], "little")
        if raw_magic == 0:
            return None

        if raw_magic == IMG_MAGIC:
            w, h, ch, seq = parse_and_validate_image_header(data, 0)
            payload = w * h * ch
            if len(data) < IMG_HEADER_SIZE + payload:
                return None
            self.protocol_tag = "IMG1"
            self.camera_count = 1
            self.width, self.height, self.channels = w, h, ch
            self.last_frame_seq = seq
            return np.frombuffer(data, dtype=np.uint8, count=payload, offset=IMG_HEADER_SIZE).reshape((h, w, ch)).copy()

        if raw_magic == IMG2_MAGIC:
            if len(data) < IMG2_HEADER_SIZE:
                return None
            cam_count, w, h, ch, frame_id = parse_and_validate_img2_header(data, 0)
            payload = cam_count * w * h * ch
            if len(data) < IMG2_HEADER_SIZE + payload:
                return None
            self.protocol_tag = "IMG2"
            self.camera_count = cam_count
            self.width, self.height, self.channels = w, h, ch
            self.last_frame_seq = frame_id
            return (
                np.frombuffer(data, dtype=np.uint8, count=payload, offset=IMG2_HEADER_SIZE)
                .reshape((cam_count, h, w, ch))
                .copy()
            )

        raise ProtocolError(
            f"Incompatible SimEngine image magic: got 0x{raw_magic:08X}, "
            f"expected 0x{IMG_MAGIC:08X} ('IMG1') or 0x{IMG2_MAGIC:08X} ('IMG2')."
        )

    def _read_from_provider(self) -> Optional[np.ndarray]:
        assert self._buffer_provider is not None
        deadline = time.perf_counter() + self.connect_timeout
        while True:
            data = self._buffer_provider()
            if data is not None and len(data) >= 4:
                raw_magic = int.from_bytes(data[0:4], "little")
                if raw_magic != 0:
                    return self._decode_bytes(data)
            if time.perf_counter() >= deadline:
                return None
            time.sleep(0.02)

    def _try_open(self) -> bool:
        if self._shm is not None:
            return True

        deadline = time.perf_counter() + self.connect_timeout
        while True:
            try:
                if self._is_windows:
                    hdr_mm = mmap.mmap(-1, IMG2_HEADER_SIZE, tagname=self.map_name, access=mmap.ACCESS_READ)
                    try:
                        hdr = hdr_mm.read(IMG2_HEADER_SIZE)
                    finally:
                        hdr_mm.close()
                else:
                    if not os.path.exists(self._posix_path):
                        return False
                    self._file = open(self._posix_path, "rb")
                    hdr = self._file.read(IMG2_HEADER_SIZE)

                if len(hdr) < 4:
                    self.close()
                    return False

                raw_magic = int.from_bytes(hdr[0:4], "little")
                if raw_magic == 0:
                    self.close()
                    if time.perf_counter() >= deadline:
                        return False
                    time.sleep(0.02)
                    continue

                if raw_magic == IMG_MAGIC:
                    w, h, ch, _ = parse_and_validate_image_header(hdr, 0)
                    cam_count = 1
                    total = IMG_HEADER_SIZE + w * h * ch
                    tag = "IMG1"
                elif raw_magic == IMG2_MAGIC:
                    cam_count, w, h, ch, _ = parse_and_validate_img2_header(hdr, 0)
                    total = IMG2_HEADER_SIZE + cam_count * w * h * ch
                    tag = "IMG2"
                else:
                    raise ProtocolError(
                        f"Incompatible SimEngine image magic: got 0x{raw_magic:08X}, "
                        f"expected 0x{IMG_MAGIC:08X} ('IMG1') or 0x{IMG2_MAGIC:08X} ('IMG2')."
                    )

                if self._is_windows:
                    self._shm = mmap.mmap(-1, total, tagname=self.map_name, access=mmap.ACCESS_READ)
                else:
                    assert self._file is not None
                    self._shm = mmap.mmap(self._file.fileno(), total, access=mmap.ACCESS_READ)

                self.protocol_tag = tag
                self.camera_count = cam_count
                self.width, self.height, self.channels = w, h, ch
                return True
            except ProtocolError:
                self.close()
                raise
            except Exception:
                self.close()
                return False

    def read(self) -> Optional[np.ndarray]:
        """Return `(H, W, 3)` for IMG1, `(N, H, W, 3)` for IMG2, or `None` if unavailable."""
        if self._buffer_provider is not None:
            return self._read_from_provider()

        if not self._try_open():
            return None
        assert self._shm is not None
        self._shm.seek(0)
        data = self._shm.read()
        return self._decode_bytes(data)

    def close(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None

    def __enter__(self) -> "CameraFrameReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
