"""Leak-proof reader for SimEngine's optional IMG1 vision channel (<map_name>_img)."""

from __future__ import annotations

import mmap
import os
import tempfile
import time
from typing import Optional

import numpy as np

from .protocol import (
    DEFAULT_MAP_NAME,
    IMG_HEADER_SIZE,
    ProtocolError,
    parse_and_validate_image_header,
)


class CameraFrameReader:
    """
    Reads packed RGB uint8 frames from `<map_name>_img`.
    Header (24 bytes): uint Magic ('IMG1'), int Version (1), int Width, int Height, int Channels (3), int FrameSeq.
    Each `read()` returns an owned `(H, W, 3)` `np.uint8` copy with zero persistent `np.frombuffer` views.
    Handles the startup race where the MMF exists briefly with zeroed magic `0x00000000` by retrying
    until `connect_timeout` expires; non-zero incompatible magic fails fast with `ProtocolError`.
    """

    def __init__(self, map_name: str = DEFAULT_MAP_NAME, connect_timeout: float = 5.0) -> None:
        self.base_map_name = map_name
        self.map_name = map_name if map_name.endswith("_img") else f"{map_name}_img"
        self.connect_timeout = max(0.0, connect_timeout)
        self._shm: Optional[mmap.mmap] = None
        self._file = None
        self.width: int = 0
        self.height: int = 0
        self.channels: int = 3
        self.last_frame_seq: int = -1
        self._is_windows = os.name == "nt"
        self._posix_path = os.path.join(tempfile.gettempdir(), f"{self.map_name}.shm")

    def _try_open(self) -> bool:
        if self._shm is not None:
            return True

        deadline = time.perf_counter() + self.connect_timeout
        while True:
            try:
                if self._is_windows:
                    hdr_mm = mmap.mmap(-1, IMG_HEADER_SIZE, tagname=self.map_name, access=mmap.ACCESS_READ)
                    try:
                        raw_magic = int.from_bytes(hdr_mm[0:4], "little")
                        if raw_magic == 0:
                            if time.perf_counter() >= deadline:
                                return False
                            time.sleep(0.02)
                            continue
                        w, h, ch, _ = parse_and_validate_image_header(hdr_mm, 0)
                    finally:
                        hdr_mm.close()
                    total = IMG_HEADER_SIZE + w * h * ch
                    self._shm = mmap.mmap(-1, total, tagname=self.map_name, access=mmap.ACCESS_READ)
                else:
                    if not os.path.exists(self._posix_path):
                        return False
                    self._file = open(self._posix_path, "rb")
                    hdr_bytes = self._file.read(IMG_HEADER_SIZE)
                    if len(hdr_bytes) < IMG_HEADER_SIZE:
                        self.close()
                        return False
                    raw_magic = int.from_bytes(hdr_bytes[0:4], "little")
                    if raw_magic == 0:
                        self.close()
                        if time.perf_counter() >= deadline:
                            return False
                        time.sleep(0.02)
                        continue
                    w, h, ch, _ = parse_and_validate_image_header(hdr_bytes, 0)
                    total = IMG_HEADER_SIZE + w * h * ch
                    self._shm = mmap.mmap(self._file.fileno(), total, access=mmap.ACCESS_READ)

                self.width = w
                self.height = h
                self.channels = ch
                return True
            except ProtocolError:
                self.close()
                raise
            except Exception:
                self.close()
                return False

    def read(self) -> Optional[np.ndarray]:
        """Return the latest `(H, W, 3)` `np.uint8` RGB copy, or `None` if no camera feed is active yet."""
        if not self._try_open():
            return None
        assert self._shm is not None
        self._shm.seek(0)
        hdr = self._shm.read(IMG_HEADER_SIZE)
        if len(hdr) < IMG_HEADER_SIZE:
            return None
        raw_magic = int.from_bytes(hdr[0:4], "little")
        if raw_magic == 0:
            # Header temporarily zeroed during resize/restart; retry next read
            return None
        w, h, ch, seq = parse_and_validate_image_header(hdr, 0)
        if w != self.width or h != self.height or ch != self.channels:
            self.close()
            return None
        payload_size = w * h * ch
        raw = self._shm.read(payload_size)
        if len(raw) < payload_size:
            return None
        self.last_frame_seq = seq
        # Copy immediately so zero persistent buffer views stay tied to the mmap.
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, ch)).copy()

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
