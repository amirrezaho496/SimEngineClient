"""Example 03: Read live RGB (H, W, 3) camera frames alongside numeric observations."""

from __future__ import annotations

import time
import numpy as np
from simengine import CameraFrameReader, SimEngineClient


def main() -> None:
    # Option A: Standalone CameraFrameReader alongside SimEngineClient
    with SimEngineClient(map_name="SimEngineRL_v4", camera=True) as sim:
        obs = sim.reset()
        frames_seen = 0
        t0 = time.perf_counter()

        for step in range(120):
            actions = {aid: np.zeros(sim.action_dim, dtype=np.float32) for aid in sim.agent_ids}
            res = sim.step(actions)
            obs = res.obs

            if res.image is not None:
                frames_seen += 1
                if frames_seen == 1:
                    print(
                        f"First frame received: shape={res.image.shape}, dtype={res.image.dtype}, "
                        f"min={int(res.image.min())}, max={int(res.image.max())}"
                    )

        dt = max(1e-6, time.perf_counter() - t0)
        print(f"Completed 120 steps | camera frames={frames_seen} | fps={frames_seen / dt:.1f}")

    # Option B: Direct standalone frame polling without stepping numeric IPC
    with CameraFrameReader("SimEngineRL_v4") as reader:
        frame = reader.read()
        if frame is not None:
            print(f"Direct CameraFrameReader read OK: {frame.shape}")
        else:
            print("No active IMG1 camera feed detected (run Visual IPC with an active CameraComponent).")


if __name__ == "__main__":
    main()
