"""Example 04: Multi-agent onboard vision (IMG2) with --offscreen-vision or live Editor IPC."""

from __future__ import annotations

import argparse
import time
import numpy as np

from simengine import SimEngineParallelEnv


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-agent IMG2 vision demo")
    parser.add_argument("--map", default="SimEngineRL_v4")
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()

    env = SimEngineParallelEnv(map_name=args.map, include_image=True, connect_timeout=25.0)
    try:
        obs, _ = env.reset()
        t0 = time.perf_counter()
        for step in range(args.steps):
            actions = {aid: np.array([0.0, 0.0, 0.8], dtype=np.float32) for aid in env.possible_agents}
            obs, rewards, terms, truncs, _ = env.step(actions)
            if step == 0:
                for aid in env.possible_agents:
                    img = obs[aid]["image"]
                    print(f"Agent '{aid}': vec={obs[aid]['obs'].shape}, img={img.shape}, dtype={img.dtype}, range=[{int(img.min())}, {int(img.max())}]")
            if all(terms[a] or truncs[a] for a in env.possible_agents):
                obs, _ = env.reset()

        elapsed = max(1e-6, time.perf_counter() - t0)
        print(f"Completed {args.steps} multi-agent vision steps in {elapsed:.2f}s ({args.steps / elapsed:.1f} FPS).")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
