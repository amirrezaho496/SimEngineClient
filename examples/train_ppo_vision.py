"""
Phase 14: Vision PPO training against a live Editor / Visual IPC window
with an active CameraComponent (recommended: 84x84 scenes/vision_target.json).

Supports both:
  - MultiInputPolicy (combines vector obs + live RGB image)
  - CnnPolicy        (image-only observation wrapper)

Usage:
    python examples/train_ppo_vision.py --map SimEngineRL_v4 --policy MultiInputPolicy --timesteps 40000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from simengine import SimEngineGymEnv


class ImageOnlyWrapper(gym.ObservationWrapper):
    """Extracts only the RGB `image` key so SB3 `CnnPolicy` works directly."""

    def __init__(self, env: SimEngineGymEnv) -> None:
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Dict)
        self.observation_space = env.observation_space["image"]

    def observation(self, observation):
        return observation["image"]


class VisionProgressCallback(BaseCallback):
    def __init__(self, out_dir: Path, report_every: int = 2000) -> None:
        super().__init__()
        self.out_dir = out_dir
        self.report_every = max(256, report_every)
        self.ep_returns: List[float] = []
        self.ep_goals: List[float] = []
        self.running_ret = 0.0
        self.best_ret = -1e18
        self.last_step = 0
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        rew = float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])
        info = self.locals["infos"][0]
        self.running_ret += rew

        if done:
            self.ep_returns.append(self.running_ret)
            self.ep_goals.append(1.0 if bool(info.get("goal_reached", False)) else 0.0)
            self.running_ret = 0.0

        if (self.num_timesteps - self.last_step) >= self.report_every:
            self.last_step = self.num_timesteps
            fps = self.num_timesteps / max(1e-6, time.perf_counter() - self.t0)
            w = min(20, len(self.ep_returns))
            mean_ret = float(np.mean(self.ep_returns[-w:])) if w else self.running_ret
            goal_pct = float(np.mean(self.ep_goals[-w:])) * 100.0 if w else 0.0
            print(f"[step {self.num_timesteps:6d}] eps={len(self.ep_returns):3d} | goal={goal_pct:5.1f}% | mean_ret={mean_ret:+7.2f} | FPS={fps:5.1f}")
            if w and mean_ret >= self.best_ret:
                self.best_ret = mean_ret
                self.model.save(str(self.out_dir / "best_vision_model"))
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 14 vision PPO trainer for SimEngine")
    parser.add_argument("--map", default="SimEngineRL_v4", help="Base MMF map name")
    parser.add_argument("--policy", choices=["MultiInputPolicy", "CnnPolicy"], default="MultiInputPolicy")
    parser.add_argument("--timesteps", type=int, default=40000)
    parser.add_argument("--out", default="runs/p14_vision")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _make():
        env = SimEngineGymEnv(map_name=args.map, include_image=True, connect_timeout=25.0)
        return ImageOnlyWrapper(env) if args.policy == "CnnPolicy" else env

    vec_env = VecTransposeImage(DummyVecEnv([_make]))
    cb = VisionProgressCallback(out_dir=out_dir, report_every=max(512, args.timesteps // 10))

    try:
        obs = vec_env.reset()
        img_obs = obs["image"] if isinstance(obs, dict) else obs
        print(f"Vision env ready | policy={args.policy} | CHW shape={img_obs.shape} | dtype={img_obs.dtype}")

        model = PPO(
            args.policy,
            vec_env,
            verbose=0,
            seed=args.seed,
            n_steps=256,
            batch_size=64,
            learning_rate=3e-4,
            gamma=0.99,
        )
        model.learn(total_timesteps=args.timesteps, callback=cb)
        model.save(str(out_dir / "final_vision_model"))
        print(f"Saved vision models to {out_dir}")
    finally:
        vec_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
