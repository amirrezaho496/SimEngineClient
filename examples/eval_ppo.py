"""
Phase 14: Live evaluation script for trained numeric or vision PPO models.
Connects directly to an open `run_editor.bat` window (default map: SimEngineRL_v4)
and prints honest `info["goal_reached"]`, return, episode length, and collisions.

Usage:
    python examples/eval_ppo.py --model runs/p14_numeric/best_model.zip --episodes 10
    python examples/eval_ppo.py --model runs/p14_vision/best_vision_model.zip --vision --episodes 5
"""

from __future__ import annotations

import argparse
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from simengine import SimEngineGymEnv
from train_ppo_vision import ImageOnlyWrapper


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained PPO model on live SimEngine Editor")
    parser.add_argument("--model", required=True, help="Path to saved SB3 .zip model")
    parser.add_argument("--map", default="SimEngineRL_v4", help="Shared memory map name")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--vision", action="store_true", help="Enable camera observation channel")
    parser.add_argument("--image-only", action="store_true", help="Use CnnPolicy image-only wrapper")
    args = parser.parse_args()

    def _make():
        env = SimEngineGymEnv(map_name=args.map, include_image=args.vision, connect_timeout=25.0)
        return ImageOnlyWrapper(env) if (args.vision and args.image_only) else env

    vec_env = DummyVecEnv([_make])
    if args.vision:
        vec_env = VecTransposeImage(vec_env)

    try:
        model = PPO.load(args.model, env=vec_env)
        goals, returns, lengths, cols = [], [], [], []

        for ep in range(1, args.episodes + 1):
            obs = vec_env.reset()
            ep_ret = 0.0
            ep_len = 0
            last_info = {}

            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, infos = vec_env.step(action)
                ep_ret += float(reward[0])
                ep_len += 1
                last_info = infos[0]
                if bool(done[0]):
                    break

            reached = bool(last_info.get("goal_reached", False))
            ep_cols = int(last_info.get("total_collisions", 0))
            goals.append(1.0 if reached else 0.0)
            returns.append(ep_ret)
            lengths.append(ep_len)
            cols.append(ep_cols)
            print(f"Ep {ep:02d}/{args.episodes} | goal_reached={reached} | return={ep_ret:+7.2f} | len={ep_len:3d} | cols={ep_cols}")

        print(
            f"SUMMARY | goal_reached={float(np.mean(goals)) * 100.0:.1f}% | "
            f"mean_return={float(np.mean(returns)):+.2f} +/- {float(np.std(returns)):.2f} | "
            f"mean_len={float(np.mean(lengths)):.1f} | avg_cols={float(np.mean(cols)):.2f}"
        )
    finally:
        vec_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
