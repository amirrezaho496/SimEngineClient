"""
Phase 14: Parallel numeric PPO training using SubprocVecEnv + Stable-Baselines3.

Spawns isolated headless SimEngine.Core.exe workers with stdout readiness wait
("Waiting for Python client") to eliminate Windows mmap race conditions, and
tracks honest `info["goal_reached"]` rate, return +/- std, collisions, and SPS.

Usage:
    python examples/train_ppo_numeric.py --exe path/to/SimEngine.Core.exe --scene scenes/simple_target.json --num-envs 4 --timesteps 150000
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path
from typing import Callable, List

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from simengine import SimEngineGymEnv


def wait_for_worker_ready(proc: subprocess.Popen, marker: str = "Waiting for Python client", timeout: float = 20.0) -> None:
    deadline = time.perf_counter() + timeout
    assert proc.stdout is not None
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"SimEngine worker exited early with code {proc.returncode}.")
        line = proc.stdout.readline()
        if marker in line:
            return
    raise TimeoutError(f"Timed out waiting for SimEngine worker readiness marker: '{marker}'.")


def make_env(exe: str, scene: str, rank: int, base_seed: int, pid: int) -> Callable[[], SimEngineGymEnv]:
    map_name = f"SimEngineRL_v4_p14_{rank}_{pid}"

    def _init() -> SimEngineGymEnv:
        cmd = [
            exe,
            "--headless",
            "--scene",
            scene,
            "--map",
            map_name,
            "--seed",
            str(base_seed + rank),
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            wait_for_worker_ready(proc)
            env = SimEngineGymEnv(map_name=map_name, include_image=False, connect_timeout=25.0)
            # Attach handle so close() cleanly terminates the subprocess
            orig_close = env.close

            def _close_with_proc() -> None:
                try:
                    orig_close()
                finally:
                    if proc.poll() is None:
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()

            env.close = _close_with_proc  # type: ignore[method-assign]
            return env
        except Exception:
            if proc.poll() is None:
                proc.kill()
            raise

    return _init


class GoalStatsCallback(BaseCallback):
    """Tracks honest episode-level goal_reached rate, returns, and collisions."""

    def __init__(self, out_dir: Path, total_timesteps: int, eval_every: int = 20000) -> None:
        super().__init__()
        self.out_dir = out_dir
        self.total_timesteps = total_timesteps
        self.eval_every = max(1000, eval_every)
        self.best_goal_rate = -1.0
        self.ep_returns: List[float] = []
        self.ep_goals: List[float] = []
        self.ep_cols: List[int] = []
        self.running_returns = np.zeros(0, dtype=np.float64)
        self.last_report_step = 0
        self.t0 = time.perf_counter()

    def _on_training_start(self) -> None:
        self.running_returns = np.zeros(self.training_env.num_envs, dtype=np.float64)
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if rewards is None or dones is None or infos is None:
            return True

        self.running_returns += np.asarray(rewards, dtype=np.float64)
        for i, done in enumerate(dones):
            if done:
                info = infos[i] if i < len(infos) else {}
                self.ep_returns.append(float(self.running_returns[i]))
                self.ep_goals.append(1.0 if bool(info.get("goal_reached", False)) else 0.0)
                self.ep_cols.append(int(info.get("total_collisions", 0)))
                self.running_returns[i] = 0.0

        if (self.num_timesteps - self.last_report_step) >= self.eval_every and self.ep_goals:
            self.last_report_step = self.num_timesteps
            window = min(100, len(self.ep_goals))
            goal_rate = float(np.mean(self.ep_goals[-window:])) * 100.0
            mean_ret = float(np.mean(self.ep_returns[-window:]))
            std_ret = float(np.std(self.ep_returns[-window:]))
            mean_col = float(np.mean(self.ep_cols[-window:]))
            sps = self.num_timesteps / max(1e-6, time.perf_counter() - self.t0)
            print(
                f"[step {self.num_timesteps:7d}/{self.total_timesteps}] "
                f"goal_reached={goal_rate:5.1f}% | return={mean_ret:+7.2f} +/- {std_ret:5.2f} "
                f"| cols/ep={mean_col:4.2f} | SPS={sps:8.1f}"
            )
            if goal_rate >= self.best_goal_rate:
                self.best_goal_rate = goal_rate
                self.model.save(str(self.out_dir / "best_model"))
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 14 parallel numeric PPO trainer for SimEngine")
    parser.add_argument("--exe", required=True, help="Path to SimEngine.Core.exe")
    parser.add_argument("--scene", required=True, help="Path to scene JSON")
    parser.add_argument("--num-envs", type=int, default=4, help="Number of parallel headless workers")
    parser.add_argument("--timesteps", type=int, default=150000, help="Total training timesteps")
    parser.add_argument("--out", default="runs/p14_numeric", help="Output directory for models & CSV")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()

    print(f"Launching {args.num_envs} headless worker(s) on '{args.scene}' (seed={args.seed})...")
    env_fns = [make_env(args.exe, args.scene, rank=i, base_seed=args.seed, pid=pid) for i in range(args.num_envs)]
    vec_env = SubprocVecEnv(env_fns)

    cb = GoalStatsCallback(out_dir=out_dir, total_timesteps=args.timesteps, eval_every=max(5000, args.timesteps // 10))
    t_start = time.perf_counter()
    try:
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose=0,
            device="cpu",
            seed=args.seed,
            n_steps=max(256, 2048 // max(1, args.num_envs)),
            batch_size=256,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
        )
        model.learn(total_timesteps=args.timesteps, callback=cb)
        model.save(str(out_dir / "final_model"))
    finally:
        vec_env.close()

    elapsed = max(1e-6, time.perf_counter() - t_start)
    sps = args.timesteps / elapsed
    window = min(100, len(cb.ep_goals))
    goal_rate = float(np.mean(cb.ep_goals[-window:])) * 100.0 if window else 0.0
    mean_ret = float(np.mean(cb.ep_returns[-window:])) if window else 0.0
    std_ret = float(np.std(cb.ep_returns[-window:])) if window else 0.0
    mean_col = float(np.mean(cb.ep_cols[-window:])) if window else 0.0

    summary_path = out_dir / "training_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "num_envs", "timesteps", "elapsed_s", "aggregate_sps", "goal_reached_pct", "mean_return", "std_return", "avg_collisions"])
        w.writerow([args.scene, args.num_envs, args.timesteps, f"{elapsed:.2f}", f"{sps:.1f}", f"{goal_rate:.2f}", f"{mean_ret:.3f}", f"{std_ret:.3f}", f"{mean_col:.3f}"])

    print(
        f"DONE | scene={args.scene} | goal_reached={goal_rate:.1f}% | "
        f"return={mean_ret:+.2f} +/- {std_ret:.2f} | cols={mean_col:.2f} | "
        f"SPS={sps:.1f} | saved={out_dir / 'final_model.zip'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
