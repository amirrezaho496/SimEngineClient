"""Example 02: Control 2+ agents independently using SimEngineClient (or SimEngineParallelEnv)."""

from __future__ import annotations

import numpy as np
from simengine import SimEngineClient


def policy_for_agent(agent_id: str, obs: np.ndarray, action_dim: int) -> np.ndarray:
    """Replace with per-agent neural networks or scripted behaviors."""
    act = np.zeros(action_dim, dtype=np.float32)
    # Example: steer slightly toward positive X for agent_0, opposite for agent_1
    sign = 1.0 if agent_id.endswith("0") else -1.0
    act[0] = 0.6 * sign
    act[2] = float(np.clip(obs[0] * 0.1, -1.0, 1.0)) if action_dim >= 3 and obs.size > 0 else 0.0
    return act


def main() -> None:
    with SimEngineClient(map_name="SimEngineRL_v4") as sim:
        print(f"Multi-agent session: {sim.num_agents} agent(s) -> {sim.agent_ids}")
        obs = sim.reset()

        for step in range(100):
            actions = {
                aid: policy_for_agent(aid, obs[aid], sim.action_dim)
                for aid in sim.agent_ids
            }
            res = sim.step(actions)
            obs = res.obs

            if step % 25 == 0:
                print(f"step={step:03d} | rewards={res.rewards}")

            if all(res.terminated[aid] or res.truncated[aid] for aid in sim.agent_ids):
                obs = sim.reset()


if __name__ == "__main__":
    main()
