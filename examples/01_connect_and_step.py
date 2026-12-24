"""Example 01: Connect to any running SimEngine server (1, 2, or N agents) and run a control loop."""

from __future__ import annotations

import numpy as np
from simengine import SimEngineClient


def main() -> None:
    rng = np.random.default_rng(42)

    with SimEngineClient(map_name="SimEngineRL_v4") as sim:
        print(
            f"Connected | proto=v{sim.protocol_version} | agents={sim.num_agents} "
            f"| obs_dim={sim.obs_dim} | action_dim={sim.action_dim} | ids={sim.agent_ids}"
        )

        obs = sim.reset()
        total_rewards = {aid: 0.0 for aid in sim.agent_ids}

        for step in range(200):
            actions = {aid: rng.uniform(-1.0, 1.0, size=(sim.action_dim,)).astype(np.float32) for aid in sim.agent_ids}
            res = sim.step(actions)

            for aid in sim.agent_ids:
                total_rewards[aid] += res.rewards[aid]

            if all(res.terminated[aid] or res.truncated[aid] for aid in sim.agent_ids):
                print(f"Episode finished at step {step + 1} | returns={total_rewards}")
                obs = sim.reset()
                total_rewards = {aid: 0.0 for aid in sim.agent_ids}

        print(f"Done. Sample obs shape for {sim.agent_ids[0]}: {obs[sim.agent_ids[0]].shape}")


if __name__ == "__main__":
    main()
