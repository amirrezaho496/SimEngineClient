"""
PettingZoo ParallelEnv API compliance test.

Set SIMENGINE_TEST_LIVE=1 while a SimEngine server is running on multi_agent_arena.json
(map name from SIMENGINE_MAP, default 'SimEngineRL_v4') to run the official test:

    set SIMENGINE_TEST_LIVE=1
    pytest tests/test_pettingzoo_api.py -v
"""

from __future__ import annotations

import os
import pytest


@pytest.mark.skipif(
    os.environ.get("SIMENGINE_TEST_LIVE") != "1",
    reason="Live IPC test skipped. Run SimEngine on multi_agent_arena.json and set SIMENGINE_TEST_LIVE=1.",
)
def test_pettingzoo_parallel_api_live() -> None:
    pettingzoo_test = pytest.importorskip("pettingzoo.test")
    from simengine import SimEngineParallelEnv

    map_name = os.environ.get("SIMENGINE_MAP", "SimEngineRL_v4")
    env = SimEngineParallelEnv(map_name=map_name)
    try:
        pettingzoo_test.parallel_api_test(env, num_cycles=50)
    finally:
        env.close()
