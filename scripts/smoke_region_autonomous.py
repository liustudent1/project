from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from envs.region_autonomous.mlp_policy import RegionAutonomousMLP
from envs.region_autonomous.smoke_env import RegionAutonomousSmokeEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Short CPU smoke test for the region_autonomous contract.")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    env = RegionAutonomousSmokeEnv()
    policy = RegionAutonomousMLP()
    observation = env.reset()
    total_reward = 0.0
    termination = None
    for step in range(max(1, args.steps)):
        with torch.no_grad():
            action = policy(observation).squeeze(0)
        result = env.step(action)
        observation = result.observation
        total_reward += float(result.reward.item())
        termination = result.termination
        if termination.done:
            break
    print(f"[SMOKE] steps={step + 1} total_reward={total_reward:.4f}")
    print(
        f"[SMOKE] obs_grid={tuple(observation['grid'].shape)} "
        f"obs_robot={tuple(observation['robot'].shape)} action=(6,)"
    )
    print(f"[SMOKE] termination={termination.reason if termination else 'none'}")


if __name__ == "__main__":
    main()
