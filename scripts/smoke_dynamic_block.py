"""Lightweight dynamic block environment smoke test.

This verifies the Isaac Lab environment, dynamic USD, surface metadata,
waypoints, and expert trajectory without starting PPO/RSL-RL training.
"""

import argparse
import os
import sys


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Smoke-test a dynamic painting block.")
parser.add_argument("--block", type=str, required=True, help="Block name, e.g. test_part/sub_00_flat.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of parallel envs.")
parser.add_argument("--steps", type=int, default=50, help="Number of sim steps.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

from envs.env_cfg import PaintingEnvCfg, PaintingSceneCfg, build_dynamic_board_constants
from isaaclab.envs import ManagerBasedRLEnv


def load_pt(path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return torch.load(path, map_location=device)


def main():
    env_cfg = PaintingEnvCfg()
    env_cfg.scene = PaintingSceneCfg.build_dynamic(block_name=args_cli.block, num_envs=args_cli.num_envs)
    env_cfg.scene.num_envs = args_cli.num_envs
    env = ManagerBasedRLEnv(cfg=env_cfg)

    try:
        env.board_constants = build_dynamic_board_constants(args_cli.block)
        block_dir = os.path.join(PROJECT_ROOT, "data", "blocks", args_cli.block)
        waypoint_path = os.path.join(block_dir, "optimized_aco_waypoints.pt")
        expert_path = os.path.join(block_dir, "expert_trajectory.pt")

        waypoints = load_pt(waypoint_path, env.device)
        env.expert_positions = waypoints["positions"]
        env.expert_normals = waypoints.get("normals")
        if "spray_mask" in waypoints:
            env.expert_spray_mask = waypoints["spray_mask"].to(env.device).bool()
        env.trajectory_tensor = load_pt(expert_path, env.device)
        env.trajectory_length = env.trajectory_tensor.shape[0]
        env.traj_offset_buf = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

        print("[INFO] Dynamic block smoke test")
        print(f"       block: {args_cli.block}")
        print(f"       envs: {env.num_envs}")
        print(f"       surface center: {env.board_constants['surface_center']}")
        print(f"       spray direction: {env.board_constants['surface_normal']}")
        print(f"       waypoints: {tuple(env.expert_positions.shape)}")
        print(f"       expert trajectory: {tuple(env.trajectory_tensor.shape)}")
        sys.stdout.flush()

        env.reset()
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        actions[:, -1] = 1.0
        last_reward = None
        for _ in range(args_cli.steps):
            _, reward, terminated, truncated, _ = env.step(actions)
            last_reward = reward
            if bool(torch.any(terminated | truncated).item()):
                env.reset()

        print(f"[SUCCESS] Smoke test completed for {args_cli.steps} steps.")
        if last_reward is not None:
            print(f"          reward mean={last_reward.mean().item():+.6f}, first={last_reward[0].item():+.6f}")
        sys.stdout.flush()
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        sys.stdout.flush()
        simulation_app.close()
