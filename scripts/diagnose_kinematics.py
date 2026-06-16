"""Compare Isaac-reported nozzle pose with the analytical gantry model.

This is a calibration helper, not a training script. It runs several joint
poses, reads the RayCaster/TCP pose from Isaac Lab, and compares it with the
lightweight model in envs.gantry_kinematics.
"""

import argparse
import math
import os
import sys


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Diagnose 5-DOF gantry kinematics against Isaac poses.")
parser.add_argument(
    "--poses",
    type=str,
    default="zero,move1,move2,move3,yaw_to_board,pitch",
    help="Comma-separated built-in poses: zero,move1,move2,move3,yaw_to_board,pitch.",
)
parser.add_argument("--hold", action="store_true", help="Hold the final pose for visual inspection.")
parser.add_argument("--hold_seconds", type=float, default=0.0, help="Hold final pose for N seconds.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

from envs.env_cfg import PaintingEnvCfg
from envs.gantry_kinematics import (
    DEFAULT_KINEMATICS,
    joint_positions_to_nozzle_position,
    normal_to_rotary_joints,
    nozzle_tcp_from_sensor_data,
)
from isaaclab.envs import ManagerBasedRLEnv


POSES = {
    "zero": [0.0, 0.0, 0.0, 0.0, 0.0],
    "move1": [0.20, 0.0, 0.0, 0.0, 0.0],
    "move2": [0.0, 0.20, 0.0, 0.0, 0.0],
    "move3": [0.0, 0.0, 0.20, 0.0, 0.0],
    "yaw_to_board": [0.0, 0.0, 0.0, -math.pi / 2.0, 0.0],
    "pitch": [0.0, 0.0, 0.0, 0.0, 0.35],
}


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    vx, vy, vz = v[0], v[1], v[2]
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return torch.stack([rx, ry, rz], dim=1)


def fmt(values):
    return "[" + ", ".join(f"{float(v):+.6f}" for v in values) + "]"


def analytical_nozzle_pos(joints, device):
    joint_tensor = torch.tensor([joints], dtype=torch.float32, device=device)
    return joint_positions_to_nozzle_position(joint_tensor, DEFAULT_KINEMATICS)[0]


def analytical_forward(joints, device):
    rotate1 = torch.tensor([joints[3]], dtype=torch.float32, device=device)
    rotate2 = torch.tensor([joints[4]], dtype=torch.float32, device=device)
    kin = DEFAULT_KINEMATICS
    yaw = rotate1 / kin.rotate1_sign
    pitch = rotate2 / kin.rotate2_sign
    x = torch.cos(pitch) * torch.cos(yaw)
    y = torch.cos(pitch) * torch.sin(yaw)
    z = -torch.sin(pitch)
    return torch.stack([x, y, z], dim=1)[0]


def set_joints(env, joints):
    robot = env.scene["robot"]
    joint_tensor = torch.tensor([joints], dtype=torch.float32, device=env.device)
    vel = torch.zeros_like(joint_tensor)
    robot.write_joint_state_to_sim(joint_tensor, vel)


def main():
    env_cfg = PaintingEnvCfg()
    env_cfg.scene.num_envs = 1
    env = ManagerBasedRLEnv(cfg=env_cfg)

    try:
        env.reset()
        zero_actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        names = [name.strip() for name in args_cli.poses.split(",") if name.strip()]
        print("\n" + "=" * 94)
        print("Gantry Kinematics Diagnostic")
        print("=" * 94)
        print(f"Joint order: {env.scene['robot'].data.joint_names}")
        print(f"Analytical zero frame6 offset: {fmt(DEFAULT_KINEMATICS.zero_frame6_offset.tolist())}")
        print(f"Analytical zero nozzle offset: {fmt(DEFAULT_KINEMATICS.zero_nozzle_offset.tolist())}")
        print(f"TCP offset frame6 -> nozzle: {fmt(DEFAULT_KINEMATICS.tcp_offset_from_frame6)}")
        print("-" * 94)

        for name in names:
            if name not in POSES:
                print(f"[WARN] Unknown pose skipped: {name}")
                continue
            joints = POSES[name]
            set_joints(env, joints)
            for _ in range(3):
                env.step(zero_actions)

            sensor = env.scene.sensors["spray_gun_sensor"]
            frame6_pos = (sensor.data.pos_w - env.scene.env_origins)[0]
            nozzle_pos, _ = nozzle_tcp_from_sensor_data(sensor.data, env.scene.env_origins)
            pos = nozzle_pos[0]
            quat = sensor.data.quat_w
            forward = quat_rotate(quat, torch.tensor([1.0, 0.0, 0.0], device=env.device))[0]
            pred_pos = analytical_nozzle_pos(joints, env.device)
            pred_forward = analytical_forward(joints, env.device)
            pos_err = pos - pred_pos
            fwd_dot = torch.dot(forward, pred_forward).item()

            print(f"Pose: {name}")
            print(f"  joints [m1,m2,m3,r1,r2]   = {fmt(joints)}")
            print(f"  Isaac frame6 pos env       = {fmt(frame6_pos.tolist())}")
            print(f"  Isaac nozzle TCP pos env   = {fmt(pos.tolist())}")
            print(f"  Analytic nozzle pos env    = {fmt(pred_pos.tolist())}")
            print(f"  pos error Isaac-analytic   = {fmt(pos_err.tolist())}")
            print(f"  Isaac nozzle +X forward    = {fmt(forward.tolist())}")
            print(f"  Analytic +X forward        = {fmt(pred_forward.tolist())}")
            print(f"  forward dot                = {fwd_dot:+.6f}")
            print("-" * 94)

        if args_cli.hold or args_cli.hold_seconds > 0:
            held = 0.0
            print("[INFO] Holding final pose.")
            while simulation_app.is_running():
                env.step(zero_actions)
                if args_cli.hold_seconds > 0 and not args_cli.hold:
                    held += env.step_dt
                    if held >= args_cli.hold_seconds:
                        break
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
