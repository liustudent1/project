"""Export a global trajectory tensor to a joint-space CSV.

Preferred input format:
  {
    "target_pos": Tensor[N,3],       # global target position
    "target_normal": Tensor[N,3],    # desired spray direction in global frame
    "spray_on": Tensor[N] optional,
    "joint_positions": Tensor[N,5] optional,
    "dt": float optional
  }

If joint_positions is absent, this script uses the current gantry convention:
  move1 -> world Y, move2 -> world X, move3 -> world Z,
  rotate1 -> yaw about Z, rotate2 -> pitch about Y,
  nozzle local +X is the spray forward axis.

The analytical mapping is suitable for Isaac-side replay and format checking.
For real hardware, validate signs, zero offsets, servo units, speed limits, and
controller handshake before sending the CSV to the industrial controller.
"""

import argparse
import csv
from pathlib import Path

import torch

from envs.gantry_kinematics import (
    DEFAULT_KINEMATICS,
    limit_report,
    print_kinematic_summary,
    surface_targets_to_joints,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Export global_trajectory.pt to final_trajectory.csv")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input .pt path. Default: data/blocks/<part_name>/global_trajectory.pt or data/global_trajectory.pt",
    )
    parser.add_argument("--part_name", type=str, default=None, help="Part name under data/blocks/<part_name>/")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path.")
    parser.add_argument("--servo_dt", type=float, default=None, help="Servo period in seconds. Default from input dt or 0.01.")
    parser.add_argument(
        "--positions_are",
        choices=["nozzle", "surface"],
        default="nozzle",
        help="Whether target_pos is nozzle position or surface hit position.",
    )
    parser.add_argument("--standoff", type=float, default=0.35, help="Used when --positions_are surface.")
    parser.add_argument("--print_kinematics", action="store_true", help="Print configured gantry dimensions and zero offsets.")
    parser.add_argument("--spray_on", type=int, choices=[0, 1], default=None, help="Override spray switch for all rows.")
    parser.add_argument("--skip_limit_check", action="store_true", help="Do not warn about configured joint limits.")
    return parser.parse_args()


def resolve_input(args):
    if args.input:
        return Path(args.input)
    if args.part_name:
        return PROJECT_ROOT / "data" / "blocks" / args.part_name / "global_trajectory.pt"
    return PROJECT_ROOT / "data" / "global_trajectory.pt"


def resolve_output(args, input_path):
    if args.output:
        return Path(args.output)
    return input_path.with_name("final_trajectory.csv")


def to_tensor(data, *names, required=True):
    for name in names:
        if name in data:
            value = data[name]
            return value.detach().cpu().float() if isinstance(value, torch.Tensor) else torch.tensor(value, dtype=torch.float32)
    if required:
        raise KeyError(f"Input trajectory is missing required field: one of {names}")
    return None


def compute_joint_positions(target_pos, target_normal, args):
    return surface_targets_to_joints(
        target_pos=target_pos,
        target_normal=target_normal,
        standoff=args.standoff,
        positions_are=args.positions_are,
        kin=DEFAULT_KINEMATICS,
    )


def warn_joint_limits(joint_positions):
    warnings = limit_report(joint_positions)
    for warning in warnings:
        print(f"[WARN] {warning}")
    if warnings:
        print("[WARN] CSV was still written. Check target poses, surface/nozzle mode, and real-machine limits before use.")


def main():
    args = parse_args()
    if args.print_kinematics:
        print_kinematic_summary()
    input_path = resolve_input(args)
    output_path = resolve_output(args, input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input trajectory not found: {input_path}")

    data = torch.load(input_path, map_location="cpu")
    if not isinstance(data, dict):
        raise TypeError("Expected input .pt to contain a dict.")

    joint_positions = to_tensor(data, "joint_positions", "joints", required=False)
    target_pos = to_tensor(data, "target_pos", "positions", required=joint_positions is None)
    target_normal = to_tensor(data, "target_normal", "normals", required=joint_positions is None)

    if joint_positions is None:
        joint_positions = compute_joint_positions(target_pos, target_normal, args)
    if joint_positions.ndim != 2 or joint_positions.shape[1] != 5:
        raise ValueError(f"joint_positions must have shape [N,5], got {tuple(joint_positions.shape)}")
    if not args.skip_limit_check:
        warn_joint_limits(joint_positions)

    spray = to_tensor(data, "spray_on", "spray", required=False)
    if spray is None:
        spray = torch.ones(joint_positions.shape[0], dtype=torch.float32)
    if args.spray_on is not None:
        spray = torch.full((joint_positions.shape[0],), float(args.spray_on), dtype=torch.float32)
    spray = (spray.reshape(-1) > 0.5).int()

    dt = args.servo_dt
    if dt is None:
        dt = float(data.get("dt", 0.01))
    time = torch.arange(joint_positions.shape[0], dtype=torch.float32) * dt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "move1", "move2", "move3", "rotate1", "rotate2", "spray_on"])
        for i in range(joint_positions.shape[0]):
            writer.writerow(
                [
                    f"{time[i].item():.6f}",
                    f"{joint_positions[i, 0].item():.9f}",
                    f"{joint_positions[i, 1].item():.9f}",
                    f"{joint_positions[i, 2].item():.9f}",
                    f"{joint_positions[i, 3].item():.9f}",
                    f"{joint_positions[i, 4].item():.9f}",
                    int(spray[i].item()),
                ]
            )

    print(f"[SUCCESS] Final trajectory CSV exported: {output_path}")
    print(f"  rows: {joint_positions.shape[0]}")
    print(f"  dt: {dt:.6f} s")
    print(f"  columns: t, move1, move2, move3, rotate1, rotate2, spray_on")


if __name__ == "__main__":
    main()
