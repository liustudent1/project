"""Compatibility expert generator using the unified gantry kinematics.

The old version used Differential IK on Link_5. That conflicted with the
project-wide convention that Link_5 is frame 6 and the physical nozzle TCP is
frame 8. This script keeps the old filename, but now converts waypoint tensors
through envs.gantry_kinematics only.
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


from envs.gantry_kinematics import DEFAULT_KINEMATICS, limit_report, surface_targets_to_joints


def parse_args():
    parser = argparse.ArgumentParser(description="Generate expert_trajectory.pt from waypoint tensors.")
    parser.add_argument(
        "--input",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "optimized_aco_waypoints.pt"),
        help="Waypoint .pt with positions and optional normals.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "expert_trajectory.pt"),
        help="Output joint trajectory .pt.",
    )
    parser.add_argument(
        "--positions_are",
        choices=["nozzle", "surface"],
        default="nozzle",
        help="Whether waypoint positions are nozzle TCP positions or surface hit positions.",
    )
    parser.add_argument("--standoff", type=float, default=0.35, help="Used when --positions_are surface.")
    parser.add_argument("--target_length", type=int, default=300, help="Resampled trajectory length.")
    parser.add_argument("--skip_limit_check", action="store_true", help="Skip joint limit warnings.")
    return parser.parse_args()


def load_waypoints(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Waypoint file not found: {path}")
    data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict) or "positions" not in data:
        raise TypeError("Waypoint file must contain a dict with key 'positions'.")
    positions = data["positions"].detach().cpu().float() if isinstance(data["positions"], torch.Tensor) else torch.tensor(data["positions"], dtype=torch.float32)
    normals = data.get("normals")
    if normals is None:
        normals = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(positions.shape[0], 1)
    elif isinstance(normals, torch.Tensor):
        normals = normals.detach().cpu().float()
    else:
        normals = torch.tensor(normals, dtype=torch.float32)
    return positions, normals


def resample_joints(joints: torch.Tensor, target_length: int) -> torch.Tensor:
    if target_length <= 0 or joints.shape[0] == target_length:
        return joints
    data = joints.t().unsqueeze(0)
    out = F.interpolate(data, size=target_length, mode="linear", align_corners=True)
    return out.squeeze(0).t()


def main():
    args = parse_args()
    positions, normals = load_waypoints(args.input)
    joints = surface_targets_to_joints(
        target_pos=positions,
        target_normal=normals,
        standoff=args.standoff,
        positions_are=args.positions_are,
        kin=DEFAULT_KINEMATICS,
    )
    joints = resample_joints(joints, args.target_length)

    if not args.skip_limit_check:
        warnings = limit_report(joints)
        for warning in warnings:
            print(f"[WARN] {warning}")
        if warnings:
            print("[WARN] Trajectory was still written; review limits before training or hardware export.")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(joints, args.output)
    print(f"[SUCCESS] Expert joint trajectory saved: {args.output}")
    print(f"          shape: {tuple(joints.shape)}")
    print("          convention: [move1, move2, move3, rotate1, rotate2], nozzle TCP frame 8")


if __name__ == "__main__":
    main()
