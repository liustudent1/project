"""Diagnose generated expert trajectories before RL training.

This script checks whether the virtual expert path is geometrically reasonable:

- nozzle pose reconstructed from joint trajectory
- spray direction angle to the target surface normal
- standoff and nozzle-position tracking error
- spray footprint leakage outside the current panel
- footprint center occupancy in an edge band
"""

import argparse
import json
import math
from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


from envs.gantry_kinematics import DEFAULT_KINEMATICS, joint_positions_to_nozzle_position
from envs import surface_metadata
from envs.surface_metadata import DEFAULT_DYNAMIC_WORKPIECE_POS, surface_metadata_from_block_info


def parse_args():
    parser = argparse.ArgumentParser(description="Diagnose a block expert trajectory.")
    parser.add_argument("--block", required=True, help="Block name under data/blocks, e.g. flat_shapes/var_03_large.")
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Optional directory containing optimized_aco_waypoints.pt and expert_trajectory.pt.",
    )
    parser.add_argument("--cone_half_angle_deg", type=float, default=None, help="Override cone half angle for footprint checks.")
    parser.add_argument("--edge_band_fraction", type=float, default=0.5, help="Edge band width as a fraction of footprint radius.")
    parser.add_argument("--samples_per_footprint", type=int, default=32, help="Samples on each footprint circle for outside checks.")
    return parser.parse_args()


def normalize(vec: torch.Tensor) -> torch.Tensor:
    return vec / (torch.linalg.norm(vec, dim=-1, keepdim=True) + 1e-8)


def spray_direction_from_joints(joints: torch.Tensor) -> torch.Tensor:
    """Physical nozzle local +X direction from rotate1/rotate2 joints."""
    rotate1 = joints[:, 3]
    rotate2 = joints[:, 4]
    kin = DEFAULT_KINEMATICS
    yaw = rotate1 / kin.rotate1_sign
    pitch = rotate2 / kin.rotate2_sign
    direction = torch.stack(
        [
            torch.cos(pitch) * torch.cos(yaw),
            torch.cos(pitch) * torch.sin(yaw),
            -torch.sin(pitch),
        ],
        dim=1,
    )
    return normalize(direction)


def quantiles(values: torch.Tensor, qs=(0.0, 0.5, 0.9, 0.95, 1.0)):
    if values.numel() == 0:
        return {q: 0.0 for q in qs}
    q_tensor = torch.tensor(qs, dtype=values.dtype, device=values.device)
    result = torch.quantile(values, q_tensor)
    return {q: float(v.item()) for q, v in zip(qs, result)}


def format_quantiles(name: str, values: torch.Tensor, unit: str = ""):
    qs = quantiles(values)
    suffix = f" {unit}" if unit else ""
    return (
        f"{name}: min={qs[0.0]:.4f}{suffix}, p50={qs[0.5]:.4f}{suffix}, "
        f"p90={qs[0.9]:.4f}{suffix}, p95={qs[0.95]:.4f}{suffix}, max={qs[1.0]:.4f}{suffix}"
    )


def footprint_outside_fraction(hit_u: torch.Tensor, hit_v: torch.Tensor, half_u: float, half_v: float, radius: float, samples: int):
    if hit_u.numel() == 0:
        return torch.zeros(0), torch.zeros(0)
    angles = torch.linspace(0.0, 2.0 * math.pi, max(8, samples) + 1, dtype=hit_u.dtype)[:-1]
    du = torch.cos(angles).unsqueeze(0) * radius
    dv = torch.sin(angles).unsqueeze(0) * radius
    sample_u = hit_u.unsqueeze(1) + du
    sample_v = hit_v.unsqueeze(1) + dv
    outside = (sample_u < -half_u) | (sample_u > half_u) | (sample_v < -half_v) | (sample_v > half_v)
    any_outside = outside.any(dim=1)
    outside_frac = outside.float().mean(dim=1)
    return any_outside.float(), outside_frac


def main():
    args = parse_args()
    block_dir = PROJECT_ROOT / "data" / "blocks" / args.block
    root_dir = Path(args.root) if args.root is not None else block_dir
    info_path = block_dir / "block_info.json"
    waypoint_path = root_dir / "optimized_aco_waypoints.pt"
    trajectory_path = root_dir / "expert_trajectory.pt"

    if not info_path.exists():
        raise FileNotFoundError(info_path)
    if not waypoint_path.exists():
        raise FileNotFoundError(waypoint_path)
    if not trajectory_path.exists():
        raise FileNotFoundError(trajectory_path)

    with open(info_path, "r") as f:
        info = json.load(f)
    meta = surface_metadata_from_block_info(info, workpiece_pos=DEFAULT_DYNAMIC_WORKPIECE_POS)

    class SurfaceEnv:
        device = torch.device("cpu")
        board_constants = meta

    surface_env = SurfaceEnv()

    waypoints = torch.load(waypoint_path, map_location="cpu")
    joints = torch.load(trajectory_path, map_location="cpu")
    positions = waypoints["positions"].to(dtype=torch.float32)
    surface_points = waypoints.get("surface_points", positions).to(dtype=torch.float32)
    spray_mask = waypoints.get("spray_mask", torch.ones(positions.shape[0], dtype=torch.bool)).to(dtype=torch.bool)

    half_u = float(meta["extent_u"]) / 2.0
    half_v = float(meta["extent_v"]) / 2.0

    actual_positions = joint_positions_to_nozzle_position(joints, DEFAULT_KINEMATICS).to(dtype=torch.float32)
    actual_dirs = spray_direction_from_joints(joints.to(dtype=torch.float32))
    t, hit, hit_u, hit_v, denom = surface_metadata.project_ray_to_surface(
        surface_env, actual_positions, actual_dirs
    )
    local_normal = surface_metadata.surface_normal_at(surface_env, hit)
    cos_align = torch.clamp((actual_dirs * local_normal).sum(dim=1), -1.0, 1.0)
    angle_deg = torch.rad2deg(torch.acos(cos_align))

    standoff = t
    nozzle_error = torch.linalg.norm(actual_positions - positions, dim=1)
    hit_error = torch.linalg.norm(hit - surface_points, dim=1)

    standoff_nominal = float(waypoints.get("standoff", 0.35))
    cone_half_angle = float(args.cone_half_angle_deg if args.cone_half_angle_deg is not None else waypoints.get("cone_half_angle_deg", 12.0))
    radius = standoff_nominal * math.tan(math.radians(cone_half_angle))
    on_idx = spray_mask & (t > 0.0) & (denom > 1e-5)

    any_outside, outside_frac = footprint_outside_fraction(
        hit_u[on_idx],
        hit_v[on_idx],
        half_u=half_u,
        half_v=half_v,
        radius=radius,
        samples=args.samples_per_footprint,
    )
    edge_band = radius * max(0.0, float(args.edge_band_fraction))
    edge_center = (
        (half_u - hit_u[on_idx].abs() <= edge_band)
        | (half_v - hit_v[on_idx].abs() <= edge_band)
    )
    center_outside = (
        (hit_u[on_idx] < -half_u)
        | (hit_u[on_idx] > half_u)
        | (hit_v[on_idx] < -half_v)
        | (hit_v[on_idx] > half_v)
    )

    print(f"[INFO] Expert trajectory diagnosis: {args.block}")
    print(f"       root: {root_dir}")
    print(f"       steps={joints.shape[0]}, spray_on={int(spray_mask.sum().item())}/{spray_mask.numel()}")
    print(
        "       meta: "
        f"rows={waypoints.get('rows', 'unknown')}, margin={waypoints.get('margin', 'unknown')}, "
        f"effective_margin={waypoints.get('effective_margin', 'unknown')}, "
        f"contain_spray_footprint={waypoints.get('contain_spray_footprint', False)}, "
        f"final_exit={waypoints.get('final_exit', 0.0)}, append_final_exit={waypoints.get('append_final_exit', False)}"
    )
    print(
        f"       surface={meta.get('surface_mode', 'plane')}, "
        f"extents=({float(meta['extent_u']):.3f}, {float(meta['extent_v']):.3f}), "
        f"footprint radius≈{radius:.4f} m"
    )
    print(format_quantiles("       expert angle all", angle_deg, "deg"))
    print(format_quantiles("       expert angle spray-on", angle_deg[spray_mask], "deg"))
    print(format_quantiles("       standoff spray-on", standoff[spray_mask], "m"))
    print(format_quantiles("       nozzle tracking error", nozzle_error, "m"))
    print(format_quantiles("       ray hit vs planned surface", hit_error[spray_mask], "m"))
    if any_outside.numel() > 0:
        print(f"       spray center outside panel: {float(center_outside.float().mean().item() * 100.0):.2f} % of spray-on samples")
        print(f"       footprint any outside panel: {float(any_outside.mean().item() * 100.0):.2f} % of spray-on samples")
        print(f"       footprint sample outside mean: {float(outside_frac.mean().item() * 100.0):.2f} %")
        print(f"       footprint centers in edge band ({args.edge_band_fraction:.2f} radius): {float(edge_center.float().mean().item() * 100.0):.2f} %")


if __name__ == "__main__":
    main()
