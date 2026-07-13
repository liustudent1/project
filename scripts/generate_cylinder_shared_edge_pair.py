"""Generate a diagnostic two-module cylinder course with one shared seam.

The generated workpiece is one continuous cylinder patch split conceptually
into two adjacent modules along the u axis.  This lets replay metrics measure
the accumulated film near the internal seam instead of inferring seam risk from
outer-edge statistics alone.

This script is diagnostic-only.  It should not be used as a BC/PPO training
course because splitting one constant-curvature panel teaches an artificial
seam where the production planner should merge the region.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from envs.gantry_kinematics import DEFAULT_KINEMATICS, limit_report, surface_targets_to_joints
from envs.surface_metadata import DEFAULT_DYNAMIC_WORKPIECE_POS
from scripts.generate_curved_surface_course import surface_pose, write_converter_config, write_obj


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a shared-edge cylinder pair course.")
    parser.add_argument("--output", default="curved_surfaces/cylinder_r4_pair_shared_left_owner_x4_v1")
    parser.add_argument("--radius", type=float, default=4.0)
    parser.add_argument(
        "--module_extent_u",
        type=float,
        default=0.9,
        help="Each conceptual module width. Default keeps the two-module pair within the existing 1.8 m reachable span.",
    )
    parser.add_argument("--extent_v", type=float, default=1.4)
    parser.add_argument("--apex_z", type=float, default=0.09)
    parser.add_argument("--center_tilt_deg", type=float, default=12.0)
    parser.add_argument("--thickness", type=float, default=0.05)
    parser.add_argument("--rows", type=int, default=11)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--margin_mode", choices=("fixed", "footprint"), default="footprint")
    parser.add_argument("--spray_cone_half_angle_deg", type=float, default=12.0)
    parser.add_argument("--footprint_margin_clearance", type=float, default=0.004)
    parser.add_argument("--standoff", type=float, default=0.35)
    parser.add_argument("--target_spray_speed", type=float, default=0.421)
    parser.add_argument("--entry_hold_steps", type=int, default=40)
    parser.add_argument("--turn_steps", type=int, default=14)
    parser.add_argument("--module_transfer_steps", type=int, default=50)
    parser.add_argument("--edge_transfer_steps", type=int, default=40)
    parser.add_argument("--edge_pass_speed_scale", type=float, default=4.0)
    parser.add_argument(
        "--shared_owner",
        choices=("none", "left_u_max", "right_u_min", "both"),
        default="left_u_max",
        help="Which local module side owns the internal seam compensation.",
    )
    parser.add_argument("--terminal_off_steps", type=int, default=80)
    parser.add_argument("--mesh_u_segments", type=int, default=48)
    parser.add_argument("--mesh_v_segments", type=int, default=48)
    return parser.parse_args()


def effective_margin(args):
    footprint_radius = args.standoff * math.tan(math.radians(args.spray_cone_half_angle_deg))
    margin = float(args.margin)
    if args.margin_mode == "footprint":
        if args.spray_cone_half_angle_deg <= 0.0:
            raise ValueError("--spray_cone_half_angle_deg must be positive.")
        if args.footprint_margin_clearance < 0.0:
            raise ValueError("--footprint_margin_clearance must be non-negative.")
        margin = footprint_radius + float(args.footprint_margin_clearance)
    return margin, footprint_radius


def mesh_vertices_faces(args):
    extent_u = 2.0 * args.module_extent_u
    us = [(-0.5 + i / args.mesh_u_segments) * extent_u for i in range(args.mesh_u_segments + 1)]
    vs = [(-0.5 + j / args.mesh_v_segments) * args.extent_v for j in range(args.mesh_v_segments + 1)]
    vertices = []
    center_tilt = math.radians(args.center_tilt_deg)
    axis_y = -args.radius * math.sin(center_tilt)
    axis_z = args.apex_z - args.radius * math.cos(center_tilt)
    for radial_offset in (0.0, -args.thickness):
        shell_radius = args.radius + radial_offset
        for u in us:
            for v in vs:
                theta = center_tilt + v / args.radius
                vertices.append((u, axis_y + shell_radius * math.sin(theta), axis_z + shell_radius * math.cos(theta)))

    nv = len(vs)
    shell_size = len(us) * nv
    faces = []
    for shell in range(2):
        offset = shell * shell_size
        for i in range(len(us) - 1):
            for j in range(nv - 1):
                a = offset + i * nv + j
                b = a + nv
                c = b + 1
                d = a + 1
                faces.append((a, b, c, d) if shell == 0 else (a, d, c, b))
    for i in range(len(us) - 1):
        for j in (0, nv - 1):
            a = i * nv + j
            b = (i + 1) * nv + j
            faces.append((a, a + shell_size, b + shell_size, b))
    for i in (0, len(us) - 1):
        for j in range(nv - 1):
            a = i * nv + j
            b = a + 1
            faces.append((a, b, b + shell_size, a + shell_size))
    return vertices, faces


def build_course(args):
    if args.rows < 2:
        raise ValueError("--rows must be at least 2.")
    if args.module_extent_u <= 0.0 or args.extent_v <= 0.0:
        raise ValueError("Module extents must be positive.")
    if args.edge_pass_speed_scale <= 0.0:
        raise ValueError("--edge_pass_speed_scale must be positive.")

    margin, footprint_radius = effective_margin(args)
    if margin * 2.0 >= min(args.module_extent_u, args.extent_v):
        raise ValueError("Margin leaves no paintable surface.")

    world_offset = torch.tensor(DEFAULT_DYNAMIC_WORKPIECE_POS, dtype=torch.float32)
    center_tilt = math.radians(args.center_tilt_deg)
    v_rows = torch.linspace(-0.5 * args.extent_v + margin, 0.5 * args.extent_v - margin, args.rows)
    line_length = args.module_extent_u - 2.0 * margin
    side_length = args.extent_v - 2.0 * margin
    line_steps = max(8, int(round(line_length / (args.target_spray_speed * 0.02))))
    edge_steps = max(8, int(round(side_length / (args.target_spray_speed * args.edge_pass_speed_scale * 0.02))))

    positions = []
    normals = []
    surface_points = []
    spray_mask = []
    boundary_distance = []
    module_id = []
    seam_distance = []

    def append_segment(u_values, v_values, spray_on, module_index):
        surf_local, normal, outward = surface_pose(u_values, v_values, args.radius, args.apex_z, center_tilt)
        surf_world = surf_local + world_offset
        nozzle_world = surf_world + outward * args.standoff
        positions.append(nozzle_world)
        normals.append(normal)
        surface_points.append(surf_world)
        spray_mask.append(torch.full((u_values.numel(),), bool(spray_on), dtype=torch.bool))
        total_extent_u = 2.0 * args.module_extent_u
        boundary_distance.append(
            torch.minimum(0.5 * total_extent_u - torch.abs(u_values), 0.5 * args.extent_v - torch.abs(v_values))
        )
        module_id.append(torch.full((u_values.numel(),), int(module_index), dtype=torch.long))
        seam_distance.append(torch.abs(u_values))

    def append_transfer(current_u, current_v, target_u, target_v, steps, module_index):
        if abs(current_u - target_u) < 1e-6 and abs(current_v - target_v) < 1e-6:
            return target_u, target_v
        append_segment(
            torch.linspace(current_u, target_u, steps),
            torch.linspace(current_v, target_v, steps),
            False,
            module_index,
        )
        return target_u, target_v

    def append_module_raster(u0, u1, module_index, start_from_min=True):
        u_min = u0 + margin
        u_max = u1 - margin
        current_u = u_min if start_from_min else u_max
        current_v = float(v_rows[0])
        if not positions:
            append_segment(
                torch.full((args.entry_hold_steps,), current_u),
                torch.full((args.entry_hold_steps,), current_v),
                False,
                module_index,
            )

        for row in range(args.rows):
            start_u, end_u = (u_min, u_max) if (row % 2 == 0) == start_from_min else (u_max, u_min)
            if abs(current_u - start_u) > 1e-6 or abs(current_v - float(v_rows[row])) > 1e-6:
                current_u, current_v = append_transfer(
                    current_u,
                    current_v,
                    start_u,
                    float(v_rows[row]),
                    args.turn_steps,
                    module_index,
                )
            append_segment(
                torch.linspace(start_u, end_u, line_steps),
                torch.full((line_steps,), float(v_rows[row])),
                True,
                module_index,
            )
            current_u = end_u
            current_v = float(v_rows[row])
            if row + 1 < args.rows:
                current_u, current_v = append_transfer(
                    current_u,
                    current_v,
                    end_u,
                    float(v_rows[row + 1]),
                    args.turn_steps,
                    module_index,
                )
        return current_u, current_v

    def append_seam_pass(current_u, current_v, owner):
        if owner == "left_u_max":
            target_u = -margin
            module_index = 0
        elif owner == "right_u_min":
            target_u = margin
            module_index = 1
        else:
            return current_u, current_v
        bottom_v = float(v_rows[0])
        top_v = float(v_rows[-1])
        current_u, current_v = append_transfer(current_u, current_v, target_u, current_v, args.edge_transfer_steps, module_index)
        next_v = bottom_v if current_v > 0.0 else top_v
        append_segment(
            torch.full((edge_steps,), target_u),
            torch.linspace(current_v, next_v, edge_steps),
            True,
            module_index,
        )
        return target_u, next_v

    left_u0 = -args.module_extent_u
    left_u1 = 0.0
    right_u0 = 0.0
    right_u1 = args.module_extent_u

    current_u, current_v = append_module_raster(left_u0, left_u1, module_index=0, start_from_min=True)
    if args.shared_owner in ("left_u_max", "both"):
        current_u, current_v = append_seam_pass(current_u, current_v, "left_u_max")

    right_start_u = right_u0 + margin
    current_u, current_v = append_transfer(
        current_u,
        current_v,
        right_start_u,
        float(v_rows[0]),
        args.module_transfer_steps,
        module_index=1,
    )
    current_u, current_v = append_module_raster(right_u0, right_u1, module_index=1, start_from_min=True)
    if args.shared_owner in ("right_u_min", "both"):
        current_u, current_v = append_seam_pass(current_u, current_v, "right_u_min")

    append_segment(
        torch.full((args.terminal_off_steps,), current_u),
        torch.full((args.terminal_off_steps,), current_v),
        False,
        1,
    )

    positions = torch.cat(positions, dim=0)
    normals = torch.cat(normals, dim=0)
    surface_points = torch.cat(surface_points, dim=0)
    spray_mask = torch.cat(spray_mask, dim=0)
    boundary_distance = torch.cat(boundary_distance, dim=0)
    module_id = torch.cat(module_id, dim=0)
    seam_distance = torch.cat(seam_distance, dim=0)

    target_speed = torch.zeros(positions.shape[0], dtype=torch.float32)
    target_speed[1:] = torch.linalg.norm(positions[1:] - positions[:-1], dim=1) / 0.02
    target_speed[~spray_mask] = 0.0
    principal_curvatures = torch.zeros((positions.shape[0], 2), dtype=torch.float32)
    principal_curvatures[:, 1] = 1.0 / args.radius
    region_type = torch.ones(positions.shape[0], dtype=torch.long)

    joints = surface_targets_to_joints(
        target_pos=positions,
        target_normal=normals,
        positions_are="nozzle",
        kin=DEFAULT_KINEMATICS,
    )
    warnings = limit_report(joints)
    if warnings:
        raise RuntimeError("Generated course violates joint limits:\n  " + "\n  ".join(warnings))

    return {
        "positions": positions,
        "normals": normals,
        "surface_points": surface_points,
        "spray_mask": spray_mask,
        "principal_curvatures": principal_curvatures,
        "boundary_distance": boundary_distance,
        "target_speed": target_speed,
        "region_type": region_type,
        "module_id": module_id,
        "seam_distance": seam_distance,
        "standoff": float(args.standoff),
        "space": "env",
        "surface_mode": "cylinder",
        "radius": float(args.radius),
        "rows": int(args.rows),
        "total_steps": int(positions.shape[0]),
        "target_spray_speed": float(args.target_spray_speed),
        "module_extent_u": float(args.module_extent_u),
        "total_extent_u": float(2.0 * args.module_extent_u),
        "extent_v": float(args.extent_v),
        "margin": float(args.margin),
        "effective_margin": float(margin),
        "margin_mode": args.margin_mode,
        "spray_cone_half_angle_deg": float(args.spray_cone_half_angle_deg),
        "footprint_radius": float(footprint_radius),
        "footprint_margin_clearance": float(args.footprint_margin_clearance),
        "shared_owner": args.shared_owner,
        "edge_pass_speed_scale": float(args.edge_pass_speed_scale),
        "diagnostic_only": True,
        "diagnostic_reason": "constant-curvature panel split only for seam film measurement",
        "source": "generate_cylinder_shared_edge_pair.py",
    }, joints


def main():
    args = parse_args()
    output_dir = PROJECT_ROOT / "data" / "blocks" / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    vertices, faces = mesh_vertices_faces(args)
    obj_path = output_dir / "block_local.obj"
    write_obj(obj_path, vertices, faces)

    waypoint_data, joints = build_course(args)

    mins = [min(vertex[i] for vertex in vertices) for i in range(3)]
    maxs = [max(vertex[i] for vertex in vertices) for i in range(3)]
    bbox_center = [(mins[i] + maxs[i]) * 0.5 for i in range(3)]
    bbox_size = [maxs[i] - mins[i] for i in range(3)]
    extent_u = 2.0 * args.module_extent_u
    half_angle = 0.5 * args.extent_v / args.radius
    center_tilt = math.radians(args.center_tilt_deg)
    outward_center = [0.0, math.sin(center_tilt), math.cos(center_tilt)]
    spray_center = [-value for value in outward_center]
    tangent_v = [0.0, math.cos(center_tilt), -math.sin(center_tilt)]
    block_info = {
        "schema_version": 4,
        "sub_name": Path(args.output).name,
        "diagnostic_only": True,
        "diagnostic_reason": "constant-curvature panel split only for seam film measurement; do not use for BC/PPO training",
        "surface_mode": "cylinder",
        "surface_center": [0.0, 0.0, args.apex_z],
        "surface_normal": spray_center,
        "surface_outward_normal": outward_center,
        "tangent_u": [1.0, 0.0, 0.0],
        "tangent_v": tangent_v,
        "extent_u": extent_u,
        "extent_v": args.extent_v,
        "cylinder_axis_point": [
            0.0,
            -args.radius * math.sin(center_tilt),
            args.apex_z - args.radius * math.cos(center_tilt),
        ],
        "cylinder_axis": [1.0, 0.0, 0.0],
        "cylinder_radius": args.radius,
        "cylinder_angle_min": center_tilt - half_angle,
        "cylinder_angle_max": center_tilt + half_angle,
        "internal_seams": [{"name": "shared_u0", "axis": "u", "coord": 0.0}],
        "bounding_box": {"min": mins, "max": maxs, "center": bbox_center, "size": bbox_size},
        "coordinate_frame": {
            "u": "cylinder axis distance; left module [-module_extent_u, 0], right module [0, module_extent_u]",
            "v": "signed arc length from patch apex",
            "surface_normal": "desired inward spray direction",
        },
        "paint_model": {"type": "cylinder_parametric_circular_footprint"},
        "course": {
            "region_type": "low_curvature_shared_edge_pair",
            "principal_curvatures": [0.0, 1.0 / args.radius],
            "center_tilt_deg": args.center_tilt_deg,
            "margin_mode": args.margin_mode,
            "shared_owner": args.shared_owner,
            "edge_pass_speed_scale": args.edge_pass_speed_scale,
        },
    }

    (output_dir / "block_info.json").write_text(json.dumps(block_info, indent=2), encoding="utf-8")
    write_converter_config(output_dir / "config.yaml", obj_path, output_dir)
    torch.save(waypoint_data, output_dir / "optimized_aco_waypoints.pt")
    torch.save(joints, output_dir / "expert_trajectory.pt")

    print(f"[SUCCESS] Generated shared-edge cylinder pair: {output_dir}")
    print(f"          modules=2, total_extent_u={extent_u:.3f} m, extent_v={args.extent_v:.3f} m")
    print(f"          shared_owner={args.shared_owner}, seam=internal u=0")
    print("          diagnostic_only=True; do not use this course for BC/PPO training.")
    print(f"          steps={waypoint_data['total_steps']}, spray_on={int(waypoint_data['spray_mask'].sum())}")
    print(f"          effective_margin={waypoint_data['effective_margin']:.4f} m")
    print("[NEXT] Convert the OBJ to USD before launching Isaac Lab.")


if __name__ == "__main__":
    main()
