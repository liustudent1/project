"""Generate the first low-curvature cylindrical painting course.

The accessible surface is a convex cylinder patch with its axis along local X.
Waypoints are sampled uniformly in axial distance and arc length, so Cartesian
speed and normal rotation remain meaningful training signals.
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


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a low-curvature cylindrical surface course.")
    parser.add_argument("--output", default="curved_surfaces/cylinder_r4_low")
    parser.add_argument("--radius", type=float, default=4.0)
    parser.add_argument("--extent_u", type=float, default=1.8, help="Cylinder-axis length in metres.")
    parser.add_argument("--extent_v", type=float, default=1.4, help="Arc-length width in metres.")
    parser.add_argument("--apex_z", type=float, default=0.09)
    parser.add_argument("--center_tilt_deg", type=float, default=12.0,
                        help="Baseline outward-normal tilt that avoids the 5-DOF vertical yaw singularity.")
    parser.add_argument("--thickness", type=float, default=0.05)
    parser.add_argument("--rows", type=int, default=14)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--margin_mode", choices=("fixed", "footprint"), default="fixed",
                        help="Use fixed --margin, or place path centers one spray footprint from panel edges.")
    parser.add_argument("--spray_cone_half_angle_deg", type=float, default=12.0,
                        help="Nominal cone half angle used when --margin_mode=footprint.")
    parser.add_argument("--footprint_margin_clearance", type=float, default=0.004,
                        help="Extra centre-to-edge clearance when --margin_mode=footprint.")
    parser.add_argument("--u_min_clearance", type=float, default=None,
                        help="Override centre-to-u_min edge clearance in metres. Defaults to the effective margin.")
    parser.add_argument("--u_max_clearance", type=float, default=None,
                        help="Override centre-to-u_max edge clearance in metres. Defaults to the effective margin.")
    parser.add_argument("--v_min_clearance", type=float, default=None,
                        help="Override centre-to-v_min edge clearance in metres. Defaults to the effective margin.")
    parser.add_argument("--v_max_clearance", type=float, default=None,
                        help="Override centre-to-v_max edge clearance in metres. Defaults to the effective margin.")
    parser.add_argument("--standoff", type=float, default=0.35)
    parser.add_argument("--total_steps", type=int, default=3000)
    parser.add_argument("--target_spray_speed", type=float, default=None,
                        help="If set, derive per-row line steps from this spray-on TCP speed instead of stretching to total_steps.")
    parser.add_argument("--line_profile", choices=("uniform", "smoothstep_edge_slow"), default="uniform",
                        help="Per-row scan timing. smoothstep_edge_slow slows near row endpoints without adding repeat passes.")
    parser.add_argument("--entry_hold_steps", type=int, default=40)
    parser.add_argument("--turn_steps", type=int, default=14)
    parser.add_argument("--turn_spray_mode", choices=("off", "edge_on", "edge_pulse"), default="off",
                        help="Row-to-row spray mode. edge_pulse sprays only the middle of each side-edge turn.")
    parser.add_argument("--turn_spray_fraction", type=float, default=0.5,
                        help="Fraction of centered turn steps sprayed when --turn_spray_mode=edge_pulse.")
    parser.add_argument("--edge_pass_repeats", type=int, default=0,
                        help="Optional extra spray-on passes along selected boundary scan lines.")
    parser.add_argument("--edge_pass_axes", choices=("v", "u", "both"), default="v",
                        help="Boundary pass direction: v=top/bottom rows, u=left/right sides, both=all four sides.")
    parser.add_argument("--edge_pass_sides", type=str, default="auto",
                        help="Comma-separated sides to compensate: left,right,top,bottom,none. 'auto' follows --edge_pass_axes.")
    parser.add_argument("--edge_pass_speed_scale", type=float, default=1.0,
                        help="TCP speed multiplier for edge compensation passes.")
    parser.add_argument("--edge_transfer_steps", type=int, default=40,
                        help="Spray-off transfer steps between opposite edge passes.")
    parser.add_argument("--terminal_off_steps", type=int, default=80)
    parser.add_argument("--mesh_u_segments", type=int, default=24)
    parser.add_argument("--mesh_v_segments", type=int, default=48)
    return parser.parse_args()


def surface_pose(u: torch.Tensor, v: torch.Tensor, radius: float, apex_z: float, center_tilt_rad: float):
    theta = center_tilt_rad + v / radius
    axis_y = -radius * math.sin(center_tilt_rad)
    axis_z = apex_z - radius * math.cos(center_tilt_rad)
    surface = torch.stack(
        [u, axis_y + radius * torch.sin(theta), axis_z + radius * torch.cos(theta)],
        dim=-1,
    )
    outward = torch.stack(
        [torch.zeros_like(theta), torch.sin(theta), torch.cos(theta)],
        dim=-1,
    )
    spray_normal = -outward
    return surface, spray_normal, outward


def parse_edge_pass_sides(sides_text: str, axes: str) -> set[str]:
    if sides_text == "auto":
        if axes == "u":
            return {"left", "right"}
        if axes == "v":
            return {"top", "bottom"}
        return {"left", "right", "top", "bottom"}
    aliases = {
        "left": "left",
        "u_min": "left",
        "umin": "left",
        "right": "right",
        "u_max": "right",
        "umax": "right",
        "bottom": "bottom",
        "v_min": "bottom",
        "vmin": "bottom",
        "top": "top",
        "v_max": "top",
        "vmax": "top",
        "none": "none",
    }
    result = set()
    for item in sides_text.split(","):
        key = item.strip().lower()
        if not key:
            continue
        if key not in aliases:
            raise ValueError(
                "--edge_pass_sides must contain only left,right,top,bottom or auto; "
                f"got {item!r}."
            )
        mapped = aliases[key]
        if mapped != "none":
            result.add(mapped)
    return result


def build_course(args):
    if args.rows < 2:
        raise ValueError("--rows must be at least 2")
    if not 0.0 <= args.turn_spray_fraction <= 1.0:
        raise ValueError("--turn_spray_fraction must be in [0, 1].")
    if args.edge_pass_repeats < 0:
        raise ValueError("--edge_pass_repeats must be non-negative.")
    if args.edge_pass_speed_scale <= 0.0:
        raise ValueError("--edge_pass_speed_scale must be positive.")
    if args.edge_transfer_steps < 2:
        raise ValueError("--edge_transfer_steps must be at least 2.")
    if args.radius <= args.extent_v:
        raise ValueError("Cylinder radius must be larger than the arc-width course.")
    footprint_radius = args.standoff * math.tan(math.radians(args.spray_cone_half_angle_deg))
    effective_margin = float(args.margin)
    if args.margin_mode == "footprint":
        if args.spray_cone_half_angle_deg <= 0.0:
            raise ValueError("--spray_cone_half_angle_deg must be positive when --margin_mode=footprint.")
        if args.footprint_margin_clearance < 0.0:
            raise ValueError("--footprint_margin_clearance must be non-negative.")
        effective_margin = footprint_radius + float(args.footprint_margin_clearance)
    def side_clearance(value: float | None) -> float:
        result = effective_margin if value is None else float(value)
        if result < 0.0:
            raise ValueError("Side clearances must be non-negative.")
        return result

    u_min_clearance = side_clearance(args.u_min_clearance)
    u_max_clearance = side_clearance(args.u_max_clearance)
    v_min_clearance = side_clearance(args.v_min_clearance)
    v_max_clearance = side_clearance(args.v_max_clearance)
    if u_min_clearance + u_max_clearance >= args.extent_u:
        raise ValueError("U side clearances leave no paintable surface.")
    if v_min_clearance + v_max_clearance >= args.extent_v:
        raise ValueError("V side clearances leave no paintable surface.")

    turns_total = (args.rows - 1) * args.turn_steps
    line_length = args.extent_u - u_min_clearance - u_max_clearance
    side_length = args.extent_v - v_min_clearance - v_max_clearance
    if args.target_spray_speed is not None:
        if args.target_spray_speed <= 0.0:
            raise ValueError("--target_spray_speed must be positive.")
        base_line_steps = max(8, int(round(line_length / (args.target_spray_speed * 0.02))))
        line_steps_per_row = [base_line_steps for _ in range(args.rows)]
        edge_line_steps = max(
            8,
            int(round(line_length / (args.target_spray_speed * args.edge_pass_speed_scale * 0.02))),
        )
        side_edge_steps = max(
            8,
            int(round(side_length / (args.target_spray_speed * args.edge_pass_speed_scale * 0.02))),
        )
        expected_steps = args.entry_hold_steps + args.terminal_off_steps + turns_total + sum(line_steps_per_row)
    else:
        available = args.total_steps - args.entry_hold_steps - args.terminal_off_steps - turns_total
        if available < args.rows * 8:
            raise ValueError("--total_steps is too small for the requested rows and hold phases.")
        base_line_steps, remainder = divmod(available, args.rows)
        line_steps_per_row = [base_line_steps + (1 if row < remainder else 0) for row in range(args.rows)]
        edge_line_steps = max(8, int(round(base_line_steps / args.edge_pass_speed_scale)))
        side_edge_steps = max(8, int(round(edge_line_steps * side_length / line_length)))
        expected_steps = args.total_steps

    u_min = -0.5 * args.extent_u + u_min_clearance
    u_max = 0.5 * args.extent_u - u_max_clearance
    v_rows = torch.linspace(-0.5 * args.extent_v + v_min_clearance, 0.5 * args.extent_v - v_max_clearance, args.rows)
    world_offset = torch.tensor(DEFAULT_DYNAMIC_WORKPIECE_POS, dtype=torch.float32)

    positions = []
    normals = []
    surface_points = []
    spray_mask = []
    boundary_distance = []

    def append_segment(u_values, v_values, spray_on):
        surf_local, normal, outward = surface_pose(
            u_values, v_values, args.radius, args.apex_z, math.radians(args.center_tilt_deg)
        )
        surf_world = surf_local + world_offset
        nozzle_world = surf_world + outward * args.standoff
        positions.append(nozzle_world)
        normals.append(normal)
        surface_points.append(surf_world)
        if torch.is_tensor(spray_on):
            if spray_on.ndim != 1 or spray_on.numel() != u_values.numel():
                raise ValueError("Per-step spray mask must match the segment length.")
            spray_mask.append(spray_on.to(dtype=torch.bool).clone())
        else:
            spray_mask.append(torch.full((u_values.numel(),), bool(spray_on), dtype=torch.bool))
        boundary_distance.append(
            torch.minimum(0.5 * args.extent_u - torch.abs(u_values), 0.5 * args.extent_v - torch.abs(v_values))
        )

    def scan_values(start: float, end: float, steps: int) -> torch.Tensor:
        base = torch.linspace(0.0, 1.0, steps)
        if args.line_profile == "smoothstep_edge_slow":
            base = base * base * (3.0 - 2.0 * base)
        return start + (end - start) * base

    first_u = torch.full((args.entry_hold_steps,), u_min)
    first_v = torch.full((args.entry_hold_steps,), float(v_rows[0]))
    append_segment(first_u, first_v, False)

    for row in range(args.rows):
        line_steps = line_steps_per_row[row]
        start_u, end_u = (u_min, u_max) if row % 2 == 0 else (u_max, u_min)
        append_segment(
            scan_values(start_u, end_u, line_steps),
            torch.full((line_steps,), float(v_rows[row])),
            True,
        )
        if row + 1 < args.rows:
            if args.turn_spray_mode == "edge_on":
                turn_spray = True
            elif args.turn_spray_mode == "edge_pulse":
                turn_spray = torch.zeros(args.turn_steps, dtype=torch.bool)
                spray_steps = int(round(args.turn_steps * args.turn_spray_fraction))
                if spray_steps > 0:
                    spray_steps = min(args.turn_steps, spray_steps)
                    spray_start = (args.turn_steps - spray_steps) // 2
                    turn_spray[spray_start:spray_start + spray_steps] = True
            else:
                turn_spray = False
            append_segment(
                torch.full((args.turn_steps,), end_u),
                torch.linspace(float(v_rows[row]), float(v_rows[row + 1]), args.turn_steps),
                turn_spray,
            )

    bottom_v = float(v_rows[0])
    top_v = float(v_rows[-1])
    current_u = float(end_u)
    current_v = top_v
    edge_pass_sides = parse_edge_pass_sides(args.edge_pass_sides, args.edge_pass_axes)

    def append_edge_transfer(target_u, target_v):
        nonlocal current_u, current_v
        if abs(current_u - float(target_u)) < 1e-6 and abs(current_v - float(target_v)) < 1e-6:
            return
        append_segment(
            torch.linspace(current_u, float(target_u), args.edge_transfer_steps),
            torch.linspace(current_v, float(target_v), args.edge_transfer_steps),
            False,
        )
        current_u = float(target_u)
        current_v = float(target_v)

    def append_v_edge_line(v_value):
        nonlocal current_u, current_v
        append_edge_transfer(current_u, v_value)
        next_u = u_min if current_u > 0.0 else u_max
        append_segment(
            torch.linspace(current_u, next_u, edge_line_steps),
            torch.full((edge_line_steps,), float(v_value)),
            True,
        )
        current_u = float(next_u)
        current_v = float(v_value)

    def append_u_edge_line(u_value):
        nonlocal current_u, current_v
        append_edge_transfer(u_value, current_v)
        next_v = bottom_v if current_v > 0.0 else top_v
        append_segment(
            torch.full((side_edge_steps,), float(u_value)),
            torch.linspace(current_v, next_v, side_edge_steps),
            True,
        )
        current_u = float(u_value)
        current_v = float(next_v)

    for _ in range(args.edge_pass_repeats):
        if "top" in edge_pass_sides:
            append_v_edge_line(top_v)
        if "bottom" in edge_pass_sides:
            append_v_edge_line(bottom_v)
        if "left" in edge_pass_sides:
            append_u_edge_line(u_min)
        if "right" in edge_pass_sides:
            append_u_edge_line(u_max)

    final_u = torch.full((args.terminal_off_steps,), current_u)
    final_v = torch.full((args.terminal_off_steps,), current_v)
    append_segment(final_u, final_v, False)

    positions = torch.cat(positions, dim=0)
    normals = torch.cat(normals, dim=0)
    surface_points = torch.cat(surface_points, dim=0)
    spray_mask = torch.cat(spray_mask, dim=0)
    boundary_distance = torch.cat(boundary_distance, dim=0)
    total_steps = positions.shape[0]
    if args.edge_pass_repeats == 0 and total_steps != expected_steps:
        raise RuntimeError(f"Generated {total_steps} steps, expected {expected_steps}.")

    target_speed = torch.zeros(total_steps, dtype=torch.float32)
    target_speed[1:] = torch.linalg.norm(positions[1:] - positions[:-1], dim=1) / 0.02
    target_speed[~spray_mask] = 0.0
    principal_curvatures = torch.zeros((total_steps, 2), dtype=torch.float32)
    principal_curvatures[:, 1] = 1.0 / args.radius
    region_type = torch.ones(total_steps, dtype=torch.long)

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
        "standoff": float(args.standoff),
        "space": "env",
        "surface_mode": "cylinder",
        "radius": float(args.radius),
        "rows": int(args.rows),
        "total_steps": int(total_steps),
        "target_spray_speed": float(args.target_spray_speed) if args.target_spray_speed is not None else None,
        "line_profile": args.line_profile,
        "turn_spray_mode": args.turn_spray_mode,
        "turn_spray_fraction": float(args.turn_spray_fraction),
        "row_spacing_arc": float((args.extent_v - v_min_clearance - v_max_clearance) / (args.rows - 1)),
        "margin": float(args.margin),
        "effective_margin": float(effective_margin),
        "u_min_clearance": float(u_min_clearance),
        "u_max_clearance": float(u_max_clearance),
        "v_min_clearance": float(v_min_clearance),
        "v_max_clearance": float(v_max_clearance),
        "margin_mode": args.margin_mode,
        "contain_spray_footprint": args.margin_mode == "footprint",
        "spray_cone_half_angle_deg": float(args.spray_cone_half_angle_deg),
        "footprint_radius": float(footprint_radius),
        "footprint_margin_clearance": float(args.footprint_margin_clearance),
        "edge_pass_repeats": int(args.edge_pass_repeats),
        "edge_pass_axes": args.edge_pass_axes,
        "edge_pass_sides": sorted(edge_pass_sides),
        "edge_pass_speed_scale": float(args.edge_pass_speed_scale),
        "edge_transfer_steps": int(args.edge_transfer_steps),
        "entry_hold_steps": int(args.entry_hold_steps),
        "terminal_off_hold_steps": int(args.terminal_off_steps),
        "source": "generate_curved_surface_course.py",
    }, joints


def mesh_vertices_faces(args):
    us = [(-0.5 + i / args.mesh_u_segments) * args.extent_u for i in range(args.mesh_u_segments + 1)]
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


def write_obj(path, vertices, faces):
    with path.open("w", newline="\n") as stream:
        stream.write("# Low-curvature cylindrical painting patch\n")
        for x, y, z in vertices:
            stream.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for face in faces:
            stream.write("f " + " ".join(str(index + 1) for index in face) + "\n")


def write_converter_config(path, obj_path, output_dir):
    text = f"""asset_path: {obj_path}
usd_dir: {output_dir}
usd_file_name: block_local.usd
force_usd_conversion: true
make_instanceable: false
mass_props: null
rigid_props:
  rigid_body_enabled: null
  kinematic_enabled: true
  disable_gravity: true
  max_depenetration_velocity: 1.0
collision_props:
  collision_enabled: null
mesh_collision_props: null
translation: !!python/tuple [0.0, 0.0, 0.0]
rotation: !!python/tuple [1.0, 0.0, 0.0, 0.0]
scale: !!python/tuple [1.0, 1.0, 1.0]
"""
    path.write_text(text, encoding="utf-8")


def update_global_meta(parent: Path, sub_dir: str):
    meta_path = parent / "global_meta.json"
    if meta_path.exists():
        try:
            global_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            global_meta = {}
    else:
        global_meta = {}

    global_meta.setdefault("part_name", parent.name)
    global_meta.setdefault("description", "Low-curvature parametric surface curriculum.")
    existing = global_meta.get("sub_blocks", [])
    filtered = [entry for entry in existing if entry.get("sub_dir") != sub_dir]
    filtered.append({"sub_dir": sub_dir, "type": "low_curvature_cylinder"})
    global_meta["sub_blocks"] = filtered
    meta_path.write_text(json.dumps(global_meta, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    output_dir = PROJECT_ROOT / "data" / "blocks" / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    vertices, faces = mesh_vertices_faces(args)
    obj_path = output_dir / "block_local.obj"
    write_obj(obj_path, vertices, faces)

    mins = [min(vertex[i] for vertex in vertices) for i in range(3)]
    maxs = [max(vertex[i] for vertex in vertices) for i in range(3)]
    bbox_center = [(mins[i] + maxs[i]) * 0.5 for i in range(3)]
    bbox_size = [maxs[i] - mins[i] for i in range(3)]
    half_angle = 0.5 * args.extent_v / args.radius
    center_tilt = math.radians(args.center_tilt_deg)
    outward_center = [0.0, math.sin(center_tilt), math.cos(center_tilt)]
    spray_center = [-value for value in outward_center]
    tangent_v = [0.0, math.cos(center_tilt), -math.sin(center_tilt)]
    block_info = {
        "schema_version": 3,
        "sub_name": Path(args.output).name,
        "surface_mode": "cylinder",
        "surface_center": [0.0, 0.0, args.apex_z],
        "surface_normal": spray_center,
        "surface_outward_normal": outward_center,
        "tangent_u": [1.0, 0.0, 0.0],
        "tangent_v": tangent_v,
        "extent_u": args.extent_u,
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
        "bounding_box": {"min": mins, "max": maxs, "center": bbox_center, "size": bbox_size},
        "coordinate_frame": {
            "u": "cylinder axis distance",
            "v": "signed arc length from patch apex",
            "surface_normal": "desired inward spray direction",
        },
        "paint_model": {"type": "cylinder_parametric_circular_footprint"},
        "course": {
            "region_type": "low_curvature",
            "principal_curvatures": [0.0, 1.0 / args.radius],
            "center_tilt_deg": args.center_tilt_deg,
            "margin_mode": args.margin_mode,
            "spray_cone_half_angle_deg": args.spray_cone_half_angle_deg,
            "line_profile": args.line_profile,
            "turn_spray_mode": args.turn_spray_mode,
            "turn_spray_fraction": args.turn_spray_fraction,
            "edge_pass_repeats": args.edge_pass_repeats,
            "edge_pass_axes": args.edge_pass_axes,
            "edge_pass_sides": args.edge_pass_sides,
            "u_min_clearance": args.u_min_clearance,
            "u_max_clearance": args.u_max_clearance,
            "v_min_clearance": args.v_min_clearance,
            "v_max_clearance": args.v_max_clearance,
        },
    }
    (output_dir / "block_info.json").write_text(json.dumps(block_info, indent=2), encoding="utf-8")
    write_converter_config(output_dir / "config.yaml", obj_path, output_dir)

    waypoint_data, joints = build_course(args)
    torch.save(waypoint_data, output_dir / "optimized_aco_waypoints.pt")
    torch.save(joints, output_dir / "expert_trajectory.pt")

    update_global_meta(output_dir.parent, output_dir.name)
    print(f"[SUCCESS] Generated course: {output_dir}")
    print(f"          radius={args.radius:.3f} m, curvature={1.0 / args.radius:.4f} 1/m")
    print(f"          steps={waypoint_data['positions'].shape[0]}, rows={args.rows}, spray_on={int(waypoint_data['spray_mask'].sum())}")
    print(
        f"          margin={args.margin:.4f} m, effective_margin={waypoint_data['effective_margin']:.4f} m, "
        f"footprint_radius≈{waypoint_data['footprint_radius']:.4f} m"
    )
    print(
        "          side_clearance u-/u+/v-/v+="
        f"{waypoint_data['u_min_clearance']:.4f}/"
        f"{waypoint_data['u_max_clearance']:.4f}/"
        f"{waypoint_data['v_min_clearance']:.4f}/"
        f"{waypoint_data['v_max_clearance']:.4f} m"
    )
    print(
        f"          normal tilt={args.center_tilt_deg - math.degrees(half_angle):.2f}"
        f"..{args.center_tilt_deg + math.degrees(half_angle):.2f} deg"
    )
    print(f"          target spray speed mean={waypoint_data['target_speed'][waypoint_data['spray_mask']].mean():.3f} m/s")
    print("[NEXT] Convert the OBJ to USD before launching Isaac Lab.")


if __name__ == "__main__":
    main()
