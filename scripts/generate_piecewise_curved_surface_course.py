"""Generate a continuous panel with two genuinely different curvatures.

The panel is extruded along local ``u``. Its ``v`` cross-section consists of
two circular arcs that meet with continuous position and tangent at ``v=0``.
This creates a real curvature transition without introducing an artificial
gap or splitting one constant-curvature panel into fake modules.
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
from scripts import generate_curved_surface_course as cylinder_generator


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a continuous two-curvature cylindrical panel.")
    parser.add_argument("--output", default="curved_surfaces/cylinder_r3_r4_rows13_transition_v1")
    parser.add_argument("--radius_v_min", type=float, default=3.0)
    parser.add_argument("--radius_v_max", type=float, default=4.0)
    parser.add_argument("--extent_u", type=float, default=1.8)
    parser.add_argument("--extent_v", type=float, default=1.4)
    parser.add_argument("--apex_z", type=float, default=0.09)
    parser.add_argument("--center_tilt_deg", type=float, default=12.0)
    parser.add_argument("--thickness", type=float, default=0.05)
    parser.add_argument("--rows", type=int, default=13)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--margin_mode", choices=("fixed", "footprint"), default="footprint")
    parser.add_argument("--spray_cone_half_angle_deg", type=float, default=12.0)
    parser.add_argument("--footprint_margin_clearance", type=float, default=0.001)
    parser.add_argument("--u_min_clearance", type=float, default=None)
    parser.add_argument("--u_max_clearance", type=float, default=None)
    parser.add_argument("--v_min_clearance", type=float, default=None)
    parser.add_argument("--v_max_clearance", type=float, default=None)
    parser.add_argument("--standoff", type=float, default=0.35)
    parser.add_argument("--total_steps", type=int, default=2835)
    parser.add_argument("--target_spray_speed", type=float, default=0.4236)
    parser.add_argument("--line_profile", choices=("uniform", "smoothstep_edge_slow"), default="uniform")
    parser.add_argument("--entry_hold_steps", type=int, default=40)
    parser.add_argument("--turn_steps", type=int, default=14)
    parser.add_argument("--turn_spray_mode", choices=("off", "edge_on", "edge_pulse"), default="edge_pulse")
    parser.add_argument("--turn_spray_fraction", type=float, default=0.75)
    parser.add_argument("--terminal_off_steps", type=int, default=80)
    parser.add_argument("--mesh_u_segments", type=int, default=24)
    parser.add_argument("--mesh_v_segments", type=int, default=48)
    return parser.parse_args()


def _template_args(args):
    """Build the namespace expected by the proven single-cylinder course builder."""
    values = vars(args).copy()
    values.update(
        {
            "radius": float(args.radius_v_min),
            "edge_pass_repeats": 0,
            "edge_pass_axes": "v",
            "edge_pass_sides": "none",
            "edge_pass_speed_scale": 1.0,
            "edge_transfer_steps": 40,
        }
    )
    return argparse.Namespace(**values)


def _radius_for_v(v, args):
    return torch.where(
        v <= 0.0,
        torch.full_like(v, float(args.radius_v_min)),
        torch.full_like(v, float(args.radius_v_max)),
    )


def surface_pose(u, v, args, radial_offset=0.0):
    radius = _radius_for_v(v, args)
    center_tilt = math.radians(args.center_tilt_deg)
    theta = center_tilt + v / radius
    axis_y = -radius * math.sin(center_tilt)
    axis_z = args.apex_z - radius * math.cos(center_tilt)
    shell_radius = radius + radial_offset
    surface = torch.stack(
        [u, axis_y + shell_radius * torch.sin(theta), axis_z + shell_radius * torch.cos(theta)],
        dim=-1,
    )
    outward = torch.stack(
        [torch.zeros_like(theta), torch.sin(theta), torch.cos(theta)],
        dim=-1,
    )
    return surface, -outward, outward


def _recover_template_uv(template, radius, apex_z, center_tilt_deg):
    world_offset = torch.tensor(DEFAULT_DYNAMIC_WORKPIECE_POS, dtype=torch.float32)
    local = template["surface_points"] - world_offset
    center_tilt = math.radians(center_tilt_deg)
    axis_y = -radius * math.sin(center_tilt)
    axis_z = apex_z - radius * math.cos(center_tilt)
    theta = torch.atan2(local[:, 1] - axis_y, local[:, 2] - axis_z)
    return local[:, 0], radius * (theta - center_tilt)


def build_course(args):
    if args.radius_v_min <= args.extent_v or args.radius_v_max <= args.extent_v:
        raise ValueError("Each radius must be larger than the arc-width course.")
    if math.isclose(args.radius_v_min, args.radius_v_max, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("The two radii must differ; use generate_curved_surface_course.py for one curvature.")

    template, _ = cylinder_generator.build_course(_template_args(args))
    u, v = _recover_template_uv(
        template,
        float(args.radius_v_min),
        float(args.apex_z),
        float(args.center_tilt_deg),
    )
    local_surface, normals, outward = surface_pose(u, v, args)
    world_offset = torch.tensor(DEFAULT_DYNAMIC_WORKPIECE_POS, dtype=torch.float32)
    surface_points = local_surface + world_offset
    positions = surface_points + args.standoff * outward

    target_speed = torch.zeros(positions.shape[0], dtype=torch.float32)
    target_speed[1:] = torch.linalg.norm(positions[1:] - positions[:-1], dim=1) / 0.02
    target_speed[~template["spray_mask"]] = 0.0
    radius = _radius_for_v(v, args)
    principal_curvatures = torch.zeros((positions.shape[0], 2), dtype=torch.float32)
    principal_curvatures[:, 1] = 1.0 / radius
    module_id = (v > 0.0).to(dtype=torch.long)
    region_type = module_id + 1

    joints = surface_targets_to_joints(
        target_pos=positions,
        target_normal=normals,
        positions_are="nozzle",
        kin=DEFAULT_KINEMATICS,
    )
    warnings = limit_report(joints)
    if warnings:
        raise RuntimeError("Generated course violates joint limits:\n  " + "\n  ".join(warnings))

    course = dict(template)
    course.update(
        {
            "positions": positions,
            "normals": normals,
            "surface_points": surface_points,
            "principal_curvatures": principal_curvatures,
            "target_speed": target_speed,
            "region_type": region_type,
            "module_id": module_id,
            "surface_mode": "piecewise_cylinder",
            "radius_v_min": float(args.radius_v_min),
            "radius_v_max": float(args.radius_v_max),
            "curvature_transition_v": 0.0,
            "source": "generate_piecewise_curved_surface_course.py",
        }
    )
    course.pop("radius", None)
    return course, joints


def mesh_vertices_faces(args):
    us = torch.linspace(-0.5 * args.extent_u, 0.5 * args.extent_u, args.mesh_u_segments + 1)
    vs = torch.linspace(-0.5 * args.extent_v, 0.5 * args.extent_v, args.mesh_v_segments + 1)
    vertices = []
    for radial_offset in (0.0, -args.thickness):
        for u in us:
            for v in vs:
                point, _, _ = surface_pose(u.reshape(1), v.reshape(1), args, radial_offset=radial_offset)
                vertices.append(tuple(float(value) for value in point[0]))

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
        stream.write("# Continuous two-curvature cylindrical painting patch\n")
        for x, y, z in vertices:
            stream.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for face in faces:
            stream.write("f " + " ".join(str(index + 1) for index in face) + "\n")


def _branch_info(radius, v_min, v_max, args):
    center_tilt = math.radians(args.center_tilt_deg)
    return {
        "axis_point": [
            0.0,
            -radius * math.sin(center_tilt),
            args.apex_z - radius * math.cos(center_tilt),
        ],
        "axis": [1.0, 0.0, 0.0],
        "radius": radius,
        "v_min": v_min,
        "v_max": v_max,
        "reference_v": 0.0,
    }


def write_block_info(output_dir, vertices, args):
    mins = [min(vertex[i] for vertex in vertices) for i in range(3)]
    maxs = [max(vertex[i] for vertex in vertices) for i in range(3)]
    center_tilt = math.radians(args.center_tilt_deg)
    outward = [0.0, math.sin(center_tilt), math.cos(center_tilt)]
    tangent_v = [0.0, math.cos(center_tilt), -math.sin(center_tilt)]
    info = {
        "schema_version": 4,
        "sub_name": output_dir.name,
        "surface_mode": "piecewise_cylinder",
        "surface_center": [0.0, 0.0, args.apex_z],
        "surface_normal": [-value for value in outward],
        "surface_outward_normal": outward,
        "tangent_u": [1.0, 0.0, 0.0],
        "tangent_v": tangent_v,
        "extent_u": args.extent_u,
        "extent_v": args.extent_v,
        "piecewise_cylinders": [
            _branch_info(args.radius_v_min, -0.5 * args.extent_v, 0.0, args),
            _branch_info(args.radius_v_max, 0.0, 0.5 * args.extent_v, args),
        ],
        "internal_seams": [
            {
                "name": "curvature_transition_v0",
                "axis": "v",
                "coord": 0.0,
                "type": "curvature_transition",
                "physical_gap": False,
                "curvature_v_min": 1.0 / args.radius_v_min,
                "curvature_v_max": 1.0 / args.radius_v_max,
            }
        ],
        "bounding_box": {
            "min": mins,
            "max": maxs,
            "center": [(mins[i] + maxs[i]) * 0.5 for i in range(3)],
            "size": [maxs[i] - mins[i] for i in range(3)],
        },
        "coordinate_frame": {
            "u": "cylinder axis distance",
            "v": "continuous signed arc length through the curvature transition",
            "surface_normal": "desired inward spray direction",
        },
        "paint_model": {"type": "piecewise_cylinder_parametric_circular_footprint"},
        "course": {
            "region_type": "curvature_transition",
            "principal_curvatures": [0.0, [1.0 / args.radius_v_min, 1.0 / args.radius_v_max]],
            "partition_basis": "measured_curvature_change",
            "artificial_split": False,
            "center_tilt_deg": args.center_tilt_deg,
            "turn_spray_mode": args.turn_spray_mode,
            "turn_spray_fraction": args.turn_spray_fraction,
        },
    }
    (output_dir / "block_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def update_global_meta(parent, sub_dir):
    meta_path = parent / "global_meta.json"
    global_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    global_meta.setdefault("part_name", parent.name)
    global_meta.setdefault("description", "Parametric curved-surface curriculum.")
    existing = [entry for entry in global_meta.get("sub_blocks", []) if entry.get("sub_dir") != sub_dir]
    existing.append({"sub_dir": sub_dir, "type": "continuous_piecewise_cylinder"})
    global_meta["sub_blocks"] = existing
    meta_path.write_text(json.dumps(global_meta, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    output_dir = PROJECT_ROOT / "data" / "blocks" / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    vertices, faces = mesh_vertices_faces(args)
    obj_path = output_dir / "block_local.obj"
    write_obj(obj_path, vertices, faces)
    write_block_info(output_dir, vertices, args)
    cylinder_generator.write_converter_config(output_dir / "config.yaml", obj_path, output_dir)

    waypoint_data, joints = build_course(args)
    torch.save(waypoint_data, output_dir / "optimized_aco_waypoints.pt")
    torch.save(joints, output_dir / "expert_trajectory.pt")
    update_global_meta(output_dir.parent, output_dir.name)

    curvature = waypoint_data["principal_curvatures"][:, 1]
    print(f"[SUCCESS] Generated continuous curvature-transition course: {output_dir}")
    print(
        f"          radii v-/v+={args.radius_v_min:.3f}/{args.radius_v_max:.3f} m, "
        f"curvature={float(curvature.max()):.4f}..{float(curvature.min()):.4f} 1/m"
    )
    print(
        f"          steps={waypoint_data['positions'].shape[0]}, rows={args.rows}, "
        f"spray_on={int(waypoint_data['spray_mask'].sum())}, modules=2"
    )
    print("[NEXT] Convert block_local.obj to USD, then run assess_course_partition.py before replay.")


if __name__ == "__main__":
    main()
