"""Generate raster nozzle waypoints for a dynamic point-cloud block.

The script reads data/blocks/<block>/block_info.json, uses the canonical
surface metadata fields, and writes:

- optimized_aco_waypoints.pt: nozzle TCP positions and desired spray directions.
- expert_trajectory.pt: joint-space trajectory from the unified gantry model.
"""

import argparse
from datetime import datetime
import json
import math
import os
import shutil
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


from envs.gantry_kinematics import (
    DEFAULT_KINEMATICS,
    limit_report,
    joint_positions_to_nozzle_position,
    surface_targets_to_joints,
)
from envs.surface_metadata import DEFAULT_DYNAMIC_WORKPIECE_POS, surface_metadata_from_block_info


def parse_args():
    parser = argparse.ArgumentParser(description="Generate dynamic block raster waypoints.")
    parser.add_argument("--block", type=str, required=True, help="Block name, e.g. test_part/sub_00_flat.")
    parser.add_argument("--total_steps", type=int, default=1800, help="Number of output samples.")
    parser.add_argument("--standoff", type=float, default=0.35, help="Nozzle standoff distance.")
    parser.add_argument("--margin", type=float, default=0.15, help="Surface border margin in meters.")
    parser.add_argument("--rows", type=int, default=None, help="Raster rows. Default is derived from extent_v.")
    parser.add_argument(
        "--min_rows",
        type=int,
        default=2,
        help="Minimum raster rows when automatic planning is allowed to reduce row count.",
    )
    parser.add_argument("--row_spacing", type=float, default=0.10, help="Target spacing between raster rows in meters.")
    parser.add_argument(
        "--sweep_axis",
        choices=["metadata", "long_axis"],
        default="metadata",
        help="Raster sweep axis. long_axis sweeps along the larger panel extent and rows along the shorter extent.",
    )
    parser.add_argument(
        "--auto_row_spacing",
        action="store_true",
        help="Derive row spacing from spray cone footprint, standoff, and target overlap.",
    )
    parser.add_argument(
        "--target_overlap",
        type=float,
        default=0.28,
        help="Target overlap fraction between adjacent spray footprints when --auto_row_spacing is used.",
    )
    parser.add_argument(
        "--cone_half_angle_deg",
        type=float,
        default=12.0,
        help="Spray cone half angle used for automatic row-spacing estimates.",
    )
    parser.add_argument(
        "--contain_spray_footprint",
        action="store_true",
        help="Keep spray-on footprint inside the panel by reserving at least one spray radius from every edge.",
    )
    parser.add_argument(
        "--scan_mode",
        choices=["bidirectional", "unidirectional", "serpentine"],
        default="bidirectional",
        help="bidirectional sprays every in-panel raster row and turns the gun off only for outside-edge turnarounds.",
    )
    parser.add_argument("--overscan", type=float, default=0.08, help="Extra distance beyond the paint edge for turn-around moves.")
    parser.add_argument(
        "--spray_lead",
        type=float,
        default=0.0,
        help="Distance to keep the gun on before/after each paint row so the cone fully covers row starts and ends.",
    )
    parser.add_argument(
        "--spray_boundary_inset",
        type=float,
        default=0.0,
        help="Turn spray on/off this far inside row endpoints to avoid painting while slowing for turns or terminal holds.",
    )
    parser.add_argument(
        "--reverse_spray_lead_extra",
        type=float,
        default=0.0,
        help="Extra spray lead only for rows scanned from positive u to negative u.",
    )
    parser.add_argument(
        "--spray_time_scale",
        type=float,
        default=1.0,
        help="Relative time allocation for spray-on segments. Values below 1 move faster while spraying.",
    )
    parser.add_argument(
        "--max_path_length",
        type=float,
        default=0.0,
        help=(
            "Optional cap on generated surface path length in meters. "
            "When rows are automatic, row count is reduced until the path is under this cap."
        ),
    )
    parser.add_argument(
        "--final_exit",
        type=float,
        default=0.0,
        help="Optional gun-off exit distance after the final paint row, in meters.",
    )
    parser.add_argument(
        "--append_final_exit",
        action="store_true",
        help="Append final_exit as a gun-off segment after the last paint row instead of replacing sampled tail points.",
    )
    parser.add_argument(
        "--final_exit_steps",
        type=int,
        default=24,
        help="Number of final samples replaced by the gun-off final exit when --final_exit is positive.",
    )
    parser.add_argument(
        "--tail_spray_off_steps",
        type=int,
        default=0,
        help="Turn the gun off for the final N samples without changing the geometric path.",
    )
    parser.add_argument(
        "--terminal_off_hold_steps",
        type=int,
        default=0,
        help="Reserve final samples as a gun-off hold after completing the full raster path.",
    )
    parser.add_argument(
        "--entry_hold_steps",
        type=int,
        default=0,
        help="Optional initial gun-off settling samples before the raster starts.",
    )
    parser.add_argument(
        "--entry_home_steps",
        type=int,
        default=0,
        help="Optional initial gun-off joint-space approach from home joints to the raster start.",
    )
    parser.add_argument(
        "--tool_y_alignment",
        choices=["default", "sweep", "reverse_sweep"],
        default="default",
        help="For near-vertical spray normals, choose the free yaw so tool local +Y aligns with the raster sweep direction.",
    )
    parser.add_argument("--skip_limit_check", action="store_true", help="Do not warn about joint limits.")
    return parser.parse_args()


def normalize(vec: torch.Tensor) -> torch.Tensor:
    return vec / (torch.linalg.norm(vec) + 1e-8)


def raster_frame_from_meta(meta: dict, sweep_axis: str):
    """Return sweep axis, row axis, and extents for raster planning."""
    u_axis = normalize(torch.tensor(meta["tangent_u"], dtype=torch.float32))
    v_axis = normalize(torch.tensor(meta["tangent_v"], dtype=torch.float32))
    extent_u = float(meta["extent_u"])
    extent_v = float(meta["extent_v"])
    swapped = False
    if sweep_axis == "long_axis" and extent_v > extent_u:
        u_axis, v_axis = v_axis, u_axis
        extent_u, extent_v = extent_v, extent_u
        swapped = True
    return u_axis, v_axis, extent_u, extent_v, swapped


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
    return direction / (torch.linalg.norm(direction, dim=1, keepdim=True) + 1e-8)


def prepend_home_entry(
    raster_joints: torch.Tensor,
    raster_positions: torch.Tensor,
    raster_normals: torch.Tensor,
    raster_surface_points: torch.Tensor,
    raster_spray_mask: torch.Tensor,
    entry_home_steps: int,
    standoff: float,
):
    """Prepend a gun-off approach from zero joints to the first raster pose."""
    entry_steps = max(0, min(int(entry_home_steps), raster_joints.shape[0] - 2))
    if entry_steps <= 0:
        return raster_joints, raster_positions, raster_normals, raster_surface_points, raster_spray_mask

    start = torch.zeros_like(raster_joints[:1])
    end = raster_joints[:1]
    alpha = torch.linspace(0.0, 1.0, entry_steps, dtype=raster_joints.dtype).unsqueeze(1)
    entry_joints = start + alpha * (end - start)
    entry_positions = joint_positions_to_nozzle_position(entry_joints, DEFAULT_KINEMATICS)
    entry_normals = spray_direction_from_joints(entry_joints)
    entry_surface = entry_positions + entry_normals * float(standoff)
    entry_mask = torch.zeros(entry_steps, dtype=torch.bool)

    keep = raster_joints.shape[0] - entry_steps
    joints = torch.cat([entry_joints, raster_joints[:keep]], dim=0)
    positions = torch.cat([entry_positions, raster_positions[:keep]], dim=0)
    normals = torch.cat([entry_normals, raster_normals[:keep]], dim=0)
    surface_points = torch.cat([entry_surface, raster_surface_points[:keep]], dim=0)
    spray_mask = torch.cat([entry_mask, raster_spray_mask[:keep]], dim=0)
    return joints, positions, normals, surface_points, spray_mask


def replace_tail_with_final_exit(
    sampled_surface: torch.Tensor,
    sampled_spray: torch.Tensor,
    final_exit: float,
    final_exit_steps: int,
):
    """Replace only the tail with a gun-off exit, preserving earlier timing."""
    exit_steps = max(0, min(int(final_exit_steps), sampled_surface.shape[0] - 2))
    if final_exit <= 0.0 or exit_steps <= 0:
        return sampled_surface, sampled_spray

    on_idx = torch.nonzero(sampled_spray, as_tuple=False).flatten()
    if on_idx.numel() < 2:
        return sampled_surface, sampled_spray

    last_on = int(on_idx[-1].item())
    lookback = int(on_idx[max(0, on_idx.numel() - 20)].item())
    direction = sampled_surface[last_on] - sampled_surface[lookback]
    direction = direction / (torch.linalg.norm(direction) + 1e-8)

    tail_start = sampled_surface.shape[0] - exit_steps
    anchor = sampled_surface[tail_start - 1].clone()
    exit_end = anchor + direction * float(final_exit)
    alpha = torch.linspace(0.0, 1.0, exit_steps, dtype=sampled_surface.dtype).unsqueeze(1)

    sampled_surface = sampled_surface.clone()
    sampled_spray = sampled_spray.clone()
    sampled_surface[tail_start:] = anchor.unsqueeze(0) + alpha * (exit_end - anchor).unsqueeze(0)
    sampled_spray[tail_start:] = False
    return sampled_surface, sampled_spray


def turn_off_tail_spray(sampled_spray: torch.Tensor, tail_spray_off_steps: int):
    off_steps = max(0, min(int(tail_spray_off_steps), sampled_spray.shape[0] - 1))
    if off_steps <= 0:
        return sampled_spray
    sampled_spray = sampled_spray.clone()
    sampled_spray[-off_steps:] = False
    return sampled_spray


def backup_existing_outputs(block_dir: Path):
    """Archive the previous active expert files before overwriting them."""
    files = ["optimized_aco_waypoints.pt", "expert_trajectory.pt"]
    existing = [block_dir / name for name in files if (block_dir / name).exists()]
    if not existing:
        return None

    backup_dir = block_dir / "_waypoint_backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir.mkdir(parents=True, exist_ok=True)
    for path in existing:
        shutil.copy2(path, backup_dir / path.name)
    return backup_dir


def build_raster(
    meta: dict,
    total_steps: int,
    standoff: float,
    margin: float,
    rows: int | None,
    scan_mode: str,
    overscan: float,
    row_spacing: float,
    auto_row_spacing: bool,
    target_overlap: float,
    cone_half_angle_deg: float,
    contain_spray_footprint: bool,
    sweep_axis: str,
    spray_lead: float,
    spray_boundary_inset: float,
    reverse_spray_lead_extra: float,
    spray_time_scale: float,
    max_path_length: float,
    min_rows: int,
    final_exit: float,
    append_final_exit: bool,
    final_exit_steps: int,
    tail_spray_off_steps: int,
    terminal_off_hold_steps: int,
    entry_hold_steps: int,
):
    center = torch.tensor(meta["surface_center"], dtype=torch.float32)
    normal = normalize(torch.tensor(meta["surface_normal"], dtype=torch.float32))
    u_axis, v_axis, extent_u, extent_v, sweep_swapped = raster_frame_from_meta(meta, sweep_axis)

    footprint_radius = standoff * math.tan(math.radians(float(cone_half_angle_deg)))
    effective_margin = max(float(margin), float(footprint_radius)) if contain_spray_footprint else float(margin)
    usable_u = max(0.05, extent_u - 2.0 * effective_margin)
    usable_v = max(0.05, extent_v - 2.0 * effective_margin)
    rows_was_auto = rows is None
    if auto_row_spacing and rows is None:
        overlap = min(max(float(target_overlap), 0.0), 0.75)
        row_spacing = max(0.03, 2.0 * footprint_radius * (1.0 - overlap))
    if rows is None:
        rows = max(2, int(round(usable_v / max(0.03, row_spacing))) + 1)
    rows = max(2, int(rows))

    u_min, u_max = -usable_u / 2.0, usable_u / 2.0
    v_min, v_max = -usable_v / 2.0, usable_v / 2.0

    def build_control_path(row_count: int):
        row_v = torch.linspace(v_max, v_min, row_count)
        control_points = []
        segment_spray = []

        def add_point(u: float, v: float):
            point = center + u * u_axis + v * v_axis
            control_points.append(point)

        def add_segment(u0: float, v0: float, u1: float, v1: float, spray_on: bool):
            if not control_points:
                add_point(u0, v0)
            add_point(u1, v1)
            segment_spray.append(bool(spray_on))

        if scan_mode == "serpentine":
            current_u = None
            current_v = None
            for i, v in enumerate(row_v):
                start_u, end_u = (u_min, u_max) if i % 2 == 0 else (u_max, u_min)
                if current_u is not None:
                    add_segment(current_u, current_v, start_u, float(v), False)
                add_segment(start_u, float(v), end_u, float(v), True)
                current_u, current_v = end_u, float(v)
        elif scan_mode == "bidirectional":
            current_u = None
            current_v = None
            left_out = u_min - abs(overscan)
            right_out = u_max + abs(overscan)
            for i, v in enumerate(row_v):
                v = float(v)
                start_u, end_u = (u_min, u_max) if i % 2 == 0 else (u_max, u_min)
                row_lead = max(0.0, spray_lead)
                if end_u < start_u:
                    row_lead += max(0.0, reverse_spray_lead_extra)
                paint_lead = min(abs(overscan), row_lead)
                turn_u = right_out if end_u > start_u else left_out
                paint_start_u = start_u - paint_lead if end_u > start_u else start_u + paint_lead
                paint_end_u = end_u + paint_lead if end_u > start_u else end_u - paint_lead
                if contain_spray_footprint:
                    paint_start_u = min(max(paint_start_u, u_min), u_max)
                    paint_end_u = min(max(paint_end_u, u_min), u_max)
                inset = max(0.0, min(float(spray_boundary_inset), abs(end_u - start_u) * 0.45))
                if end_u > start_u:
                    paint_start_u = min(max(paint_start_u + inset, u_min), u_max)
                    paint_end_u = min(max(paint_end_u - inset, u_min), u_max)
                else:
                    paint_start_u = min(max(paint_start_u - inset, u_min), u_max)
                    paint_end_u = min(max(paint_end_u + inset, u_min), u_max)

                if current_u is None:
                    entry_u = left_out if start_u == u_min else right_out
                    add_segment(entry_u, v, paint_start_u, v, False)
                else:
                    add_segment(current_u, current_v, paint_start_u, v, False)

                add_segment(paint_start_u, v, paint_end_u, v, True)
                if i < len(row_v) - 1:
                    add_segment(paint_end_u, v, turn_u, v, False)
                    current_u, current_v = turn_u, v
                else:
                    current_u, current_v = paint_end_u, v
        else:
            current_u = None
            current_v = None
            left_out = u_min - abs(overscan)
            right_out = u_max + abs(overscan)
            paint_lead = min(abs(overscan), max(0.0, spray_lead))
            for i, v in enumerate(row_v):
                v = float(v)
                paint_start_u = u_min - paint_lead
                paint_end_u = u_max + paint_lead
                if contain_spray_footprint:
                    paint_start_u = u_min
                    paint_end_u = u_max
                inset = max(0.0, min(float(spray_boundary_inset), abs(u_max - u_min) * 0.45))
                paint_start_u = min(max(paint_start_u + inset, u_min), u_max)
                paint_end_u = min(max(paint_end_u - inset, u_min), u_max)
                if current_u is None:
                    add_segment(left_out, v, paint_start_u, v, False)
                else:
                    add_segment(current_u, current_v, left_out, v, False)
                    add_segment(left_out, v, paint_start_u, v, False)
                add_segment(paint_start_u, v, paint_end_u, v, True)
                if i < len(row_v) - 1:
                    add_segment(paint_end_u, v, right_out, v, False)
                    current_u, current_v = right_out, v
                else:
                    current_u, current_v = paint_end_u, v

        if append_final_exit and final_exit > 0.0 and len(control_points) >= 2:
            direction = control_points[-1] - control_points[-2]
            direction = direction / (torch.linalg.norm(direction) + 1e-8)
            control_points.append(control_points[-1] + direction * float(final_exit))
            segment_spray.append(False)

        points = torch.stack(control_points)
        spray = torch.tensor(segment_spray, dtype=torch.bool)
        path_len = torch.linalg.norm(points[1:] - points[:-1], dim=1).sum().item()
        return points, spray, path_len

    surface_points, segment_spray, total_len = build_control_path(rows)
    if rows_was_auto and max_path_length > 0.0 and total_len > max_path_length:
        lower_bound = max(2, int(min_rows))
        for candidate_rows in range(rows - 1, lower_bound - 1, -1):
            candidate_points, candidate_spray, candidate_len = build_control_path(candidate_rows)
            if candidate_len <= max_path_length or candidate_rows == lower_bound:
                rows = candidate_rows
                surface_points = candidate_points
                segment_spray = candidate_spray
                total_len = candidate_len
                break

    segments = surface_points[1:] - surface_points[:-1]
    seg_lens = torch.linalg.norm(segments, dim=1)
    cumulative = torch.cat([torch.zeros(1), torch.cumsum(seg_lens, dim=0)])
    if total_len < 1e-6:
        raise RuntimeError("Generated raster path length is zero.")

    time_scale = torch.where(
        segment_spray,
        torch.full_like(seg_lens, max(0.35, float(spray_time_scale))),
        torch.ones_like(seg_lens),
    )
    weighted_lens = seg_lens * time_scale
    weighted_cumulative = torch.cat([torch.zeros(1), torch.cumsum(weighted_lens, dim=0)])
    total_weighted_len = weighted_cumulative[-1].item()

    hold_steps = max(0, min(int(entry_hold_steps), total_steps - 2))
    terminal_hold_steps = max(0, min(int(terminal_off_hold_steps), total_steps - hold_steps - 2))
    path_steps = total_steps - hold_steps - terminal_hold_steps
    sample_dists = torch.linspace(0.0, total_weighted_len, path_steps)
    sampled_surface = torch.zeros(path_steps, 3, dtype=torch.float32)
    sampled_spray = torch.zeros(path_steps, dtype=torch.bool)
    seg_idx = 0
    for i, distance in enumerate(sample_dists):
        while seg_idx < len(weighted_lens) - 1 and distance > weighted_cumulative[seg_idx + 1]:
            seg_idx += 1
        local = distance - weighted_cumulative[seg_idx]
        alpha = torch.clamp(local / (weighted_lens[seg_idx] + 1e-8), 0.0, 1.0)
        sampled_surface[i] = (1.0 - alpha) * surface_points[seg_idx] + alpha * surface_points[seg_idx + 1]
        sampled_spray[i] = segment_spray[seg_idx]

    if hold_steps > 0:
        hold_surface = sampled_surface[:1].repeat(hold_steps, 1)
        hold_spray = torch.zeros(hold_steps, dtype=torch.bool)
        sampled_surface = torch.cat([hold_surface, sampled_surface], dim=0)
        sampled_spray = torch.cat([hold_spray, sampled_spray], dim=0)

    if terminal_hold_steps > 0:
        terminal_surface = sampled_surface[-1:].repeat(terminal_hold_steps, 1)
        terminal_spray = torch.zeros(terminal_hold_steps, dtype=torch.bool)
        sampled_surface = torch.cat([sampled_surface, terminal_surface], dim=0)
        sampled_spray = torch.cat([sampled_spray, terminal_spray], dim=0)

    if not append_final_exit:
        sampled_surface, sampled_spray = replace_tail_with_final_exit(
            sampled_surface,
            sampled_spray,
            final_exit=final_exit,
            final_exit_steps=final_exit_steps,
        )
    sampled_spray = turn_off_tail_spray(sampled_spray, tail_spray_off_steps)

    nozzle_positions = sampled_surface - normal.unsqueeze(0) * standoff
    normals = normal.unsqueeze(0).repeat(total_steps, 1)
    return (
        nozzle_positions,
        normals,
        sampled_surface,
        sampled_spray,
        rows,
        total_len,
        u_axis,
        v_axis,
        extent_u,
        extent_v,
        sweep_swapped,
        effective_margin,
    )


def main():
    args = parse_args()
    block_dir = PROJECT_ROOT / "data" / "blocks" / args.block
    info_path = block_dir / "block_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing block_info.json: {info_path}")

    with open(info_path) as f:
        info = json.load(f)
    meta = surface_metadata_from_block_info(info, workpiece_pos=DEFAULT_DYNAMIC_WORKPIECE_POS)
    (
        positions,
        normals,
        surface_points,
        spray_mask,
        rows,
        total_len,
        sweep_u_axis,
        sweep_v_axis,
        raster_extent_u,
        raster_extent_v,
        sweep_swapped,
        effective_margin,
    ) = build_raster(
        meta=meta,
        total_steps=args.total_steps,
        standoff=args.standoff,
        margin=args.margin,
        rows=args.rows,
        scan_mode=args.scan_mode,
        overscan=args.overscan,
        row_spacing=args.row_spacing,
        auto_row_spacing=args.auto_row_spacing,
        target_overlap=args.target_overlap,
        cone_half_angle_deg=args.cone_half_angle_deg,
        contain_spray_footprint=args.contain_spray_footprint,
        sweep_axis=args.sweep_axis,
        spray_lead=args.spray_lead,
        spray_boundary_inset=args.spray_boundary_inset,
        reverse_spray_lead_extra=args.reverse_spray_lead_extra,
        spray_time_scale=args.spray_time_scale,
        max_path_length=args.max_path_length,
        min_rows=args.min_rows,
        final_exit=args.final_exit,
        append_final_exit=args.append_final_exit,
        final_exit_steps=args.final_exit_steps,
        tail_spray_off_steps=args.tail_spray_off_steps,
        terminal_off_hold_steps=args.terminal_off_hold_steps,
        entry_hold_steps=args.entry_hold_steps,
    )

    joints = surface_targets_to_joints(
        target_pos=positions,
        target_normal=normals,
        positions_are="nozzle",
        kin=DEFAULT_KINEMATICS,
        preferred_tool_y=(
            (
                sweep_u_axis.to(dtype=positions.dtype, device=positions.device)
                * (-1.0 if args.tool_y_alignment == "reverse_sweep" else 1.0)
            ).unsqueeze(0).repeat(positions.shape[0], 1)
            if args.tool_y_alignment in ("sweep", "reverse_sweep")
            else None
        ),
    )

    joints, positions, normals, surface_points, spray_mask = prepend_home_entry(
        raster_joints=joints,
        raster_positions=positions,
        raster_normals=normals,
        raster_surface_points=surface_points,
        raster_spray_mask=spray_mask,
        entry_home_steps=args.entry_home_steps,
        standoff=args.standoff,
    )

    block_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = backup_existing_outputs(block_dir)
    if backup_dir is not None:
        print(f"[INFO] Previous active waypoint files backed up to: {backup_dir}")

    waypoint_path = block_dir / "optimized_aco_waypoints.pt"
    torch.save(
        {
            "positions": positions,
            "normals": normals,
            "surface_points": surface_points,
            "spray_mask": spray_mask,
            "standoff": float(args.standoff),
            "space": "env",
            "scan_mode": args.scan_mode,
            "margin": float(args.margin),
            "effective_margin": float(effective_margin),
            "overscan": float(args.overscan),
            "rows": int(rows),
            "row_spacing": float(args.row_spacing),
            "sweep_axis": args.sweep_axis,
            "sweep_swapped": bool(sweep_swapped),
            "raster_extent_u": float(raster_extent_u),
            "raster_extent_v": float(raster_extent_v),
            "raster_tangent_u": sweep_u_axis.cpu(),
            "raster_tangent_v": sweep_v_axis.cpu(),
            "auto_row_spacing": bool(args.auto_row_spacing),
            "target_overlap": float(args.target_overlap),
            "cone_half_angle_deg": float(args.cone_half_angle_deg),
            "contain_spray_footprint": bool(args.contain_spray_footprint),
            "spray_lead": float(args.spray_lead),
            "spray_boundary_inset": float(args.spray_boundary_inset),
            "reverse_spray_lead_extra": float(args.reverse_spray_lead_extra),
            "spray_time_scale": float(args.spray_time_scale),
            "max_path_length": float(args.max_path_length),
            "min_rows": int(args.min_rows),
            "final_exit": float(args.final_exit),
            "append_final_exit": bool(args.append_final_exit),
            "final_exit_steps": int(args.final_exit_steps),
            "tail_spray_off_steps": int(args.tail_spray_off_steps),
            "terminal_off_hold_steps": int(args.terminal_off_hold_steps),
            "entry_hold_steps": int(args.entry_hold_steps),
            "entry_home_steps": int(args.entry_home_steps),
            "source": str(info_path),
        },
        waypoint_path,
    )
    trajectory_path = block_dir / "expert_trajectory.pt"
    torch.save(joints, trajectory_path)

    print(f"[SUCCESS] Block waypoints saved: {waypoint_path}")
    print(f"[SUCCESS] Expert trajectory saved: {trajectory_path}")
    print(f"          rows={rows}, steps={positions.shape[0]}, path_length={total_len:.3f} m")
    if rows > 1:
        print(f"          row_spacing≈{(raster_extent_v - 2.0 * effective_margin) / (rows - 1):.3f} m")
    print(f"          scan_mode={args.scan_mode}, spray_on_steps={int(spray_mask.sum().item())}/{spray_mask.numel()}")
    print(
        f"          sweep_axis={args.sweep_axis}, sweep_swapped={sweep_swapped}, "
        f"raster_extent=({raster_extent_u:.3f}, {raster_extent_v:.3f})"
    )
    print(
        f"          margin={args.margin:.3f}, overscan={args.overscan:.3f}, "
        f"spray_lead={args.spray_lead:.3f}, spray_boundary_inset={args.spray_boundary_inset:.3f}"
    )
    if args.contain_spray_footprint:
        footprint_radius = args.standoff * math.tan(math.radians(args.cone_half_angle_deg))
        print(f"          contain_spray_footprint=True, footprint_radius≈{footprint_radius:.3f} m")
    print(
        f"          reverse_spray_lead_extra={args.reverse_spray_lead_extra:.3f}, "
        f"spray_time_scale={args.spray_time_scale:.3f}, max_path_length={args.max_path_length:.3f}, "
        f"final_exit={args.final_exit:.3f}, append_final_exit={args.append_final_exit}, "
        f"final_exit_steps={args.final_exit_steps}, tail_spray_off_steps={args.tail_spray_off_steps}"
    )
    print(
        f"          entry_hold_steps={args.entry_hold_steps}, "
        f"terminal_off_hold_steps={args.terminal_off_hold_steps}, entry_home_steps={args.entry_home_steps}"
    )
    print(f"          surface_center={meta['surface_center']}")
    print(f"          spray_direction={meta['surface_normal']}")
    print(f"          nozzle x=[{positions[:,0].min():.3f}, {positions[:,0].max():.3f}]")
    print(f"          nozzle y=[{positions[:,1].min():.3f}, {positions[:,1].max():.3f}]")
    print(f"          nozzle z=[{positions[:,2].min():.3f}, {positions[:,2].max():.3f}]")

    if not args.skip_limit_check:
        warnings = limit_report(joints)
        for warning in warnings:
            print(f"[WARN] {warning}")
        if warnings:
            print("[WARN] Files were written, but this block/path is partly outside current joint limits.")


if __name__ == "__main__":
    main()
