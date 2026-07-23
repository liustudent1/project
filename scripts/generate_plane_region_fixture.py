from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from envs.gantry_kinematics import JOINT_LIMITS, surface_targets_to_joints
from envs.region_autonomous.isaac_paint_state import (
    AutonomousIsaacPaintConfig,
    build_plane_surface_cells_from_metadata,
)
from envs.region_autonomous.surface_grid import RectangularSurfaceGrid
from planning.archive_schema import file_hash
from planning.region_task_archive import RegionTaskLoader, RegionTaskWriter


PART_ID = "plane_fixture_001"
REGION_ID = "region_001"
GRID_SHAPE = (40, 40)
GRID_SCHEMA_VERSION = 1
STABLE_PLANE_SURFACE: dict[str, object] = {
    "surface_center": [1.5, 1.975, 1.24],
    "surface_normal": [0.0, 1.0, 0.0],
    "tangent_u": [1.0, 0.0, 0.0],
    "tangent_v": [0.0, 0.0, -1.0],
    "extent_u": 1.8,
    "extent_v": 1.4,
    "surface_mode": "plane",
}
STANDOFF_M = 0.35
EDGE_CLEARANCE_M = 0.075
ENTRY_V_M = 0.30
EXIT_V_M = -0.20
SCAN_DIRECTION_LOCAL = (1.0, 0.0)


def build_plane_fixture(
    source_root: str | Path,
    output_root: str | Path,
    *,
    part_id: str = PART_ID,
    region_id: str = REGION_ID,
) -> Path:
    source_root = Path(source_root)
    output_root = Path(output_root)
    if source_root.exists():
        raise FileExistsError(
            f"refusing to overwrite existing fixture source: {source_root}"
        )
    source_root.mkdir(parents=True)
    mesh_path = source_root / "plane_fixture.obj"
    mesh_path.write_text(_plane_mesh_obj(), encoding="utf-8")
    mesh_hash = file_hash(mesh_path)

    paint_config = AutonomousIsaacPaintConfig(grid_resolution=GRID_SHAPE[0])
    surface_table, mapping = build_plane_surface_cells_from_metadata(
        STABLE_PLANE_SURFACE,
        mesh_hash=mesh_hash,
        config=paint_config,
    )
    _, _, grid = _online_plane_grid(mesh_hash, paint_config)
    part_arrays = _part_arrays(surface_table, grid)
    region_cells = _region_cells(grid)
    region_grid = _region_grid(grid)
    boundaries = _outer_boundary(grid)
    entry_exit = _entry_exit()
    task_conditions = {
        "target_thickness": paint_config.target,
        "h_min": paint_config.h_min,
        "h_max": paint_config.h_max,
        "exit_consecutive_steps": 3,
    }

    np.savez(source_root / "global_surface_cells.npz", **part_arrays)
    np.savez(source_root / "region_cells.npz", **region_cells)
    np.savez(source_root / "region_grid.npz", **region_grid)
    np.savez(source_root / "boundaries.npz", **boundaries)
    (source_root / "entry_exit.json").write_text(
        json.dumps(entry_exit, indent=2),
        encoding="utf-8",
    )
    build_spec = _build_spec(
        part_id=part_id,
        region_id=region_id,
        grid=grid,
        subdivision_config_hash=surface_table.subdivision_config_hash,
        task_conditions=task_conditions,
    )
    (source_root / "spec.json").write_text(
        json.dumps(build_spec, indent=2),
        encoding="utf-8",
    )

    writer = RegionTaskWriter(output_root)
    writer.write_part(
        part_id,
        mesh_file=mesh_path,
        surface_cells=part_arrays,
        coordinate_frame="robot_base",
        length_unit="m",
        surface_cell_schema_version=1,
        subdivision_config_hash=surface_table.subdivision_config_hash,
        region_ids=(),
        fixture_purpose="isaac_region_smoke",
        isaac_compatible=True,
    )
    writer.write_region(
        part_id,
        region_id,
        atom_ids=("stable_rectangular_board",),
        base_type="plane",
        modifiers=(),
        neighbor_region_ids=(),
        region_frame={
            "origin": STABLE_PLANE_SURFACE["surface_center"],
            "u": STABLE_PLANE_SURFACE["tangent_u"],
            "v": STABLE_PLANE_SURFACE["tangent_v"],
            "n": STABLE_PLANE_SURFACE["surface_normal"],
        },
        cells=region_cells,
        grid=region_grid,
        boundaries=boundaries,
        entry_exit=entry_exit,
        task_conditions=task_conditions,
        grid_spacing_u=grid.spacing_u,
        grid_spacing_v=grid.spacing_v,
        grid_schema_version=GRID_SCHEMA_VERSION,
    )
    validate_plane_fixture(output_root, part_id=part_id, region_id=region_id)
    return output_root / part_id


def validate_plane_fixture(
    output_root: str | Path,
    *,
    part_id: str = PART_ID,
    region_id: str = REGION_ID,
) -> dict[str, float]:
    loader = RegionTaskLoader(output_root)
    part = loader.load_part(part_id)
    region = loader.load_region(part_id, region_id)
    task = loader.build_episode_task(part_id, region_id)
    ids = np.asarray(part.surface_cells["global_cell_id"], dtype=np.int64)
    mapping = np.asarray(region.grid["global_cell_id_grid"], dtype=np.int64)
    valid = np.asarray(region.grid["valid_mask"], dtype=bool)
    target = np.asarray(region.grid["current_target_mask"], dtype=bool)
    neighbor = np.asarray(region.grid["neighbor_region_mask"], dtype=bool)
    seam = np.asarray(region.grid["artificial_seam_mask"], dtype=bool)
    forbidden = np.asarray(region.grid["hard_forbidden_mask"], dtype=bool)
    if len(ids) != 1600 or len(np.unique(ids)) != 1600:
        raise AssertionError("plane fixture must contain 1600 unique surface cells")
    if mapping.shape != GRID_SHAPE or not np.array_equal(
        np.sort(mapping[valid]), np.sort(ids)
    ):
        raise AssertionError("region grid mapping does not match the surface-cell table")
    if int(target.sum()) != 1600 or not np.all(valid):
        raise AssertionError("plane fixture target/valid masks must cover all 1600 cells")
    if np.any(target & neighbor) or np.any(target & forbidden):
        raise AssertionError("target mask overlaps neighbor or forbidden semantics")
    if np.any(neighbor) or np.any(seam) or np.any(forbidden):
        raise AssertionError("first plane fixture requires empty neighbor/seam/forbidden masks")
    if not np.all(np.asarray(region.grid["reachability_grid"]) == 1.0):
        raise AssertionError("plane fixture reachability must be one everywhere")
    dynamic_fields = {
        "current_thickness",
        "current_global_thickness",
        "delta_thickness",
        "residual_underpaint_mask",
        "forbidden_thickening_mask",
    }.intersection(region.grid)
    if dynamic_fields:
        raise AssertionError(f"region archive contains dynamic fields: {sorted(dynamic_fields)}")
    if np.any(task.current_thickness) or task.current_global_thickness is not None or task.repair:
        raise AssertionError("normal episode must start with zero thickness and repair=False")
    if len(region.entry_exit["entries"]) != 1 or len(region.entry_exit["exits"]) != 2:
        raise AssertionError("plane fixture requires one entry and two exits")
    required_pose_fields = {
        "spray_tcp_position",
        "spray_axis",
        "absolute_joint_state",
        "reachable",
        "position_tolerance_m",
        "direction_tolerance_deg",
        "continuous_steps",
    }
    for item in region.entry_exit["entries"] + region.entry_exit["exits"]:
        missing = required_pose_fields.difference(item)
        if missing:
            raise AssertionError(f"entry/exit pose is missing fields: {sorted(missing)}")

    online_table, _ = build_plane_surface_cells_from_metadata(
        STABLE_PLANE_SURFACE,
        mesh_hash=part.manifest["mesh_hash"],
        config=AutonomousIsaacPaintConfig(grid_resolution=GRID_SHAPE[0]),
    )
    archived_positions = np.asarray(part.surface_cells["cell_center"], dtype=np.float64)
    archived_normals = np.asarray(part.surface_cells["cell_normal"], dtype=np.float64)
    archived_area = np.asarray(part.surface_cells["cell_area"], dtype=np.float64)
    position_error = archived_positions - online_table.position_base
    position_norm = np.linalg.norm(position_error, axis=1)
    normal_dot = np.sum(archived_normals * online_table.normal_base, axis=1)
    normal_angle = np.rad2deg(np.arccos(np.clip(normal_dot, -1.0, 1.0)))
    metrics = {
        "cell_center_rmse": float(np.sqrt(np.mean(position_error**2))),
        "cell_center_max_error": float(position_norm.max(initial=0.0)),
        "cell_normal_max_angle_deg": float(normal_angle.max(initial=0.0)),
        "cell_area_sum_error": float(abs(archived_area.sum() - online_table.area.sum())),
    }
    if max(metrics.values()) > 1.0e-12:
        raise AssertionError(f"archive/online plane grid mismatch: {metrics}")
    return metrics


def _online_plane_grid(
    mesh_hash: str,
    config: AutonomousIsaacPaintConfig,
):
    table, mapping = build_plane_surface_cells_from_metadata(
        STABLE_PLANE_SURFACE,
        mesh_hash=mesh_hash,
        config=config,
    )
    from envs.region_autonomous.surface_grid import build_rectangular_surface_grid

    grid = build_rectangular_surface_grid(
        center=STABLE_PLANE_SURFACE["surface_center"],
        normal=STABLE_PLANE_SURFACE["surface_normal"],
        tangent_u=STABLE_PLANE_SURFACE["tangent_u"],
        tangent_v=STABLE_PLANE_SURFACE["tangent_v"],
        extent_u=float(STABLE_PLANE_SURFACE["extent_u"]),
        extent_v=float(STABLE_PLANE_SURFACE["extent_v"]),
        grid_shape=GRID_SHAPE,
        cell_centered=config.cell_centered,
    )
    return table, mapping, grid


def _part_arrays(table, grid: RectangularSurfaceGrid) -> dict[str, np.ndarray]:
    normalized_u = (grid.local_u + 0.5 * float(STABLE_PLANE_SURFACE["extent_u"])) / float(
        STABLE_PLANE_SURFACE["extent_u"]
    )
    normalized_v = (grid.local_v + 0.5 * float(STABLE_PLANE_SURFACE["extent_v"])) / float(
        STABLE_PLANE_SURFACE["extent_v"]
    )
    lower_triangle = normalized_v <= normalized_u
    face_id = np.where(lower_triangle, 0, 1).astype(np.int64)
    barycentric = np.empty((*grid.shape, 3), dtype=np.float64)
    barycentric[lower_triangle] = np.stack(
        (
            1.0 - normalized_u[lower_triangle],
            normalized_u[lower_triangle] - normalized_v[lower_triangle],
            normalized_v[lower_triangle],
        ),
        axis=1,
    )
    upper = ~lower_triangle
    barycentric[upper] = np.stack(
        (
            1.0 - normalized_v[upper],
            normalized_u[upper],
            normalized_v[upper] - normalized_u[upper],
        ),
        axis=1,
    )
    count = table.cell_count
    return {
        "global_cell_id": table.global_surface_cell_id.copy(),
        "cell_center": table.position_base.copy(),
        "cell_normal": table.normal_base.copy(),
        "cell_area": table.area.copy(),
        "mesh_face_id": face_id.reshape(-1),
        "barycentric_coordinate": barycentric.reshape(-1, 3),
        "physical_target_mask": np.ones(count, dtype=bool),
        "hard_forbidden_mask": np.zeros(count, dtype=bool),
    }


def _region_cells(grid: RectangularSurfaceGrid) -> dict[str, np.ndarray]:
    count = int(np.prod(grid.shape))
    return {
        "global_cell_ids": grid.global_cell_id_grid.reshape(-1).copy(),
        "local_u": grid.local_u.reshape(-1).copy(),
        "local_v": grid.local_v.reshape(-1).copy(),
        "local_height": np.zeros(count, dtype=np.float64),
        "normal_xyz": grid.normals.reshape(-1, 3).copy(),
        "curvature": np.zeros((count, 2), dtype=np.float64),
        "boundary_distance": grid.boundary_distance.reshape(-1).copy(),
        "neighbor_region_id_per_cell": np.full(count, "", dtype="U1"),
        "modifier_bits": np.zeros(count, dtype=np.uint32),
    }


def _region_grid(grid: RectangularSurfaceGrid) -> dict[str, np.ndarray]:
    shape = grid.shape
    return {
        "global_cell_id_grid": grid.global_cell_id_grid.copy(),
        "valid_mask": np.ones(shape, dtype=bool),
        "current_target_mask": np.ones(shape, dtype=bool),
        "neighbor_region_mask": np.zeros(shape, dtype=bool),
        "hard_forbidden_mask": np.zeros(shape, dtype=bool),
        "artificial_seam_mask": np.zeros(shape, dtype=bool),
        "height_grid": np.zeros(shape, dtype=np.float64),
        "normal_grid": grid.normals.copy(),
        "curvature_grid": np.zeros(shape, dtype=np.float64),
        "boundary_distance_grid": grid.boundary_distance.copy(),
        "reachability_grid": np.ones(shape, dtype=np.float64),
    }


def _outer_boundary(grid: RectangularSurfaceGrid) -> dict[str, np.ndarray]:
    rows, cols = grid.shape
    perimeter = (
        [(0, col) for col in range(cols)]
        + [(row, cols - 1) for row in range(1, rows)]
        + [(rows - 1, col) for col in range(cols - 2, -1, -1)]
        + [(row, 0) for row in range(rows - 2, 0, -1)]
    )
    ids = np.asarray(
        [grid.global_cell_id_grid[row, col] for row, col in perimeter],
        dtype=np.int64,
    )
    points = np.asarray([grid.positions[row, col] for row, col in perimeter])
    arc = np.zeros(len(points), dtype=np.float64)
    if len(points) > 1:
        arc[1:] = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
    return {
        "boundary_id": np.asarray(["outer_0"]),
        "boundary_type": np.asarray(["outer_boundary"]),
        "global_cell_ids": ids.reshape(1, -1),
        "arc_length_s": arc.reshape(1, -1),
        "inward_distance": np.zeros((1, len(ids)), dtype=np.float64),
        "neighbor_region_id": np.asarray([""]),
    }


def _entry_exit() -> dict[str, list[dict[str, Any]]]:
    center = torch.tensor(STABLE_PLANE_SURFACE["surface_center"], dtype=torch.float64)
    normal = torch.tensor(STABLE_PLANE_SURFACE["surface_normal"], dtype=torch.float64)
    tangent_u = torch.tensor(STABLE_PLANE_SURFACE["tangent_u"], dtype=torch.float64)
    tangent_v = torch.tensor(STABLE_PLANE_SURFACE["tangent_v"], dtype=torch.float64)
    half_u = 0.5 * float(STABLE_PLANE_SURFACE["extent_u"])
    entry_surface = center + (-half_u + EDGE_CLEARANCE_M) * tangent_u + ENTRY_V_M * tangent_v
    exit_surfaces = torch.stack(
        (
            center + (-half_u + EDGE_CLEARANCE_M) * tangent_u + EXIT_V_M * tangent_v,
            center + (half_u - EDGE_CLEARANCE_M) * tangent_u + EXIT_V_M * tangent_v,
        )
    )
    all_surfaces = torch.cat((entry_surface.reshape(1, 3), exit_surfaces), dim=0)
    normals = normal.reshape(1, 3).repeat(3, 1)
    joints = surface_targets_to_joints(
        all_surfaces,
        normals,
        standoff=STANDOFF_M,
    )
    lower = torch.tensor([JOINT_LIMITS[name][0] for name in JOINT_LIMITS], dtype=joints.dtype)
    upper = torch.tensor([JOINT_LIMITS[name][1] for name in JOINT_LIMITS], dtype=joints.dtype)
    if not torch.all((joints >= lower) & (joints <= upper)):
        raise ValueError("stable plane entry/exit joint states exceed gantry limits")
    tcp = all_surfaces - STANDOFF_M * normals
    base_fields = {
        "spray_axis": normal.tolist(),
        "reachable": True,
        "position_tolerance_m": 0.04,
        "direction_tolerance_deg": 10.0,
        "continuous_steps": 3,
    }
    entry = {
        "entry_id": "entry_001",
        "spray_tcp_position": tcp[0].tolist(),
        "absolute_joint_state": joints[0].tolist(),
        "scan_direction_ids": ["u_forward"],
        "scan_direction_local": list(SCAN_DIRECTION_LOCAL),
        "safety_margin": EDGE_CLEARANCE_M,
        **base_fields,
    }
    exits = []
    for index, exit_id in enumerate(("exit_left", "exit_right"), start=1):
        exits.append(
            {
                "exit_id": exit_id,
                "spray_tcp_position": tcp[index].tolist(),
                "absolute_joint_state": joints[index].tolist(),
                "connection_estimate": float(torch.linalg.norm(tcp[index] - tcp[0]).item()),
                **base_fields,
            }
        )
    return {"entries": [entry], "exits": exits}


def _build_spec(
    *,
    part_id: str,
    region_id: str,
    grid: RectangularSurfaceGrid,
    subdivision_config_hash: str,
    task_conditions: dict[str, Any],
) -> dict[str, Any]:
    return {
        "part": {
            "part_id": part_id,
            "mesh_file": "plane_fixture.obj",
            "surface_cells_file": "global_surface_cells.npz",
            "coordinate_frame": "robot_base",
            "length_unit": "m",
            "surface_cell_schema_version": 1,
            "subdivision_config_hash": subdivision_config_hash,
            "fixture_purpose": "isaac_region_smoke",
            "isaac_compatible": True,
        },
        "regions": [
            {
                "region_id": region_id,
                "atom_ids": ["stable_rectangular_board"],
                "base_type": "plane",
                "region_frame": {
                    "origin": STABLE_PLANE_SURFACE["surface_center"],
                    "u": STABLE_PLANE_SURFACE["tangent_u"],
                    "v": STABLE_PLANE_SURFACE["tangent_v"],
                    "n": STABLE_PLANE_SURFACE["surface_normal"],
                },
                "cells_file": "region_cells.npz",
                "grid_file": "region_grid.npz",
                "boundaries_file": "boundaries.npz",
                "entry_exit_file": "entry_exit.json",
                "grid_spacing_u": grid.spacing_u,
                "grid_spacing_v": grid.spacing_v,
                "grid_schema_version": GRID_SCHEMA_VERSION,
                "task_conditions": task_conditions,
            }
        ],
    }


def _plane_mesh_obj() -> str:
    center = np.asarray(STABLE_PLANE_SURFACE["surface_center"], dtype=np.float64)
    tangent_u = np.asarray(STABLE_PLANE_SURFACE["tangent_u"], dtype=np.float64)
    tangent_v = np.asarray(STABLE_PLANE_SURFACE["tangent_v"], dtype=np.float64)
    half_u = 0.5 * float(STABLE_PLANE_SURFACE["extent_u"])
    half_v = 0.5 * float(STABLE_PLANE_SURFACE["extent_v"])
    vertices = (
        center - half_u * tangent_u - half_v * tangent_v,
        center + half_u * tangent_u - half_v * tangent_v,
        center + half_u * tangent_u + half_v * tangent_v,
        center - half_u * tangent_u + half_v * tangent_v,
    )
    lines = ["# stable rectangular board surface in robot_base"]
    lines.extend("v " + " ".join(f"{value:.9f}" for value in vertex) for vertex in vertices)
    lines.extend(("f 1 2 3", "f 1 3 4"))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the Isaac-compatible stable 40x40 plane region fixture."
    )
    parser.add_argument(
        "--source-root",
        default="planning_data/fixtures/plane_fixture_001_source",
    )
    parser.add_argument("--output-root", default="planning_data/parts")
    args = parser.parse_args()
    output = build_plane_fixture(args.source_root, args.output_root)
    metrics = validate_plane_fixture(args.output_root)
    print(f"[PLANE-FIXTURE] archive={output.resolve()}")
    print("[PLANE-FIXTURE] part_id=plane_fixture_001 region_id=region_001 grid_shape=(40, 40)")
    print("[PLANE-FIXTURE] surface_cells=1600 target_cells=1600 repair=False")
    print(
        "[PLANE-FIXTURE] "
        + " ".join(f"{name}={value:.12e}" for name, value in metrics.items())
    )
    print("[PLANE-FIXTURE] validation=PASS")


if __name__ == "__main__":
    main()
