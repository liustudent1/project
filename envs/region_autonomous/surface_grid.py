from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from planning.archive_schema import canonical_config_hash
from planning.surface_cells import GlobalSurfaceCellTable


@dataclass(frozen=True)
class RectangularSurfaceGrid:
    shape: tuple[int, int]
    spacing_u: float
    spacing_v: float
    local_u: np.ndarray
    local_v: np.ndarray
    positions: np.ndarray
    normals: np.ndarray
    boundary_distance: np.ndarray
    cell_area: np.ndarray
    global_cell_id_grid: np.ndarray


def rectangular_grid_subdivision_hash(
    grid_shape: Sequence[int], *, cell_centered: bool = True
) -> str:
    rows, cols = _grid_shape(grid_shape)
    if rows != cols:
        payload: dict[str, object] = {
            "grid_shape": [rows, cols],
            "cell_centered": bool(cell_centered),
        }
    else:
        # Preserve the hash contract used by AutonomousIsaacPaintConfig.
        payload = {
            "grid_resolution": rows,
            "cell_centered": bool(cell_centered),
        }
    return canonical_config_hash(payload)


def build_rectangular_surface_grid(
    *,
    center: Sequence[float],
    normal: Sequence[float],
    tangent_u: Sequence[float],
    tangent_v: Sequence[float],
    extent_u: float,
    extent_v: float,
    grid_shape: Sequence[int],
    cell_centered: bool = True,
) -> RectangularSurfaceGrid:
    """Build the canonical ``[u, v]`` rectangular surface grid.

    The first array dimension is local ``u`` and the second is local ``v``.
    This is the ordering historically used by ``IsaacPaintStateUpdater``.
    """

    rows, cols = _grid_shape(grid_shape)
    center_array = _vector(center, "center", unit=False)
    normal_array = _vector(normal, "normal", unit=True)
    u_array = _vector(tangent_u, "tangent_u", unit=True)
    v_array = _vector(tangent_v, "tangent_v", unit=True)
    basis = np.stack((u_array, v_array, normal_array))
    if not np.allclose(basis @ basis.T, np.eye(3), atol=1.0e-8):
        raise ValueError("tangent_u, tangent_v, and normal must be orthonormal")
    if np.linalg.det(basis) <= 0.0:
        raise ValueError("tangent_u, tangent_v, and normal must be right-handed")
    extent_u = float(extent_u)
    extent_v = float(extent_v)
    if not np.isfinite(extent_u) or not np.isfinite(extent_v) or min(extent_u, extent_v) <= 0.0:
        raise ValueError("surface extents must be finite and positive")

    if cell_centered:
        spacing_u = extent_u / rows
        spacing_v = extent_v / cols
        axis_u = np.linspace(
            -0.5 * extent_u + 0.5 * spacing_u,
            0.5 * extent_u - 0.5 * spacing_u,
            rows,
            dtype=np.float64,
        )
        axis_v = np.linspace(
            -0.5 * extent_v + 0.5 * spacing_v,
            0.5 * extent_v - 0.5 * spacing_v,
            cols,
            dtype=np.float64,
        )
    else:
        spacing_u = extent_u / max(1, rows - 1)
        spacing_v = extent_v / max(1, cols - 1)
        axis_u = np.linspace(-0.5 * extent_u, 0.5 * extent_u, rows, dtype=np.float64)
        axis_v = np.linspace(-0.5 * extent_v, 0.5 * extent_v, cols, dtype=np.float64)

    local_u, local_v = np.meshgrid(axis_u, axis_v, indexing="ij")
    positions = (
        center_array
        + local_u[..., None] * u_array
        + local_v[..., None] * v_array
    )
    normals = np.broadcast_to(normal_array, positions.shape).copy()
    boundary_distance = np.minimum(
        0.5 * extent_u - np.abs(local_u),
        0.5 * extent_v - np.abs(local_v),
    )
    boundary_distance = np.maximum(boundary_distance, 0.0)
    cell_area = np.full((rows, cols), spacing_u * spacing_v, dtype=np.float64)
    mapping = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
    return RectangularSurfaceGrid(
        shape=(rows, cols),
        spacing_u=spacing_u,
        spacing_v=spacing_v,
        local_u=local_u,
        local_v=local_v,
        positions=positions,
        normals=normals,
        boundary_distance=boundary_distance,
        cell_area=cell_area,
        global_cell_id_grid=mapping,
    )


def build_rectangular_surface_cell_table(
    *,
    center: Sequence[float],
    normal: Sequence[float],
    tangent_u: Sequence[float],
    tangent_v: Sequence[float],
    extent_u: float,
    extent_v: float,
    grid_shape: Sequence[int],
    mesh_hash: str,
    coordinate_frame: str = "robot_base",
    cell_centered: bool = True,
) -> tuple[GlobalSurfaceCellTable, np.ndarray, RectangularSurfaceGrid]:
    grid = build_rectangular_surface_grid(
        center=center,
        normal=normal,
        tangent_u=tangent_u,
        tangent_v=tangent_v,
        extent_u=extent_u,
        extent_v=extent_v,
        grid_shape=grid_shape,
        cell_centered=cell_centered,
    )
    subdivision_hash = rectangular_grid_subdivision_hash(
        grid.shape,
        cell_centered=cell_centered,
    )
    table = GlobalSurfaceCellTable(
        global_surface_cell_id=grid.global_cell_id_grid.reshape(-1),
        position_base=grid.positions.reshape(-1, 3),
        normal_base=grid.normals.reshape(-1, 3),
        area=grid.cell_area.reshape(-1),
        source_geometry_hash=mesh_hash,
        mesh_hash=mesh_hash,
        subdivision_config_hash=subdivision_hash,
        coordinate_frame=coordinate_frame,
        schema_version=1,
    )
    return table, grid.global_cell_id_grid.copy(), grid


def _grid_shape(value: Sequence[int]) -> tuple[int, int]:
    if len(value) != 2:
        raise ValueError("grid_shape must contain two dimensions")
    rows, cols = (int(item) for item in value)
    if rows <= 0 or cols <= 0:
        raise ValueError("grid dimensions must be positive")
    return rows, cols


def _vector(value: Sequence[float], name: str, *, unit: bool) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain three finite values")
    if unit and not np.isclose(np.linalg.norm(result), 1.0, atol=1.0e-8):
        raise ValueError(f"{name} must be a unit vector")
    return result
