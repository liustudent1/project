from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from envs.tool_frames import (
    canonical_tcp_frame_metadata,
    require_matching_tcp_frame_contracts,
    tcp_frame_metadata_from_mapping,
)
from planning.archive_schema import file_hash, write_json_atomic, write_npz_atomic
from planning.deposition_contract import (
    canonical_deposition_model_metadata,
    deposition_model_metadata_from_mapping,
    require_matching_deposition_model_contracts,
)


REGION_TASK_SCHEMA_VERSION = 1
DEFAULT_REGION_TASK_CONDITIONS: dict[str, Any] = {
    "target_thickness": 1.0,
    "h_min": 0.8,
    "h_max": 1.25,
    "core_coverage_success": 0.95,
    "core_underpaint_success": 0.05,
    "overpaint_curriculum": {
        "smoke_0": {"mode": "metric_only", "limit": None},
        "smoke_1": {"mode": "soft_penalty", "limit": None},
        "smoke_2": {"mode": "hard_limit", "limit": 0.05},
        "stable": {"mode": "hard_limit", "limit": 0.02},
        "final_experiment": {"mode": "hard_limit", "limit": 0.01},
    },
    "forbidden_cell_threshold": 0.01,
    "forbidden_affected_area_ratio_limit": 0.005,
    "forbidden_deposition_ratio_limit": 0.001,
    "cross_region_deposition_mode": "soft_penalty",
    "exit_consecutive_steps": 3,
}
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
_BOUNDARY_TYPES = {
    "outer_boundary",
    "hole_boundary",
    "fold",
    "artificial_seam",
}
_PART_ARRAYS = {
    "global_cell_id",
    "cell_center",
    "cell_normal",
    "cell_area",
    "mesh_face_id",
    "barycentric_coordinate",
    "physical_target_mask",
    "hard_forbidden_mask",
}
_REGION_CELL_ARRAYS = {
    "global_cell_ids",
    "local_u",
    "local_v",
    "local_height",
    "normal_xyz",
    "curvature",
    "boundary_distance",
    "neighbor_region_id_per_cell",
    "modifier_bits",
}
_REGION_GRID_ARRAYS = {
    "global_cell_id_grid",
    "valid_mask",
    "current_target_mask",
    "neighbor_region_mask",
    "hard_forbidden_mask",
    "artificial_seam_mask",
    "height_grid",
    "normal_grid",
    "curvature_grid",
    "boundary_distance_grid",
    "reachability_grid",
}
_BOUNDARY_ARRAYS = {
    "boundary_id",
    "boundary_type",
    "global_cell_ids",
    "arc_length_s",
    "inward_distance",
    "neighbor_region_id",
}
_DYNAMIC_REGION_GRID_ARRAYS = {
    "current_thickness",
    "current_global_thickness",
    "delta_thickness",
    "residual_underpaint_mask",
    "forbidden_thickening_mask",
}
_PART_MANIFEST_FIELDS = {
    "schema_version",
    "part_id",
    "mesh_file",
    "mesh_hash",
    "coordinate_frame",
    "length_unit",
    "surface_cells_file",
    "region_ids",
    "surface_cell_schema_version",
    "subdivision_config_hash",
    "file_hashes",
}
_REGION_MANIFEST_FIELDS = {
    "schema_version",
    "part_id",
    "region_id",
    "atom_ids",
    "base_type",
    "modifiers",
    "neighbor_region_ids",
    "region_frame",
    "cells_file",
    "grid_file",
    "boundaries_file",
    "entry_exit_file",
    "mesh_hash",
    "surface_cell_schema_version",
    "subdivision_config_hash",
    "grid_shape",
    "task_conditions",
    "file_hashes",
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PART_RESERVED_NAMES = {
    "part_manifest.json",
    "region_index.json",
    "global_surface_cells.npz",
    "regions",
}


def _manifest_with_contract_defaults(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = dict(manifest)
    normalized.update(tcp_frame_metadata_from_mapping(manifest))
    normalized.update(deposition_model_metadata_from_mapping(manifest))
    return normalized


def _safe_id(value: str, name: str) -> str:
    value = str(value)
    if value in {".", ".."} or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{name} contains unsupported characters: {value!r}")
    return value


def _arrays(values: Mapping[str, Any]) -> dict[str, np.ndarray]:
    arrays = {str(name): np.asarray(value) for name, value in values.items()}
    object_arrays = sorted(name for name, value in arrays.items() if value.dtype.hasobject)
    if object_arrays:
        raise ValueError(
            "archive arrays must not require pickle/object dtype: "
            f"{object_arrays}"
        )
    return arrays


def _require_fields(values: Mapping[str, Any], required: set[str], artifact: str) -> None:
    missing = sorted(required.difference(values))
    if missing:
        raise ValueError(f"{artifact} is missing required fields: {missing}")


def _require_finite(name: str, value: np.ndarray) -> None:
    if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
        raise ValueError(f"{name} contains non-finite values")


def _require_numeric(name: str, value: np.ndarray) -> None:
    if not np.issubdtype(value.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values")
    _require_finite(name, value)


def _require_positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _require_integer_vector(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return array.astype(np.int64, copy=False)


def _require_binary_mask(name: str, value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if np.issubdtype(array.dtype, np.bool_):
        return array.astype(bool, copy=False)
    if not np.issubdtype(array.dtype, np.integer) or np.any((array != 0) & (array != 1)):
        raise ValueError(f"{name} must be boolean or contain only 0/1 values")
    return array.astype(bool, copy=False)


def _archive_filename(value: Any, field: str, *, expected: str | None = None) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise ValueError(f"{field} must be a non-empty archive filename")
    if "/" in value or "\\" in value or Path(value).is_absolute():
        raise ValueError(f"{field} must not escape its archive directory")
    if expected is not None and value != expected:
        raise ValueError(f"{field} must be {expected!r}, got {value!r}")
    return value


def _read_json_object(path: Path, artifact: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{artifact} must contain a JSON object")
    return payload


def _decode_text(value: Any, name: str) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"{name} must contain UTF-8 text") from error
    return str(value)


def _validate_file_hashes(
    manifest: Mapping[str, Any], required_files: Sequence[str], artifact: str
) -> None:
    hashes = manifest.get("file_hashes")
    if not isinstance(hashes, Mapping):
        raise ValueError(f"{artifact}.file_hashes must be a mapping")
    missing = sorted(set(required_files).difference(hashes))
    if missing:
        raise ValueError(f"{artifact}.file_hashes is missing required files: {missing}")
    for relative in required_files:
        expected = hashes[relative]
        if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            raise ValueError(f"{artifact}.file_hashes[{relative!r}] is not a SHA-256 hash")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _normalize_task_conditions(value: Mapping[str, Any] | None) -> dict[str, Any]:
    conditions = json.loads(json.dumps(DEFAULT_REGION_TASK_CONDITIONS))
    if value is not None:
        if not isinstance(value, Mapping):
            raise ValueError("task_conditions must be a mapping")
        overrides = _jsonable(value)
        curriculum_override = overrides.pop("overpaint_curriculum", None)
        conditions.update(overrides)
        if curriculum_override is not None:
            if not isinstance(curriculum_override, Mapping):
                raise ValueError("overpaint_curriculum must be a mapping")
            conditions["overpaint_curriculum"].update(curriculum_override)
    target = float(conditions["target_thickness"])
    h_min = float(conditions["h_min"])
    h_max = float(conditions["h_max"])
    if not all(np.isfinite(item) for item in (target, h_min, h_max)):
        raise ValueError("task thickness conditions must be finite")
    if not 0.0 < h_min <= target <= h_max:
        raise ValueError("task thickness conditions must satisfy 0 < h_min <= target <= h_max")
    for name in ("core_coverage_success", "core_underpaint_success"):
        item = float(conditions[name])
        if not np.isfinite(item) or not 0.0 <= item <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1]")
    for name in (
        "forbidden_cell_threshold",
        "forbidden_affected_area_ratio_limit",
        "forbidden_deposition_ratio_limit",
    ):
        item = float(conditions[name])
        if not np.isfinite(item) or item < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
        if name.endswith("ratio_limit") and item > 1.0:
            raise ValueError(f"{name} must lie in [0, 1]")
    if conditions["cross_region_deposition_mode"] not in {
        "metric_only",
        "soft_penalty",
        "hard_limit",
    }:
        raise ValueError("unsupported cross_region_deposition_mode")
    hold_steps = _require_positive_integer(
        conditions["exit_consecutive_steps"], "exit_consecutive_steps"
    )
    curriculum = conditions["overpaint_curriculum"]
    if not isinstance(curriculum, Mapping):
        raise ValueError("overpaint_curriculum must be a mapping")
    required_stages = set(DEFAULT_REGION_TASK_CONDITIONS["overpaint_curriculum"])
    missing_stages = sorted(required_stages.difference(curriculum))
    if missing_stages:
        raise ValueError(
            f"overpaint_curriculum is missing required stages: {missing_stages}"
        )
    for stage, setting in curriculum.items():
        if not isinstance(setting, Mapping) or setting.get("mode") not in {
            "metric_only",
            "soft_penalty",
            "hard_limit",
        }:
            raise ValueError(f"invalid overpaint curriculum stage {stage!r}")
        limit = setting.get("limit")
        if limit is not None:
            normalized_limit = float(limit)
            if (
                not np.isfinite(normalized_limit)
                or normalized_limit < 0.0
                or normalized_limit > 1.0
            ):
                raise ValueError(f"invalid overpaint limit for stage {stage!r}")
            setting["limit"] = normalized_limit
    conditions.update(
        {
            "target_thickness": target,
            "h_min": h_min,
            "h_max": h_max,
            "core_coverage_success": float(conditions["core_coverage_success"]),
            "core_underpaint_success": float(conditions["core_underpaint_success"]),
            "forbidden_cell_threshold": float(conditions["forbidden_cell_threshold"]),
            "forbidden_affected_area_ratio_limit": float(
                conditions["forbidden_affected_area_ratio_limit"]
            ),
            "forbidden_deposition_ratio_limit": float(
                conditions["forbidden_deposition_ratio_limit"]
            ),
            "exit_consecutive_steps": hold_steps,
        }
    )
    return conditions


def _normalize_fixture_metadata(
    fixture_purpose: str | None,
    isaac_compatible: bool | None,
) -> dict[str, Any]:
    if fixture_purpose is None and isaac_compatible is None:
        return {}
    if fixture_purpose is None or isaac_compatible is None:
        raise ValueError(
            "fixture_purpose and isaac_compatible must be supplied together"
        )
    purpose = str(fixture_purpose).strip()
    if not purpose:
        raise ValueError("fixture_purpose must be non-empty")
    if not isinstance(isaac_compatible, (bool, np.bool_)):
        raise ValueError("isaac_compatible must be boolean")
    return {
        "fixture_purpose": purpose,
        "isaac_compatible": bool(isaac_compatible),
    }


def _normalize_grid_metadata(
    grid_spacing_u: float | None,
    grid_spacing_v: float | None,
    grid_schema_version: int | None,
) -> dict[str, Any]:
    values = (grid_spacing_u, grid_spacing_v, grid_schema_version)
    if all(value is None for value in values):
        return {}
    if any(value is None for value in values):
        raise ValueError(
            "grid_spacing_u, grid_spacing_v, and grid_schema_version "
            "must be supplied together"
        )
    spacing_u = float(grid_spacing_u)
    spacing_v = float(grid_spacing_v)
    if (
        not np.isfinite(spacing_u)
        or not np.isfinite(spacing_v)
        or min(spacing_u, spacing_v) <= 0.0
    ):
        raise ValueError("grid spacing must be finite and positive")
    return {
        "grid_spacing_u": spacing_u,
        "grid_spacing_v": spacing_v,
        "grid_schema_version": _require_positive_integer(
            grid_schema_version, "grid_schema_version"
        ),
    }


def _array_mappings_equal(
    left: Mapping[str, np.ndarray], right: Mapping[str, np.ndarray]
) -> bool:
    if set(left) != set(right):
        return False
    for name in left:
        left_array = np.asarray(left[name])
        right_array = np.asarray(right[name])
        equal_nan = (
            np.issubdtype(left_array.dtype, np.floating)
            or np.issubdtype(left_array.dtype, np.complexfloating)
        )
        if not np.array_equal(left_array, right_array, equal_nan=equal_nan):
            return False
    return True


def _validate_frame(frame: Mapping[str, Any], name: str) -> dict[str, Any]:
    _require_fields(frame, {"origin", "u", "v", "n"}, name)
    result = {key: np.asarray(frame[key], dtype=np.float64).reshape(-1) for key in ("origin", "u", "v", "n")}
    if any(value.shape != (3,) for value in result.values()):
        raise ValueError(f"{name} origin/u/v/n must each contain three values")
    if not all(np.all(np.isfinite(value)) for value in result.values()):
        raise ValueError(f"{name} contains non-finite values")
    basis = np.stack((result["u"], result["v"], result["n"]))
    norms = np.linalg.norm(basis, axis=1)
    if np.any(np.abs(norms - 1.0) > 1.0e-4) or np.any(np.abs(basis @ basis.T - np.eye(3)) > 1.0e-4):
        raise ValueError(f"{name} axes must form an orthonormal basis")
    if np.linalg.det(basis) < 1.0 - 1.0e-4:
        raise ValueError(f"{name} axes must form a right-handed basis")
    return {key: value.tolist() for key, value in result.items()}


def _validate_part_arrays(values: Mapping[str, np.ndarray]) -> None:
    _require_fields(values, _PART_ARRAYS, "global_surface_cells")
    ids = _require_integer_vector("global_cell_id", values["global_cell_id"])
    count = len(ids)
    if count == 0 or len(np.unique(ids)) != count or np.any(ids < 0):
        raise ValueError("global_cell_id must be non-empty, unique, and non-negative")
    expected = {
        "cell_center": (count, 3),
        "cell_normal": (count, 3),
        "cell_area": (count,),
        "mesh_face_id": (count,),
        "barycentric_coordinate": (count, 3),
    }
    for name, shape in expected.items():
        array = np.asarray(values[name])
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
        _require_numeric(name, array)
    mesh_face_id = np.asarray(values["mesh_face_id"])
    if not np.issubdtype(mesh_face_id.dtype, np.integer) or np.any(mesh_face_id < 0):
        raise ValueError("mesh_face_id must contain non-negative integers")
    physical_target = _require_binary_mask(
        "physical_target_mask", values["physical_target_mask"], (count,)
    )
    hard_forbidden = _require_binary_mask(
        "hard_forbidden_mask", values["hard_forbidden_mask"], (count,)
    )
    if np.any(np.asarray(values["cell_area"], dtype=np.float64) <= 0.0):
        raise ValueError("cell_area values must be positive")
    normals = np.asarray(values["cell_normal"], dtype=np.float64)
    if np.any(np.abs(np.linalg.norm(normals, axis=1) - 1.0) > 1.0e-4):
        raise ValueError("cell_normal values must be unit vectors")
    barycentric = np.asarray(values["barycentric_coordinate"], dtype=np.float64)
    if np.any(barycentric < -1.0e-8) or np.any(np.abs(barycentric.sum(axis=1) - 1.0) > 1.0e-5):
        raise ValueError("barycentric_coordinate rows must be non-negative and sum to one")
    if np.any(physical_target & hard_forbidden):
        raise ValueError("physical_target_mask and hard_forbidden_mask overlap")


def _validate_region_arrays(
    cells: Mapping[str, np.ndarray],
    grid: Mapping[str, np.ndarray],
    boundaries: Mapping[str, np.ndarray],
    global_ids: np.ndarray,
    global_surface_cells: Mapping[str, np.ndarray] | None = None,
    neighbor_region_ids: Sequence[str] | None = None,
) -> None:
    _require_fields(cells, _REGION_CELL_ARRAYS, "region_cells")
    _require_fields(grid, _REGION_GRID_ARRAYS, "region_grid")
    _require_fields(boundaries, _BOUNDARY_ARRAYS, "boundaries")
    dynamic = sorted(_DYNAMIC_REGION_GRID_ARRAYS.intersection(grid))
    if dynamic:
        raise ValueError(f"region_grid must not archive dynamic episode state: {dynamic}")

    part_ids = _require_integer_vector("global_ids", np.asarray(global_ids))
    cell_ids = _require_integer_vector("global_cell_ids", cells["global_cell_ids"])
    count = len(cell_ids)
    if (
        count == 0
        or len(np.unique(cell_ids)) != count
        or not set(cell_ids).issubset(set(part_ids.tolist()))
    ):
        raise ValueError(
            "region global_cell_ids must be non-empty unique references to part cells"
        )
    cell_shapes = {
        "local_u": (count,),
        "local_v": (count,),
        "local_height": (count,),
        "normal_xyz": (count, 3),
        "curvature": (count, 2),
        "boundary_distance": (count,),
        "neighbor_region_id_per_cell": (count,),
        "modifier_bits": (count,),
    }
    for name, shape in cell_shapes.items():
        array = np.asarray(cells[name])
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if name != "neighbor_region_id_per_cell":
            _require_numeric(name, array)
    neighbor_per_cell = np.asarray(cells["neighbor_region_id_per_cell"])
    if neighbor_per_cell.dtype.kind not in {"U", "S"}:
        raise ValueError("neighbor_region_id_per_cell must contain strings")
    if neighbor_region_ids is not None:
        declared_neighbors = set(
            _validate_string_sequence(
                neighbor_region_ids,
                "neighbor_region_ids",
                safe_ids=True,
            )
        )
        cell_neighbors = {
            _decode_text(item, "neighbor_region_id_per_cell")
            for item in neighbor_per_cell
            if item != "" and item != b""
        }
        undeclared = sorted(cell_neighbors.difference(declared_neighbors))
        if undeclared:
            raise ValueError(
                "neighbor_region_id_per_cell contains undeclared neighbors: "
                f"{undeclared}"
            )
    if np.any(np.asarray(cells["boundary_distance"], dtype=np.float64) < 0.0):
        raise ValueError("boundary_distance values must be non-negative")
    normals = np.asarray(cells["normal_xyz"], dtype=np.float64)
    if np.any(np.abs(np.linalg.norm(normals, axis=1) - 1.0) > 1.0e-4):
        raise ValueError("normal_xyz values must be unit vectors")
    modifier_bits = np.asarray(cells["modifier_bits"])
    if not np.issubdtype(modifier_bits.dtype, np.integer) or np.any(modifier_bits < 0):
        raise ValueError("modifier_bits must contain non-negative integers")

    mapping_raw = np.asarray(grid["global_cell_id_grid"])
    if mapping_raw.ndim != 2 or not np.issubdtype(mapping_raw.dtype, np.integer):
        raise ValueError("global_cell_id_grid must be a two-dimensional integer array")
    mapping = mapping_raw.astype(np.int64, copy=False)
    shape = mapping.shape
    masks = (
        "valid_mask",
        "current_target_mask",
        "neighbor_region_mask",
        "hard_forbidden_mask",
        "artificial_seam_mask",
    )
    mask_values = {
        name: _require_binary_mask(name, grid[name], shape) for name in masks
    }
    for name in ("height_grid", "curvature_grid", "boundary_distance_grid", "reachability_grid"):
        if np.asarray(grid[name]).shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        _require_numeric(name, np.asarray(grid[name]))
    if np.any(np.asarray(grid["boundary_distance_grid"], dtype=np.float64) < 0.0):
        raise ValueError("boundary_distance_grid values must be non-negative")
    normal_grid = np.asarray(grid["normal_grid"], dtype=np.float64)
    if normal_grid.shape != (*shape, 3):
        raise ValueError(f"normal_grid must have shape {(*shape, 3)}")
    _require_numeric("normal_grid", normal_grid)
    valid = mask_values["valid_mask"]
    if not np.any(valid):
        raise ValueError("valid_mask must contain at least one region cell")
    mapped = mapping[valid]
    if np.any(mapped < 0) or not set(mapped.tolist()).issubset(set(cell_ids.tolist())):
        raise ValueError("valid grid cells must reference region global_cell_ids")
    if len(np.unique(mapped)) != len(mapped):
        raise ValueError("valid grid cells must reference unique global cells")
    if set(mapped.tolist()) != set(cell_ids.tolist()):
        raise ValueError(
            "every region global_cell_id must appear exactly once in the valid grid"
        )
    if np.any(np.abs(np.linalg.norm(normal_grid[valid], axis=1) - 1.0) > 1.0e-4):
        raise ValueError("normal_grid values at valid cells must be unit vectors")
    target = mask_values["current_target_mask"]
    neighbor = mask_values["neighbor_region_mask"]
    forbidden = mask_values["hard_forbidden_mask"]
    seam = mask_values["artificial_seam_mask"]
    if not np.any(target):
        raise ValueError("current_target_mask must contain at least one cell")
    if np.any(target & ~valid) or np.any(neighbor & ~valid):
        raise ValueError("current_target_mask and neighbor_region_mask must be valid cells")
    if np.any(seam & ~valid) or np.any(seam & forbidden):
        raise ValueError("artificial_seam_mask must contain valid, non-forbidden cells")
    if np.any(target & neighbor):
        raise ValueError("current_target_mask and neighbor_region_mask must not overlap")
    if np.any(target & forbidden):
        raise ValueError("current_target_mask and hard_forbidden_mask overlap")
    if np.any(neighbor & forbidden):
        raise ValueError("neighbor_region_mask must not be hard forbidden")
    neighbor_label_by_cell = {
        int(cell_id): _decode_text(label, "neighbor_region_id_per_cell")
        for cell_id, label in zip(cell_ids, neighbor_per_cell, strict=True)
    }
    mapped_neighbor_labels = np.asarray(
        [neighbor_label_by_cell[int(cell_id)] for cell_id in mapped]
    )
    if np.any(neighbor[valid] != (mapped_neighbor_labels != "")):
        raise ValueError(
            "neighbor_region_mask must match neighbor_region_id_per_cell labels"
        )
    reachability = np.asarray(grid["reachability_grid"], dtype=np.float64)
    if np.any((reachability < 0.0) | (reachability > 1.0)):
        raise ValueError("reachability_grid values must lie in [0, 1]")

    if global_surface_cells is not None:
        _require_fields(global_surface_cells, _PART_ARRAYS, "global_surface_cells")
        global_table_ids = _require_integer_vector(
            "global_cell_id", global_surface_cells["global_cell_id"]
        )
        if not np.array_equal(global_table_ids, part_ids):
            raise ValueError("global_ids disagree with global_surface_cells")
        dense_index = {int(cell_id): index for index, cell_id in enumerate(part_ids)}
        mapped_index = np.asarray(
            [dense_index[int(cell_id)] for cell_id in mapped], dtype=np.int64
        )
        physical_target = np.asarray(
            global_surface_cells["physical_target_mask"], dtype=bool
        )[mapped_index]
        part_forbidden = np.asarray(
            global_surface_cells["hard_forbidden_mask"], dtype=bool
        )[mapped_index]
        if np.any(target[valid] & ~physical_target):
            raise ValueError("current_target_mask references non-target part cells")
        if np.any(neighbor[valid] & ~physical_target):
            raise ValueError("neighbor_region_mask references non-target part cells")
        if np.any(seam[valid] & ~physical_target):
            raise ValueError("artificial_seam_mask references non-target part cells")
        if np.any(forbidden[valid] != part_forbidden):
            raise ValueError(
                "hard_forbidden_mask disagrees with valid global surface cells"
            )

    boundary_ids = np.asarray(boundaries["boundary_id"])
    boundary_types = np.asarray(boundaries["boundary_type"])
    neighbors = np.asarray(boundaries["neighbor_region_id"])
    if boundary_ids.ndim != 1 or boundary_types.ndim != 1 or neighbors.ndim != 1:
        raise ValueError("boundary descriptor arrays must be one-dimensional")
    boundary_count = len(boundary_ids)
    if len(boundary_types) != boundary_count or len(neighbors) != boundary_count:
        raise ValueError("boundary descriptor arrays disagree")
    if any(value.dtype.kind not in {"U", "S"} for value in (boundary_ids, boundary_types, neighbors)):
        raise ValueError("boundary identifiers and types must contain strings")
    boundary_type_values = [
        _decode_text(item, "boundary_type") for item in boundary_types
    ]
    if not set(boundary_type_values).issubset(_BOUNDARY_TYPES):
        raise ValueError("boundary_type contains an unsupported value")
    if neighbor_region_ids is not None:
        boundary_neighbors = {
            _decode_text(item, "boundary neighbor_region_id")
            for item in neighbors
            if item != "" and item != b""
        }
        undeclared = sorted(boundary_neighbors.difference(declared_neighbors))
        if undeclared:
            raise ValueError(
                "boundary neighbor_region_id contains undeclared neighbors: "
                f"{undeclared}"
            )
    boundary_id_values = [_decode_text(item, "boundary_id") for item in boundary_ids]
    if any(not item for item in boundary_id_values) or len(set(boundary_id_values)) != len(
        boundary_id_values
    ):
        raise ValueError("boundary_id values must be non-empty and unique")
    boundary_cells_raw = np.asarray(boundaries["global_cell_ids"])
    if not np.issubdtype(boundary_cells_raw.dtype, np.integer):
        raise ValueError("boundary global_cell_ids must be integers")
    boundary_cells = boundary_cells_raw.astype(np.int64, copy=False)
    arc = np.asarray(boundaries["arc_length_s"], dtype=np.float64)
    inward = np.asarray(boundaries["inward_distance"], dtype=np.float64)
    if boundary_cells.ndim != 2 or boundary_cells.shape[0] != boundary_count:
        raise ValueError("boundary global_cell_ids must have shape [B, K] with -1 padding")
    if arc.shape != boundary_cells.shape or inward.shape != boundary_cells.shape:
        raise ValueError("arc_length_s and inward_distance must match boundary global_cell_ids")
    if np.any(boundary_cells < -1):
        raise ValueError("boundary global_cell_ids may use only -1 as padding")
    referenced = boundary_cells[boundary_cells >= 0]
    if not set(referenced.tolist()).issubset(set(cell_ids.tolist())):
        raise ValueError("boundaries reference cells outside the region")
    valid_boundary = boundary_cells >= 0
    if np.any(~np.isfinite(arc[valid_boundary])) or np.any(~np.isfinite(inward[valid_boundary])):
        raise ValueError("boundary distances contain non-finite values")
    if np.any(arc[valid_boundary] < 0.0) or np.any(inward[valid_boundary] < 0.0):
        raise ValueError("boundary distances must be non-negative")
    for row in range(boundary_count):
        row_valid = valid_boundary[row]
        if np.any(np.diff(row_valid.astype(np.int8)) > 0):
            raise ValueError("boundary padding must follow all referenced cells")
        row_arc = arc[row, row_valid]
        if len(row_arc) > 1 and np.any(np.diff(row_arc) < 0.0):
            raise ValueError("arc_length_s must be non-decreasing along each boundary")


def _validate_entry_exit(payload: Mapping[str, Any]) -> None:
    _require_fields(payload, {"entries", "exits"}, "entry_exit")
    if not payload["entries"] or not payload["exits"]:
        raise ValueError("entry_exit requires at least one entry and one exit")
    entry_fields = {
        "entry_id",
        "spray_tcp_position",
        "spray_axis",
        "absolute_joint_state",
        "scan_direction_ids",
        "reachable",
        "safety_margin",
    }
    exit_fields = {
        "exit_id",
        "spray_tcp_position",
        "spray_axis",
        "position_tolerance_m",
        "direction_tolerance_deg",
        "reachable",
        "connection_estimate",
    }
    for kind, items, fields in (("entry", payload["entries"], entry_fields), ("exit", payload["exits"], exit_fields)):
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            raise ValueError(f"entry_exit.{kind}s must be a sequence")
        ids: set[str] = set()
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise ValueError(f"{kind}[{index}] must be a mapping")
            _require_fields(item, fields, f"{kind}[{index}]")
            identifier = _safe_id(item[f"{kind}_id"], f"{kind}[{index}].{kind}_id")
            if identifier in ids:
                raise ValueError(f"duplicate {kind}_id: {identifier!r}")
            ids.add(identifier)
            position = np.asarray(item["spray_tcp_position"], dtype=np.float64)
            axis = np.asarray(item["spray_axis"], dtype=np.float64)
            if (
                position.shape != (3,)
                or axis.shape != (3,)
                or not np.all(np.isfinite(position))
                or not np.all(np.isfinite(axis))
                or not np.isclose(np.linalg.norm(axis), 1.0, atol=1.0e-4)
            ):
                raise ValueError(f"{kind}[{index}] requires a 3D TCP position and unit spray_axis")
            if not isinstance(item["reachable"], (bool, np.bool_)):
                raise ValueError(f"{kind}[{index}].reachable must be boolean")
            if "absolute_joint_state" in item:
                joint = np.asarray(item["absolute_joint_state"], dtype=np.float64)
                if joint.shape != (5,) or not np.all(np.isfinite(joint)):
                    raise ValueError(
                        f"{kind}[{index}].absolute_joint_state must contain five finite joints"
                    )
            if "continuous_steps" in item:
                _require_positive_integer(
                    item["continuous_steps"],
                    f"{kind}[{index}].continuous_steps",
                )
            if kind == "entry" and (
                "position_tolerance_m" in item
                or "direction_tolerance_deg" in item
            ):
                if (
                    "position_tolerance_m" not in item
                    or "direction_tolerance_deg" not in item
                ):
                    raise ValueError(
                        "entry position and direction tolerances must be supplied together"
                    )
                position_tolerance = float(item["position_tolerance_m"])
                direction_tolerance = float(item["direction_tolerance_deg"])
                if (
                    not np.isfinite(position_tolerance)
                    or not np.isfinite(direction_tolerance)
                    or position_tolerance <= 0.0
                    or direction_tolerance <= 0.0
                    or direction_tolerance > 180.0
                ):
                    raise ValueError("entry tolerances must be finite and valid")
            if kind == "entry":
                joint = np.asarray(item["absolute_joint_state"], dtype=np.float64)
                if joint.shape != (5,) or not np.all(np.isfinite(joint)):
                    raise ValueError(
                        "entry absolute_joint_state must contain five finite joints"
                    )
                directions = item["scan_direction_ids"]
                if (
                    not isinstance(directions, Sequence)
                    or isinstance(directions, (str, bytes))
                    or not directions
                ):
                    raise ValueError("entry scan_direction_ids must be non-empty")
                direction_ids = [
                    _safe_id(value, "scan_direction_id") for value in directions
                ]
                if len(set(direction_ids)) != len(direction_ids):
                    raise ValueError("entry scan_direction_ids must be unique")
                safety_margin = float(item["safety_margin"])
                if not np.isfinite(safety_margin) or safety_margin < 0.0:
                    raise ValueError("entry safety_margin must be finite and non-negative")
            else:
                position_tolerance = float(item["position_tolerance_m"])
                direction_tolerance = float(item["direction_tolerance_deg"])
                if (
                    not np.isfinite(position_tolerance)
                    or not np.isfinite(direction_tolerance)
                    or position_tolerance <= 0.0
                    or direction_tolerance <= 0.0
                    or direction_tolerance > 180.0
                ):
                    raise ValueError("exit tolerances must be finite and valid")
                connection_estimate = item["connection_estimate"]
                if (
                    isinstance(connection_estimate, (bool, np.bool_))
                    or not isinstance(connection_estimate, (int, float, np.number))
                    or not np.isfinite(float(connection_estimate))
                    or float(connection_estimate) < 0.0
                ):
                    raise ValueError(
                        "exit connection_estimate must be finite and non-negative"
                    )


def _validate_string_sequence(
    value: Any,
    name: str,
    *,
    safe_ids: bool = False,
    require_nonempty: bool = False,
) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence")
    result = [str(item) for item in value]
    if require_nonempty and not result:
        raise ValueError(f"{name} must not be empty")
    if any(not item for item in result):
        raise ValueError(f"{name} must not contain empty values")
    if safe_ids:
        result = [_safe_id(item, name) for item in result]
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique values")
    return result


def _validate_part_manifest(
    manifest: Mapping[str, Any], expected_part_id: str
) -> None:
    _require_fields(manifest, _PART_MANIFEST_FIELDS, "part_manifest")
    tcp_frame_metadata_from_mapping(manifest)
    schema_version = _require_positive_integer(
        manifest["schema_version"], "part_manifest.schema_version"
    )
    if schema_version != REGION_TASK_SCHEMA_VERSION:
        raise ValueError(f"unsupported region task schema: {manifest['schema_version']}")
    part_id = _safe_id(manifest["part_id"], "part_manifest.part_id")
    if part_id != expected_part_id:
        raise ValueError(
            f"part manifest identity mismatch: expected {expected_part_id!r}, got {part_id!r}"
        )
    _archive_filename(manifest["mesh_file"], "mesh_file")
    cells_file = _archive_filename(
        manifest["surface_cells_file"],
        "surface_cells_file",
        expected="global_surface_cells.npz",
    )
    if not isinstance(manifest["mesh_hash"], str) or not _SHA256.fullmatch(
        manifest["mesh_hash"]
    ):
        raise ValueError("part_manifest.mesh_hash is not a SHA-256 hash")
    if not str(manifest["coordinate_frame"]).strip():
        raise ValueError("part_manifest.coordinate_frame is required")
    if not str(manifest["length_unit"]).strip():
        raise ValueError("part_manifest.length_unit is required")
    _normalize_fixture_metadata(
        manifest.get("fixture_purpose"),
        manifest.get("isaac_compatible"),
    )
    _require_positive_integer(
        manifest["surface_cell_schema_version"],
        "part_manifest.surface_cell_schema_version",
    )
    if not str(manifest["subdivision_config_hash"]).strip():
        raise ValueError("subdivision_config_hash is required")
    _validate_string_sequence(
        manifest["region_ids"], "part_manifest.region_ids", safe_ids=True
    )
    _validate_file_hashes(manifest, (cells_file,), "part_manifest")


def _validate_region_manifest(
    manifest: Mapping[str, Any], expected_part_id: str, expected_region_id: str
) -> None:
    _require_fields(manifest, _REGION_MANIFEST_FIELDS, "region_manifest")
    tcp_frame_metadata_from_mapping(manifest)
    schema_version = _require_positive_integer(
        manifest["schema_version"], "region_manifest.schema_version"
    )
    if schema_version != REGION_TASK_SCHEMA_VERSION:
        raise ValueError(f"unsupported region task schema: {manifest['schema_version']}")
    part_id = _safe_id(manifest["part_id"], "region_manifest.part_id")
    region_id = _safe_id(manifest["region_id"], "region_manifest.region_id")
    if part_id != expected_part_id or region_id != expected_region_id:
        raise ValueError(
            "region manifest identity mismatch: "
            f"expected {expected_part_id!r}/{expected_region_id!r}, "
            f"got {part_id!r}/{region_id!r}"
        )
    _validate_string_sequence(
        manifest["atom_ids"], "region_manifest.atom_ids", require_nonempty=True
    )
    _validate_string_sequence(manifest["modifiers"], "region_manifest.modifiers")
    neighbors = _validate_string_sequence(
        manifest["neighbor_region_ids"],
        "region_manifest.neighbor_region_ids",
        safe_ids=True,
    )
    if region_id in neighbors:
        raise ValueError("a region must not list itself as a neighbor")
    if not str(manifest["base_type"]).strip():
        raise ValueError("region_manifest.base_type is required")
    if not isinstance(manifest["region_frame"], Mapping):
        raise ValueError("region_manifest.region_frame must be a mapping")
    _validate_frame(manifest["region_frame"], "region_manifest.region_frame")
    files = (
        _archive_filename(manifest["cells_file"], "cells_file", expected="region_cells.npz"),
        _archive_filename(manifest["grid_file"], "grid_file", expected="region_grid.npz"),
        _archive_filename(
            manifest["boundaries_file"], "boundaries_file", expected="boundaries.npz"
        ),
        _archive_filename(
            manifest["entry_exit_file"], "entry_exit_file", expected="entry_exit.json"
        ),
    )
    if not isinstance(manifest["mesh_hash"], str) or not _SHA256.fullmatch(
        manifest["mesh_hash"]
    ):
        raise ValueError("region_manifest.mesh_hash is not a SHA-256 hash")
    _require_positive_integer(
        manifest["surface_cell_schema_version"],
        "region_manifest.surface_cell_schema_version",
    )
    if not str(manifest["subdivision_config_hash"]).strip():
        raise ValueError("subdivision_config_hash is required")
    shape = manifest["grid_shape"]
    if (
        not isinstance(shape, Sequence)
        or isinstance(shape, (str, bytes))
        or len(shape) != 2
        or any(
            isinstance(item, (bool, np.bool_))
            or not isinstance(item, (int, np.integer))
            or int(item) <= 0
            for item in shape
        )
    ):
        raise ValueError(
            "region_manifest.grid_shape must contain two positive integers"
        )
    _normalize_grid_metadata(
        manifest.get("grid_spacing_u"),
        manifest.get("grid_spacing_v"),
        manifest.get("grid_schema_version"),
    )
    _normalize_task_conditions(manifest["task_conditions"])
    _validate_file_hashes(manifest, files, "region_manifest")


def _validate_region_index(
    index: Mapping[str, Any],
    part_manifest: Mapping[str, Any],
    *,
    region_id: str | None = None,
) -> None:
    _require_fields(index, {"schema_version", "regions"}, "region_index")
    schema_version = _require_positive_integer(
        index["schema_version"], "region_index.schema_version"
    )
    if schema_version != REGION_TASK_SCHEMA_VERSION:
        raise ValueError(f"unsupported region index schema: {index['schema_version']}")
    regions = index["regions"]
    if not isinstance(regions, Mapping):
        raise ValueError("region_index.regions must be a mapping")
    declared = set(
        _validate_string_sequence(
            part_manifest["region_ids"], "part_manifest.region_ids", safe_ids=True
        )
    )
    for key, value in regions.items():
        indexed_id = _safe_id(key, "region_index region_id")
        if indexed_id not in declared:
            raise ValueError(f"region index contains undeclared region {indexed_id!r}")
        if not isinstance(value, Mapping):
            raise ValueError(f"region index entry {indexed_id!r} must be a mapping")
        _require_fields(value, {"path", "manifest_hash"}, f"region_index[{indexed_id!r}]")
        if value["path"] != f"regions/{indexed_id}":
            raise ValueError(f"region index path mismatch for {indexed_id!r}")
        if not isinstance(value["manifest_hash"], str) or not _SHA256.fullmatch(
            value["manifest_hash"]
        ):
            raise ValueError(f"region index manifest hash is invalid for {indexed_id!r}")
    if region_id is not None:
        if region_id not in declared:
            raise ValueError(f"part manifest does not declare region {region_id!r}")
        if region_id not in regions:
            raise ValueError(f"region index does not contain region {region_id!r}")


@dataclass(frozen=True)
class LoadedPart:
    directory: Path
    manifest: dict[str, Any]
    surface_cells: dict[str, np.ndarray]


@dataclass(frozen=True)
class LoadedRegion:
    directory: Path
    manifest: dict[str, Any]
    cells: dict[str, np.ndarray]
    grid: dict[str, np.ndarray]
    boundaries: dict[str, np.ndarray]
    entry_exit: dict[str, Any]


@dataclass(frozen=True)
class EpisodeRegionTask:
    part: LoadedPart
    region: LoadedRegion
    current_thickness: np.ndarray
    current_global_thickness: np.ndarray | None
    residual_underpaint_mask: np.ndarray
    forbidden_thickening_mask: np.ndarray
    repair: bool


def _load_part_payload(
    root: Path, part_id: str, *, validate_hashes: bool = True
) -> LoadedPart:
    """Load a committed part payload without consulting the mutable region index."""
    directory = root / part_id
    manifest = _manifest_with_contract_defaults(
        _read_json_object(directory / "part_manifest.json", "part_manifest")
    )
    _validate_part_manifest(manifest, part_id)
    mesh_file = _archive_filename(manifest["mesh_file"], "mesh_file")
    cells_file = _archive_filename(
        manifest["surface_cells_file"],
        "surface_cells_file",
        expected="global_surface_cells.npz",
    )
    if validate_hashes:
        if file_hash(directory / mesh_file) != manifest["mesh_hash"]:
            raise ValueError("part mesh hash mismatch")
        if file_hash(directory / cells_file) != manifest["file_hashes"][cells_file]:
            raise ValueError(f"part file hash mismatch: {cells_file}")
    with np.load(directory / cells_file, allow_pickle=False) as archive:
        cells = {name: archive[name].copy() for name in archive.files}
    _validate_part_arrays(cells)
    return LoadedPart(directory, manifest, cells)


def _load_region_payload(
    part: LoadedPart, region_id: str, *, validate_hashes: bool = True
) -> LoadedRegion:
    """Load region files without requiring part/index registration to be complete."""
    directory = part.directory / "regions" / region_id
    manifest = _manifest_with_contract_defaults(
        _read_json_object(directory / "region_manifest.json", "region_manifest")
    )
    _validate_region_manifest(manifest, part.manifest["part_id"], region_id)
    for binding in (
        "mesh_hash",
        "surface_cell_schema_version",
        "subdivision_config_hash",
    ):
        if manifest[binding] != part.manifest[binding]:
            raise ValueError(f"region-to-part binding mismatch: {binding}")
    require_matching_tcp_frame_contracts(part.manifest, manifest)
    require_matching_deposition_model_contracts(part.manifest, manifest)

    def load_npz(field: str) -> dict[str, np.ndarray]:
        relative = _archive_filename(manifest[field], field)
        if validate_hashes and file_hash(directory / relative) != manifest["file_hashes"][relative]:
            raise ValueError(f"region file hash mismatch: {relative}")
        with np.load(directory / relative, allow_pickle=False) as archive:
            return {name: archive[name].copy() for name in archive.files}

    cells = load_npz("cells_file")
    grid = load_npz("grid_file")
    boundaries = load_npz("boundaries_file")
    if tuple(manifest["grid_shape"]) != tuple(
        np.asarray(grid["global_cell_id_grid"]).shape
    ):
        raise ValueError("region manifest grid_shape does not match region_grid")
    entry_exit_file = _archive_filename(
        manifest["entry_exit_file"],
        "entry_exit_file",
        expected="entry_exit.json",
    )
    if (
        validate_hashes
        and file_hash(directory / entry_exit_file)
        != manifest["file_hashes"][entry_exit_file]
    ):
        raise ValueError(f"region file hash mismatch: {entry_exit_file}")
    entry_exit = _read_json_object(directory / entry_exit_file, "entry_exit")
    _validate_region_arrays(
        cells,
        grid,
        boundaries,
        part.surface_cells["global_cell_id"],
        part.surface_cells,
        manifest["neighbor_region_ids"],
    )
    _validate_entry_exit(entry_exit)
    return LoadedRegion(directory, manifest, cells, grid, boundaries, entry_exit)


def _ensure_region_registered(
    part: LoadedPart, region_id: str, manifest_path: Path
) -> None:
    """Complete the two-file registration, leaving the index as the commit marker."""
    part_manifest_path = part.directory / "part_manifest.json"
    part_manifest = _read_json_object(part_manifest_path, "part_manifest")
    _validate_part_manifest(part_manifest, part.manifest["part_id"])
    part_manifest["region_ids"] = sorted(
        set(part_manifest.get("region_ids", ())) | {region_id}
    )
    _validate_part_manifest(part_manifest, part.manifest["part_id"])

    index_path = part.directory / "region_index.json"
    index = (
        _read_json_object(index_path, "region_index")
        if index_path.exists()
        else {"schema_version": REGION_TASK_SCHEMA_VERSION, "regions": {}}
    )
    _validate_region_index(index, part_manifest)
    index.setdefault("regions", {})[region_id] = {
        "path": f"regions/{region_id}",
        "manifest_hash": file_hash(manifest_path),
    }
    _validate_region_index(index, part_manifest, region_id=region_id)

    # A declared-but-unindexed region is an explicitly recoverable transient state.
    # Publishing the index last makes it the registration commit marker.
    write_json_atomic(part_manifest_path, part_manifest)
    write_json_atomic(index_path, index)


class RegionTaskWriter:
    def __init__(self, root: str | Path = "planning_data/parts") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write_part(
        self,
        part_id: str,
        *,
        mesh_file: str | Path,
        surface_cells: Mapping[str, Any],
        coordinate_frame: str,
        length_unit: str = "m",
        surface_cell_schema_version: int = 1,
        subdivision_config_hash: str,
        region_ids: Sequence[str] = (),
        fixture_purpose: str | None = None,
        isaac_compatible: bool | None = None,
    ) -> Path:
        part_id = _safe_id(part_id, "part_id")
        coordinate_frame = str(coordinate_frame).strip()
        length_unit = str(length_unit).strip()
        subdivision_config_hash = str(subdivision_config_hash).strip()
        surface_cell_schema_version = _require_positive_integer(
            surface_cell_schema_version, "surface_cell_schema_version"
        )
        fixture_metadata = _normalize_fixture_metadata(
            fixture_purpose,
            isaac_compatible,
        )
        if not coordinate_frame or not length_unit or not subdivision_config_hash:
            raise ValueError(
                "coordinate_frame, length_unit, and subdivision_config_hash are required"
            )
        normalized_region_ids = sorted(
            set(
                _validate_string_sequence(
                    region_ids, "region_ids", safe_ids=True
                )
            )
        )
        mesh_source = Path(mesh_file)
        if not mesh_source.is_file():
            raise FileNotFoundError(mesh_source)
        values = _arrays(surface_cells)
        self.validate_before_write("part", surface_cells=values)
        directory = self.root / part_id
        mesh_name = _archive_filename(mesh_source.name, "mesh_file")
        if mesh_name.casefold() in _PART_RESERVED_NAMES:
            raise ValueError(
                f"mesh_file name {mesh_name!r} is reserved by the part archive"
            )
        mesh_target = directory / mesh_name
        source_hash = file_hash(mesh_source)
        manifest_path = directory / "part_manifest.json"
        if manifest_path.exists():
            existing = _load_part_payload(self.root, part_id)
            same_binding = (
                existing.manifest["mesh_file"] == mesh_name
                and existing.manifest["mesh_hash"] == source_hash
                and existing.manifest["coordinate_frame"] == coordinate_frame
                and existing.manifest["length_unit"] == length_unit
                and existing.manifest["surface_cell_schema_version"]
                == surface_cell_schema_version
                and existing.manifest["subdivision_config_hash"]
                == subdivision_config_hash
                and {
                    name: existing.manifest.get(name)
                    for name in fixture_metadata
                }
                == fixture_metadata
                and _array_mappings_equal(existing.surface_cells, values)
            )
            if not same_binding:
                raise FileExistsError(
                    f"part archive {part_id!r} already exists with different content"
                )
            updated = dict(existing.manifest)
            updated["region_ids"] = sorted(
                set(updated.get("region_ids", ()))
                | set(normalized_region_ids)
            )
            _validate_part_manifest(updated, part_id)
            index_path = directory / "region_index.json"
            recovered_index: dict[str, Any] | None = None
            if not index_path.exists():
                recovered_regions: dict[str, dict[str, str]] = {}
                recovery_part = LoadedPart(directory, updated, existing.surface_cells)
                for recovered_id in updated["region_ids"]:
                    recovered_manifest = (
                        directory
                        / "regions"
                        / recovered_id
                        / "region_manifest.json"
                    )
                    if recovered_manifest.exists():
                        _load_region_payload(recovery_part, recovered_id)
                        recovered_regions[recovered_id] = {
                            "path": f"regions/{recovered_id}",
                            "manifest_hash": file_hash(recovered_manifest),
                        }
                recovered_index = {
                    "schema_version": REGION_TASK_SCHEMA_VERSION,
                    "regions": recovered_regions,
                }
                _validate_region_index(recovered_index, updated)
            else:
                _validate_region_index(
                    _read_json_object(index_path, "region_index"), updated
                )
            write_json_atomic(manifest_path, updated)
            if recovered_index is not None:
                write_json_atomic(index_path, recovered_index)
            return directory
        directory.mkdir(parents=True, exist_ok=True)
        if mesh_target.resolve() != mesh_source.resolve():
            temporary = mesh_target.with_name(mesh_target.name + ".tmp")
            shutil.copy2(mesh_source, temporary)
            os.replace(temporary, mesh_target)
        if file_hash(mesh_target) != source_hash:
            raise ValueError("copied mesh hash mismatch")
        cells_path = write_npz_atomic(directory / "global_surface_cells.npz", **values)
        manifest = {
            "schema_version": REGION_TASK_SCHEMA_VERSION,
            "part_id": part_id,
            "mesh_file": mesh_name,
            "mesh_hash": source_hash,
            "coordinate_frame": coordinate_frame,
            "length_unit": length_unit,
            "surface_cells_file": cells_path.name,
            "region_ids": normalized_region_ids,
            "surface_cell_schema_version": surface_cell_schema_version,
            "subdivision_config_hash": subdivision_config_hash,
            **fixture_metadata,
            **canonical_tcp_frame_metadata(),
            **canonical_deposition_model_metadata(),
            "file_hashes": {cells_path.name: file_hash(cells_path)},
        }
        _validate_part_manifest(manifest, part_id)
        write_json_atomic(directory / "region_index.json", {"schema_version": REGION_TASK_SCHEMA_VERSION, "regions": {}})
        write_json_atomic(directory / "part_manifest.json", manifest)
        return directory

    def write_region(
        self,
        part_id: str,
        region_id: str,
        *,
        atom_ids: Sequence[str],
        base_type: str,
        modifiers: Sequence[str],
        neighbor_region_ids: Sequence[str],
        region_frame: Mapping[str, Any],
        cells: Mapping[str, Any],
        grid: Mapping[str, Any],
        boundaries: Mapping[str, Any],
        entry_exit: Mapping[str, Any],
        task_conditions: Mapping[str, Any] | None = None,
        grid_spacing_u: float | None = None,
        grid_spacing_v: float | None = None,
        grid_schema_version: int | None = None,
        manifest_metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        part_id = _safe_id(part_id, "part_id")
        region_id = _safe_id(region_id, "region_id")
        normalized_atom_ids = _validate_string_sequence(
            atom_ids, "atom_ids", require_nonempty=True
        )
        normalized_modifiers = _validate_string_sequence(modifiers, "modifiers")
        normalized_neighbors = _validate_string_sequence(
            neighbor_region_ids, "neighbor_region_ids", safe_ids=True
        )
        if region_id in normalized_neighbors:
            raise ValueError("a region must not list itself as a neighbor")
        base_type = str(base_type).strip()
        if not base_type:
            raise ValueError("base_type is required")
        normalized_frame = _validate_frame(region_frame, "region_frame")
        normalized_conditions = _normalize_task_conditions(task_conditions)
        grid_metadata = _normalize_grid_metadata(
            grid_spacing_u,
            grid_spacing_v,
            grid_schema_version,
        )
        normalized_manifest_metadata = (
            {} if manifest_metadata is None else _jsonable(manifest_metadata)
        )
        if not isinstance(normalized_manifest_metadata, Mapping):
            raise ValueError("manifest_metadata must be a mapping")
        reserved_manifest_fields = _REGION_MANIFEST_FIELDS | {
            "grid_spacing_u",
            "grid_spacing_v",
            "grid_schema_version",
            "tcp_frame_schema_version",
            "tcp_frame_contract_hash",
            "tcp_frame_source",
            "tcp_frame_physical_confirmation",
            "deposition_model_schema_version",
            "deposition_model_contract_hash",
            "deposition_model_source",
            "deposition_model_dtype",
            "deposition_accumulation_semantics",
            "deposition_max_thickness",
        }
        collisions = sorted(set(normalized_manifest_metadata).intersection(reserved_manifest_fields))
        if collisions:
            raise ValueError(f"manifest_metadata may not override reserved fields: {collisions}")
        part = _load_part_payload(self.root, part_id)
        cell_arrays = _arrays(cells)
        grid_arrays = _arrays(grid)
        boundary_arrays = _arrays(boundaries)
        self.validate_before_write(
            "region",
            cells=cell_arrays,
            grid=grid_arrays,
            boundaries=boundary_arrays,
            entry_exit=entry_exit,
            global_ids=part.surface_cells["global_cell_id"],
            global_surface_cells=part.surface_cells,
            neighbor_region_ids=normalized_neighbors,
            task_conditions=normalized_conditions,
        )
        directory = part.directory / "regions" / region_id
        manifest_path = directory / "region_manifest.json"
        if manifest_path.exists():
            existing = _load_region_payload(part, region_id)
            same_content = (
                existing.manifest["atom_ids"] == normalized_atom_ids
                and existing.manifest["base_type"] == base_type
                and existing.manifest["modifiers"] == normalized_modifiers
                and existing.manifest["neighbor_region_ids"]
                == normalized_neighbors
                and existing.manifest["region_frame"]
                == normalized_frame
                and _normalize_task_conditions(
                    existing.manifest.get("task_conditions")
                )
                == normalized_conditions
                and {
                    name: existing.manifest.get(name)
                    for name in grid_metadata
                }
                == grid_metadata
                and _array_mappings_equal(existing.cells, cell_arrays)
                and _array_mappings_equal(existing.grid, grid_arrays)
                and _array_mappings_equal(existing.boundaries, boundary_arrays)
                and existing.entry_exit == _jsonable(entry_exit)
                and {
                    name: existing.manifest.get(name)
                    for name in normalized_manifest_metadata
                }
                == dict(normalized_manifest_metadata)
            )
            if not same_content:
                raise FileExistsError(
                    f"region archive {part_id!r}/{region_id!r} already exists with different content"
                )
            _ensure_region_registered(part, region_id, manifest_path)
            return directory
        directory.mkdir(parents=True, exist_ok=True)
        paths = {
            "cells_file": write_npz_atomic(directory / "region_cells.npz", **cell_arrays),
            "grid_file": write_npz_atomic(directory / "region_grid.npz", **grid_arrays),
            "boundaries_file": write_npz_atomic(directory / "boundaries.npz", **boundary_arrays),
        }
        entry_path = write_json_atomic(directory / "entry_exit.json", _jsonable(entry_exit))
        paths["entry_exit_file"] = entry_path
        manifest = {
            "schema_version": REGION_TASK_SCHEMA_VERSION,
            "part_id": part_id,
            "region_id": region_id,
            "atom_ids": normalized_atom_ids,
            "base_type": base_type,
            "modifiers": normalized_modifiers,
            "neighbor_region_ids": normalized_neighbors,
            "region_frame": normalized_frame,
            "grid_shape": list(grid_arrays["global_cell_id_grid"].shape),
            **grid_metadata,
            "task_conditions": normalized_conditions,
            **{name: path.name for name, path in paths.items()},
            "mesh_hash": part.manifest["mesh_hash"],
            "surface_cell_schema_version": part.manifest["surface_cell_schema_version"],
            "subdivision_config_hash": part.manifest["subdivision_config_hash"],
            **canonical_tcp_frame_metadata(),
            **canonical_deposition_model_metadata(),
            **dict(normalized_manifest_metadata),
            "file_hashes": {path.name: file_hash(path) for path in paths.values()},
        }
        _validate_region_manifest(manifest, part_id, region_id)
        manifest_path = write_json_atomic(directory / "region_manifest.json", manifest)
        _ensure_region_registered(part, region_id, manifest_path)
        return directory

    def validate_before_write(self, artifact: str, **payload: Any) -> None:
        if artifact == "part":
            _validate_part_arrays(payload["surface_cells"])
            return
        if artifact == "region":
            _validate_region_arrays(
                payload["cells"],
                payload["grid"],
                payload["boundaries"],
                np.asarray(payload["global_ids"]),
                payload.get("global_surface_cells"),
                payload.get("neighbor_region_ids", ()),
            )
            _validate_entry_exit(payload["entry_exit"])
            _normalize_task_conditions(payload.get("task_conditions"))
            return
        raise ValueError(f"unsupported artifact type: {artifact!r}")


class RegionTaskLoader:
    def __init__(self, root: str | Path = "planning_data/parts") -> None:
        self.root = Path(root)

    def load_part(self, part_id: str, *, validate_hashes: bool = True) -> LoadedPart:
        part_id = _safe_id(part_id, "part_id")
        directory = self.root / part_id
        manifest = _manifest_with_contract_defaults(
            _read_json_object(directory / "part_manifest.json", "part_manifest")
        )
        _validate_part_manifest(manifest, part_id)
        index = _read_json_object(directory / "region_index.json", "region_index")
        _validate_region_index(index, manifest)
        if validate_hashes:
            self.validate_hashes(part_id)
        cells_file = _archive_filename(
            manifest["surface_cells_file"],
            "surface_cells_file",
            expected="global_surface_cells.npz",
        )
        with np.load(directory / cells_file, allow_pickle=False) as archive:
            cells = {name: archive[name].copy() for name in archive.files}
        _validate_part_arrays(cells)
        return LoadedPart(directory, manifest, cells)

    def load_region(self, part_id: str, region_id: str, *, validate_hashes: bool = True) -> LoadedRegion:
        part_id = _safe_id(part_id, "part_id")
        region_id = _safe_id(region_id, "region_id")
        part = self.load_part(part_id, validate_hashes=validate_hashes)
        index = _read_json_object(part.directory / "region_index.json", "region_index")
        _validate_region_index(index, part.manifest, region_id=region_id)
        directory = part.directory / "regions" / region_id
        manifest = _manifest_with_contract_defaults(
            _read_json_object(
                directory / "region_manifest.json", "region_manifest"
            )
        )
        _validate_region_manifest(manifest, part_id, region_id)
        for binding in (
            "mesh_hash",
            "surface_cell_schema_version",
            "subdivision_config_hash",
        ):
            if manifest[binding] != part.manifest[binding]:
                raise ValueError(f"region-to-part binding mismatch: {binding}")
        require_matching_tcp_frame_contracts(part.manifest, manifest)
        require_matching_deposition_model_contracts(part.manifest, manifest)
        neighbors = set(manifest["neighbor_region_ids"])
        declared = set(part.manifest["region_ids"])
        registered = set(index["regions"])
        dangling = sorted(neighbors.difference(declared & registered))
        if dangling:
            raise ValueError(
                f"region references undeclared or unregistered neighbors: {dangling}"
            )
        if validate_hashes:
            self.validate_hashes(part_id, region_id)

        def load_npz(field: str) -> dict[str, np.ndarray]:
            relative = _archive_filename(manifest[field], field)
            with np.load(directory / relative, allow_pickle=False) as archive:
                return {name: archive[name].copy() for name in archive.files}

        cells = load_npz("cells_file")
        grid = load_npz("grid_file")
        boundaries = load_npz("boundaries_file")
        if tuple(manifest["grid_shape"]) != tuple(
            np.asarray(grid["global_cell_id_grid"]).shape
        ):
            raise ValueError("region manifest grid_shape does not match region_grid")
        entry_exit_file = _archive_filename(
            manifest["entry_exit_file"],
            "entry_exit_file",
            expected="entry_exit.json",
        )
        entry_exit = _read_json_object(directory / entry_exit_file, "entry_exit")
        _validate_region_arrays(
            cells,
            grid,
            boundaries,
            part.surface_cells["global_cell_id"],
            part.surface_cells,
            manifest["neighbor_region_ids"],
        )
        _validate_entry_exit(entry_exit)
        return LoadedRegion(directory, manifest, cells, grid, boundaries, entry_exit)

    def validate_hashes(self, part_id: str, region_id: str | None = None) -> None:
        part_id = _safe_id(part_id, "part_id")
        if region_id is not None:
            region_id = _safe_id(region_id, "region_id")
        directory = self.root / part_id
        manifest = _manifest_with_contract_defaults(
            _read_json_object(directory / "part_manifest.json", "part_manifest")
        )
        _validate_part_manifest(manifest, part_id)
        mesh_file = _archive_filename(manifest["mesh_file"], "mesh_file")
        cells_file = _archive_filename(
            manifest["surface_cells_file"],
            "surface_cells_file",
            expected="global_surface_cells.npz",
        )
        if file_hash(directory / mesh_file) != manifest["mesh_hash"]:
            raise ValueError("part mesh hash mismatch")
        for relative in (cells_file,):
            expected = manifest["file_hashes"][relative]
            if file_hash(directory / relative) != expected:
                raise ValueError(f"part file hash mismatch: {relative}")
        index = _read_json_object(directory / "region_index.json", "region_index")
        _validate_region_index(index, manifest, region_id=region_id)
        if region_id is None:
            return
        region_directory = directory / "regions" / region_id
        region_manifest_path = region_directory / "region_manifest.json"
        region = _manifest_with_contract_defaults(
            _read_json_object(region_manifest_path, "region_manifest")
        )
        _validate_region_manifest(region, part_id, region_id)
        indexed_hash = index["regions"][region_id]["manifest_hash"]
        if file_hash(region_manifest_path) != indexed_hash:
            raise ValueError("region index manifest hash mismatch")
        for binding in ("mesh_hash", "surface_cell_schema_version", "subdivision_config_hash"):
            if region[binding] != manifest[binding]:
                raise ValueError(f"region-to-part binding mismatch: {binding}")
        require_matching_tcp_frame_contracts(manifest, region)
        require_matching_deposition_model_contracts(manifest, region)
        region_files = tuple(
            _archive_filename(region[field], field)
            for field in (
                "cells_file",
                "grid_file",
                "boundaries_file",
                "entry_exit_file",
            )
        )
        for relative in region_files:
            expected = region["file_hashes"][relative]
            if file_hash(region_directory / relative) != expected:
                raise ValueError(f"region file hash mismatch: {relative}")

    def build_episode_task(
        self,
        part_id: str,
        region_id: str,
        *,
        repair: bool = False,
        current_global_thickness: np.ndarray | None = None,
        minimum_thickness: float | None = None,
        residual_underpaint_mask: np.ndarray | None = None,
        forbidden_thickening_mask: np.ndarray | None = None,
    ) -> EpisodeRegionTask:
        if not repair and (
            residual_underpaint_mask is not None
            or forbidden_thickening_mask is not None
        ):
            raise ValueError("repair masks may only be supplied for repair tasks")
        part = self.load_part(part_id)
        region = self.load_region(part_id, region_id)
        task_conditions = _normalize_task_conditions(
            region.manifest["task_conditions"]
        )
        if minimum_thickness is None:
            minimum_thickness = float(task_conditions["h_min"])
        else:
            minimum_thickness = float(minimum_thickness)
        if (
            not np.isfinite(minimum_thickness)
            or minimum_thickness <= 0.0
            or minimum_thickness > float(task_conditions["h_max"])
        ):
            raise ValueError(
                "minimum_thickness must be finite, positive, and no greater than h_max"
            )
        shape = region.grid["global_cell_id_grid"].shape
        mapping = np.asarray(region.grid["global_cell_id_grid"], dtype=np.int64)
        valid = np.asarray(region.grid["valid_mask"], dtype=bool)
        if repair:
            if current_global_thickness is None:
                raise ValueError("repair tasks require current_global_thickness")
            global_values = np.asarray(current_global_thickness, dtype=np.float64)
            ids = np.asarray(part.surface_cells["global_cell_id"], dtype=np.int64)
            if global_values.shape != (len(ids),):
                raise ValueError("current_global_thickness must contain one value per part cell")
            if np.any(~np.isfinite(global_values)) or np.any(global_values < 0.0):
                raise ValueError(
                    "current_global_thickness must be finite and non-negative"
                )
            dense_index = {int(cell_id): index for index, cell_id in enumerate(ids)}
            current = np.zeros(shape, dtype=np.float64)
            for row, col in np.argwhere(valid):
                current[row, col] = global_values[dense_index[int(mapping[row, col])]]
        else:
            if current_global_thickness is not None:
                raise ValueError("normal region candidates must start at zero thickness")
            global_values = None
            current = np.zeros(shape, dtype=np.float64)
        target = np.asarray(region.grid["current_target_mask"], dtype=bool)
        forbidden = np.asarray(region.grid["hard_forbidden_mask"], dtype=bool)
        underpaint = target & (current < minimum_thickness)
        residual = (
            underpaint
            if residual_underpaint_mask is None
            else _require_binary_mask(
                "residual_underpaint_mask", residual_underpaint_mask, shape
            )
        )
        saturated = (
            valid & (current >= float(task_conditions["h_max"]))
            if repair
            else np.zeros(shape, dtype=bool)
        )
        required_forbidden = forbidden | saturated
        forbidden_thickening = (
            required_forbidden
            if forbidden_thickening_mask is None
            else _require_binary_mask(
                "forbidden_thickening_mask", forbidden_thickening_mask, shape
            )
        )
        if residual.shape != shape or forbidden_thickening.shape != shape:
            raise ValueError("repair masks must match the region grid shape")
        if np.any(residual & ~underpaint):
            raise ValueError(
                "residual_underpaint_mask must contain only currently underpainted target cells"
            )
        if np.any(required_forbidden & ~forbidden_thickening):
            raise ValueError(
                "forbidden_thickening_mask must include hard-forbidden and saturated cells"
            )
        if np.any(residual & forbidden_thickening):
            raise ValueError(
                "residual_underpaint_mask and forbidden_thickening_mask must not overlap"
            )
        return EpisodeRegionTask(
            part,
            region,
            current,
            None if global_values is None else global_values.copy(),
            residual,
            forbidden_thickening,
            repair,
        )
