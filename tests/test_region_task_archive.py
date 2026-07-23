from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from planning.deposition_contract import (
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)

from planning.region_task_archive import RegionTaskLoader, RegionTaskWriter
from scripts.build_region_tasks import build_from_spec


def _part_arrays(shape: tuple[int, int] = (4, 4)) -> dict[str, np.ndarray]:
    rows, cols = np.indices(shape)
    count = rows.size
    target = np.ones(count, dtype=bool)
    target[0] = False
    forbidden = np.zeros(count, dtype=bool)
    forbidden[0] = True
    return {
        "global_cell_id": np.arange(count, dtype=np.int64),
        "cell_center": np.column_stack(
            (cols.reshape(-1) * 0.01, np.zeros(count), rows.reshape(-1) * 0.01)
        ),
        "cell_normal": np.tile([1.0, 0.0, 0.0], (count, 1)),
        "cell_area": np.full(count, 1.0e-4),
        "mesh_face_id": np.arange(count, dtype=np.int64),
        "barycentric_coordinate": np.tile([1.0 / 3.0] * 3, (count, 1)),
        "physical_target_mask": target,
        "hard_forbidden_mask": forbidden,
    }


def _region_payload(shape: tuple[int, int] = (4, 4)) -> dict[str, object]:
    mapping = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
    valid = np.ones(shape, dtype=bool)
    target = np.ones(shape, dtype=bool)
    target[0, 0] = False
    forbidden = np.zeros(shape, dtype=bool)
    forbidden[0, 0] = True
    count = mapping.size
    cells = {
        "global_cell_ids": mapping.reshape(-1).copy(),
        "local_u": np.tile(np.arange(shape[1]), shape[0]) * 0.01,
        "local_v": np.repeat(np.arange(shape[0]), shape[1]) * 0.01,
        "local_height": np.zeros(count),
        "normal_xyz": np.tile([1.0, 0.0, 0.0], (count, 1)),
        "curvature": np.zeros((count, 2)),
        "boundary_distance": np.ones(count),
        "neighbor_region_id_per_cell": np.full(count, "", dtype="U16"),
        "modifier_bits": np.zeros(count, dtype=np.uint32),
    }
    grid = {
        "global_cell_id_grid": mapping,
        "valid_mask": valid,
        "current_target_mask": target,
        "neighbor_region_mask": np.zeros(shape, dtype=bool),
        "hard_forbidden_mask": forbidden,
        "artificial_seam_mask": np.zeros(shape, dtype=bool),
        "height_grid": np.zeros(shape),
        "normal_grid": np.tile([1.0, 0.0, 0.0], (*shape, 1)),
        "curvature_grid": np.zeros(shape),
        "boundary_distance_grid": np.ones(shape),
        "reachability_grid": np.ones(shape),
    }
    edge_ids = np.array([[0, 1, 2, 3]], dtype=np.int64)
    boundaries = {
        "boundary_id": np.array(["outer_0"]),
        "boundary_type": np.array(["outer_boundary"]),
        "global_cell_ids": edge_ids,
        "arc_length_s": np.array([[0.0, 0.01, 0.02, 0.03]]),
        "inward_distance": np.zeros_like(edge_ids, dtype=np.float64),
        "neighbor_region_id": np.array([""]),
    }
    entry_exit = {
        "entries": [
            {
                "entry_id": "entry_0",
                "spray_tcp_position": [0.0, 0.0, 0.0],
                "spray_axis": [1.0, 0.0, 0.0],
                "absolute_joint_state": [0.0] * 5,
                "scan_direction_ids": ["u_forward"],
                "reachable": True,
                "safety_margin": 0.10,
            }
        ],
        "exits": [
            {
                "exit_id": "exit_0",
                "spray_tcp_position": [0.03, 0.0, 0.0],
                "spray_axis": [1.0, 0.0, 0.0],
                "position_tolerance_m": 0.04,
                "direction_tolerance_deg": 10.0,
                "reachable": True,
                "connection_estimate": 0.2,
            },
            {
                "exit_id": "exit_1",
                "spray_tcp_position": [0.03, 0.0, 0.03],
                "spray_axis": [1.0, 0.0, 0.0],
                "position_tolerance_m": 0.04,
                "direction_tolerance_deg": 10.0,
                "reachable": True,
                "connection_estimate": 0.3,
            },
        ],
    }
    return {"cells": cells, "grid": grid, "boundaries": boundaries, "entry_exit": entry_exit}


def _write_region0(writer: RegionTaskWriter, payload: dict[str, object]) -> None:
    writer.write_region(
        "part0",
        "region0",
        atom_ids=["atom0"],
        base_type="plane",
        modifiers=[],
        neighbor_region_ids=[],
        region_frame={
            "origin": [0.0, 0.0, 0.0],
            "u": [0.0, 1.0, 0.0],
            "v": [0.0, 0.0, 1.0],
            "n": [1.0, 0.0, 0.0],
        },
        **payload,
    )


def _write_archive(tmp_path: Path) -> tuple[RegionTaskLoader, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = tmp_path / "part_mesh.obj"
    mesh.write_text("v 0 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n", encoding="utf-8")
    root = tmp_path / "planning_data" / "parts"
    writer = RegionTaskWriter(root)
    writer.write_part(
        "part0",
        mesh_file=mesh,
        surface_cells=_part_arrays(),
        coordinate_frame="robot_base",
        subdivision_config_hash="grid-4x4-cell-centered",
    )
    payload = _region_payload()
    _write_region0(writer, payload)
    return RegionTaskLoader(root), root / "part0"


def test_region_archive_creates_required_files_and_round_trips(tmp_path: Path) -> None:
    loader, part_dir = _write_archive(tmp_path)
    assert {
        "part_manifest.json",
        "part_mesh.obj",
        "global_surface_cells.npz",
        "region_index.json",
    }.issubset(path.name for path in part_dir.iterdir())
    region_dir = part_dir / "regions" / "region0"
    assert {
        "region_manifest.json",
        "region_cells.npz",
        "region_grid.npz",
        "boundaries.npz",
        "entry_exit.json",
    } == {path.name for path in region_dir.iterdir()}
    part = loader.load_part("part0")
    region = loader.load_region("part0", "region0")
    assert part.manifest["mesh_hash"] == region.manifest["mesh_hash"]
    assert part.manifest["deposition_model_schema_version"] == DEPOSITION_MODEL_SCHEMA_VERSION
    assert part.manifest["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    assert region.manifest["deposition_model_schema_version"] == DEPOSITION_MODEL_SCHEMA_VERSION
    assert region.manifest["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    assert "current_thickness" not in region.grid
    assert region.grid["global_cell_id_grid"].shape == (4, 4)
    assert region.manifest["grid_shape"] == [4, 4]
    assert region.manifest["task_conditions"]["target_thickness"] == 1.0
    assert region.manifest["task_conditions"]["exit_consecutive_steps"] == 3
    assert len(region.entry_exit["exits"]) == 2
    index = json.loads((part_dir / "region_index.json").read_text(encoding="utf-8"))
    assert set(index["regions"]) == {"region0"}


@pytest.mark.parametrize("interrupted_after", ("region_manifest", "region_index"))
def test_region_write_recovers_interrupted_registration(
    tmp_path: Path, interrupted_after: str
) -> None:
    loader, part_dir = _write_archive(tmp_path)
    index_path = part_dir / "region_index.json"
    part_manifest_path = part_dir / "part_manifest.json"
    if interrupted_after == "region_manifest":
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["regions"].pop("region0")
        index_path.write_text(json.dumps(index), encoding="utf-8")
    else:
        part_manifest = json.loads(part_manifest_path.read_text(encoding="utf-8"))
        part_manifest["region_ids"].remove("region0")
        part_manifest_path.write_text(json.dumps(part_manifest), encoding="utf-8")

    _write_region0(RegionTaskWriter(part_dir.parent), _region_payload())
    assert loader.load_region("part0", "region0").manifest["region_id"] == "region0"


def test_part_write_recovers_manifest_without_index(tmp_path: Path) -> None:
    loader, part_dir = _write_archive(tmp_path)
    (part_dir / "region_index.json").unlink()
    RegionTaskWriter(part_dir.parent).write_part(
        "part0",
        mesh_file=part_dir / "part_mesh.obj",
        surface_cells=_part_arrays(),
        coordinate_frame="robot_base",
        subdivision_config_hash="grid-4x4-cell-centered",
    )
    assert loader.load_part("part0").manifest["part_id"] == "part0"
    assert loader.load_region("part0", "region0").manifest["region_id"] == "region0"


def test_normal_episode_is_zero_and_repair_reads_global_thickness(tmp_path: Path) -> None:
    loader, _ = _write_archive(tmp_path)
    normal = loader.build_episode_task("part0", "region0")
    assert not normal.repair
    assert normal.current_global_thickness is None
    assert np.count_nonzero(normal.current_thickness) == 0
    global_thickness = np.linspace(0.0, 1.5, 16)
    repair = loader.build_episode_task(
        "part0",
        "region0",
        repair=True,
        current_global_thickness=global_thickness,
    )
    assert repair.repair
    assert np.array_equal(repair.current_thickness.reshape(-1), global_thickness)
    assert np.array_equal(
        repair.residual_underpaint_mask,
        repair.region.grid["current_target_mask"] & (repair.current_thickness < 0.8),
    )
    assert np.all(
        repair.forbidden_thickening_mask
        >= (
            repair.region.grid["hard_forbidden_mask"]
            | (repair.current_thickness >= 1.25)
        )
    )
    invalid_residual = repair.residual_underpaint_mask.copy()
    invalid_residual[-1, -1] = True
    with pytest.raises(ValueError, match="currently underpainted"):
        loader.build_episode_task(
            "part0",
            "region0",
            repair=True,
            current_global_thickness=global_thickness,
            residual_underpaint_mask=invalid_residual,
        )
    with pytest.raises(ValueError, match="hard-forbidden and saturated"):
        loader.build_episode_task(
            "part0",
            "region0",
            repair=True,
            current_global_thickness=global_thickness,
            forbidden_thickening_mask=np.zeros((4, 4), dtype=bool),
        )
    conflicting_forbidden = repair.region.grid["hard_forbidden_mask"].copy()
    conflicting_forbidden[1, 1] = True
    with pytest.raises(ValueError, match="must not overlap"):
        loader.build_episode_task(
            "part0",
            "region0",
            repair=True,
            current_global_thickness=np.zeros(16),
            forbidden_thickening_mask=conflicting_forbidden,
        )
    with pytest.raises(ValueError, match="must start at zero"):
        loader.build_episode_task(
            "part0",
            "region0",
            current_global_thickness=global_thickness,
        )


def test_loader_rejects_hash_tampering_and_dynamic_grid_state(tmp_path: Path) -> None:
    loader, part_dir = _write_archive(tmp_path)
    grid_path = part_dir / "regions" / "region0" / "region_grid.npz"
    grid_path.write_bytes(grid_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        loader.load_region("part0", "region0")

    payload = _region_payload()
    payload["grid"]["current_thickness"] = np.zeros((4, 4))
    with pytest.raises(ValueError, match="must not archive"):
        RegionTaskWriter(tmp_path / "other").validate_before_write(
            "region",
            **payload,
            global_ids=np.arange(16),
        )


@pytest.mark.parametrize(
    "reserved_name",
    (
        "part_manifest.json",
        "PART_MANIFEST.JSON",
        "region_index.json",
        "global_surface_cells.npz",
        "regions",
    ),
)
def test_part_writer_rejects_reserved_mesh_names(
    tmp_path: Path, reserved_name: str
) -> None:
    mesh = tmp_path / reserved_name
    mesh.write_text("v 0 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reserved"):
        RegionTaskWriter(tmp_path / "parts").write_part(
            "part0",
            mesh_file=mesh,
            surface_cells=_part_arrays(),
            coordinate_frame="robot_base",
            subdivision_config_hash="grid-4x4-cell-centered",
        )


def test_loader_rejects_region_manifest_identity_and_index_tampering(
    tmp_path: Path,
) -> None:
    loader, part_dir = _write_archive(tmp_path / "identity")
    manifest_path = part_dir / "regions" / "region0" / "region_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["region_id"] = "region_other"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="identity mismatch"):
        loader.load_region("part0", "region0")

    loader, part_dir = _write_archive(tmp_path / "index")
    index_path = part_dir / "region_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["regions"]["region0"]["manifest_hash"] = "0" * 64
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="region index manifest hash mismatch"):
        loader.load_region("part0", "region0")

    loader, part_dir = _write_archive(tmp_path / "binding")
    manifest_path = part_dir / "regions" / "region0" / "region_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["mesh_hash"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="region-to-part binding mismatch"):
        loader.load_region("part0", "region0", validate_hashes=False)


@pytest.mark.parametrize("required_field", ("grid_shape", "task_conditions"))
def test_loader_rejects_missing_region_manifest_task_fields(
    tmp_path: Path, required_field: str
) -> None:
    loader, part_dir = _write_archive(tmp_path)
    manifest_path = part_dir / "regions" / "region0" / "region_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop(required_field)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required fields"):
        loader.load_region("part0", "region0")


def test_loader_rejects_unhashed_manifest_file_pointer(tmp_path: Path) -> None:
    loader, part_dir = _write_archive(tmp_path)
    region_dir = part_dir / "regions" / "region0"
    original_grid = region_dir / "region_grid.npz"
    (region_dir / "unhashed_grid.npz").write_bytes(original_grid.read_bytes())
    manifest_path = region_dir / "region_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["grid_file"] = "unhashed_grid.npz"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="grid_file"):
        loader.load_region("part0", "region0")


@pytest.mark.parametrize(
    "invalid_ids",
    (
        np.arange(16, dtype=np.float64) + 0.25,
        np.arange(16, dtype=np.int64).reshape(16, 1),
    ),
)
def test_part_validation_rejects_noncanonical_global_ids(
    tmp_path: Path, invalid_ids: np.ndarray
) -> None:
    arrays = _part_arrays()
    arrays["global_cell_id"] = invalid_ids
    with pytest.raises(ValueError, match="one-dimensional integer"):
        RegionTaskWriter(tmp_path / "parts").validate_before_write(
            "part", surface_cells=arrays
        )


def test_region_validation_rejects_nan_entry_and_mask_semantic_conflicts(
    tmp_path: Path,
) -> None:
    part_arrays = _part_arrays()
    payload = _region_payload()
    payload["entry_exit"]["entries"][0]["spray_tcp_position"][0] = float("nan")
    with pytest.raises(ValueError, match="3D TCP position"):
        RegionTaskWriter(tmp_path / "nan").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
        )

    payload = _region_payload()
    payload["grid"]["neighbor_region_mask"][1, 1] = True
    with pytest.raises(ValueError, match="must not overlap"):
        RegionTaskWriter(tmp_path / "overlap").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
        )

    payload = _region_payload()
    payload["grid"]["current_target_mask"][0, 0] = True
    payload["grid"]["hard_forbidden_mask"][0, 0] = False
    with pytest.raises(ValueError, match="non-target part cells"):
        RegionTaskWriter(tmp_path / "part_semantics").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
        )


def test_region_validation_rejects_ambiguous_cells_and_undeclared_neighbors(
    tmp_path: Path,
) -> None:
    part_arrays = _part_arrays()
    payload = _region_payload()
    payload["grid"]["global_cell_id_grid"][1, 1] = 1
    with pytest.raises(ValueError, match="unique global cells"):
        RegionTaskWriter(tmp_path / "duplicate").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
            neighbor_region_ids=[],
        )

    payload = _region_payload()
    payload["cells"]["neighbor_region_id_per_cell"][1] = "region_other"
    with pytest.raises(ValueError, match="undeclared neighbors"):
        RegionTaskWriter(tmp_path / "neighbor").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
            neighbor_region_ids=[],
        )

    with pytest.raises(ValueError, match="must match"):
        RegionTaskWriter(tmp_path / "neighbor_mask").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
            neighbor_region_ids=["region_other"],
        )

    payload = _region_payload()
    payload["entry_exit"]["exits"][0]["connection_estimate"] = "unknown"
    with pytest.raises(ValueError, match="connection_estimate"):
        RegionTaskWriter(tmp_path / "connection").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
            neighbor_region_ids=[],
        )

    payload = _region_payload()
    payload["cells"]["local_height"] = np.full(16, "not-a-number")
    with pytest.raises(ValueError, match="numeric values"):
        RegionTaskWriter(tmp_path / "numeric").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
            neighbor_region_ids=[],
        )

    payload = _region_payload()
    payload["boundaries"] = {
        name: np.asarray(value).astype("S")
        if name in {"boundary_id", "boundary_type", "neighbor_region_id"}
        else value
        for name, value in payload["boundaries"].items()
    }
    RegionTaskWriter(tmp_path / "bytes").validate_before_write(
        "region",
        **payload,
        global_ids=part_arrays["global_cell_id"],
        global_surface_cells=part_arrays,
        neighbor_region_ids=[],
    )
    payload["boundaries"]["boundary_id"] = np.asarray([b""])
    with pytest.raises(ValueError, match="non-empty and unique"):
        RegionTaskWriter(tmp_path / "empty_boundary").validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
            neighbor_region_ids=[],
        )


@pytest.mark.parametrize("invalid_kind", ("no_valid", "no_target", "orphan_cell"))
def test_region_validation_rejects_empty_or_incomplete_grid(
    tmp_path: Path, invalid_kind: str
) -> None:
    part_arrays = _part_arrays()
    payload = _region_payload()
    if invalid_kind == "no_valid":
        payload["grid"]["valid_mask"][:] = False
        payload["grid"]["current_target_mask"][:] = False
        payload["grid"]["hard_forbidden_mask"][:] = False
    elif invalid_kind == "no_target":
        payload["grid"]["current_target_mask"][:] = False
    else:
        payload["grid"]["valid_mask"][-1, -1] = False
        payload["grid"]["current_target_mask"][-1, -1] = False
    with pytest.raises(ValueError):
        RegionTaskWriter(tmp_path / invalid_kind).validate_before_write(
            "region",
            **payload,
            global_ids=part_arrays["global_cell_id"],
            global_surface_cells=part_arrays,
            neighbor_region_ids=[],
        )


def test_loader_rejects_dangling_neighbor_reference(tmp_path: Path) -> None:
    mesh = tmp_path / "part_mesh.obj"
    mesh.write_text("v 0 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n", encoding="utf-8")
    root = tmp_path / "parts"
    writer = RegionTaskWriter(root)
    writer.write_part(
        "part0",
        mesh_file=mesh,
        surface_cells=_part_arrays(),
        coordinate_frame="robot_base",
        subdivision_config_hash="grid-4x4-cell-centered",
    )
    payload = _region_payload()
    payload["cells"]["neighbor_region_id_per_cell"][1] = "missing_region"
    payload["grid"]["current_target_mask"][0, 1] = False
    payload["grid"]["neighbor_region_mask"][0, 1] = True
    writer.write_region(
        "part0",
        "region0",
        atom_ids=["atom0"],
        base_type="plane",
        modifiers=[],
        neighbor_region_ids=["missing_region"],
        region_frame={
            "origin": [0.0, 0.0, 0.0],
            "u": [0.0, 1.0, 0.0],
            "v": [0.0, 0.0, 1.0],
            "n": [1.0, 0.0, 0.0],
        },
        **payload,
    )
    with pytest.raises(ValueError, match="undeclared or unregistered neighbors"):
        RegionTaskLoader(root).load_region("part0", "region0")


def test_repair_uses_noncontiguous_global_ids_and_rejects_invalid_state(
    tmp_path: Path,
) -> None:
    mesh = tmp_path / "part_mesh.obj"
    mesh.write_text("v 0 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n", encoding="utf-8")
    part_arrays = _part_arrays()
    noncontiguous_ids = np.arange(16, dtype=np.int64) * 10 + 100
    part_arrays["global_cell_id"] = noncontiguous_ids
    payload = _region_payload()
    payload["cells"]["global_cell_ids"] = noncontiguous_ids.copy()
    payload["grid"]["global_cell_id_grid"] = noncontiguous_ids.reshape(4, 4)
    payload["boundaries"]["global_cell_ids"] = noncontiguous_ids[:4].reshape(1, 4)
    root = tmp_path / "parts"
    writer = RegionTaskWriter(root)
    writer.write_part(
        "part0",
        mesh_file=mesh,
        surface_cells=part_arrays,
        coordinate_frame="robot_base",
        subdivision_config_hash="noncontiguous-grid",
    )
    writer.write_region(
        "part0",
        "region0",
        atom_ids=["atom0"],
        base_type="plane",
        modifiers=[],
        neighbor_region_ids=[],
        region_frame={
            "origin": [0.0, 0.0, 0.0],
            "u": [0.0, 1.0, 0.0],
            "v": [0.0, 0.0, 1.0],
            "n": [1.0, 0.0, 0.0],
        },
        **payload,
    )
    loader = RegionTaskLoader(root)
    global_thickness = np.linspace(0.0, 1.5, 16)
    repair = loader.build_episode_task(
        "part0",
        "region0",
        repair=True,
        current_global_thickness=global_thickness,
    )
    assert np.array_equal(repair.current_thickness.reshape(-1), global_thickness)
    with pytest.raises(ValueError, match="finite and non-negative"):
        loader.build_episode_task(
            "part0",
            "region0",
            repair=True,
            current_global_thickness=np.full(16, np.nan),
        )
    with pytest.raises(ValueError, match="repair masks"):
        loader.build_episode_task(
            "part0",
            "region0",
            residual_underpaint_mask=np.ones((4, 4), dtype=bool),
        )
    with pytest.raises(ValueError, match="no greater than h_max"):
        loader.build_episode_task(
            "part0",
            "region0",
            repair=True,
            current_global_thickness=global_thickness,
            minimum_thickness=1.3,
        )


def test_build_region_tasks_spec_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    mesh = source / "part_mesh.obj"
    mesh.write_text("v 0 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n", encoding="utf-8")
    np.savez(source / "global_surface_cells.npz", **_part_arrays())
    payload = _region_payload()
    np.savez(source / "region_cells.npz", **payload["cells"])
    np.savez(source / "region_grid.npz", **payload["grid"])
    np.savez(source / "boundaries.npz", **payload["boundaries"])
    (source / "entry_exit.json").write_text(
        json.dumps(payload["entry_exit"]), encoding="utf-8"
    )
    spec = {
        "part": {
            "part_id": "part0",
            "mesh_file": "part_mesh.obj",
            "surface_cells_file": "global_surface_cells.npz",
            "coordinate_frame": "robot_base",
            "length_unit": "m",
            "surface_cell_schema_version": 1,
            "subdivision_config_hash": "grid-4x4-cell-centered",
        },
        "regions": [
            {
                "region_id": "region0",
                "atom_ids": ["atom0"],
                "base_type": "plane",
                "region_frame": {
                    "origin": [0.0, 0.0, 0.0],
                    "u": [0.0, 1.0, 0.0],
                    "v": [0.0, 0.0, 1.0],
                    "n": [1.0, 0.0, 0.0],
                },
                "cells_file": "region_cells.npz",
                "grid_file": "region_grid.npz",
                "boundaries_file": "boundaries.npz",
                "entry_exit_file": "entry_exit.json",
                "task_conditions": {
                    "overpaint_curriculum": {
                        "smoke_2": {"mode": "hard_limit", "limit": 0.04}
                    }
                },
            }
        ],
    }
    spec_path = source / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    output_root = tmp_path / "planning_data" / "parts"
    build_from_spec(spec_path, output_root)
    loaded = RegionTaskLoader(output_root).build_episode_task("part0", "region0")
    assert loaded.region.grid["global_cell_id_grid"].shape == (4, 4)
    assert not np.any(loaded.current_thickness)
    curriculum = loaded.region.manifest["task_conditions"]["overpaint_curriculum"]
    assert curriculum["smoke_2"]["limit"] == 0.04
    assert curriculum["stable"]["limit"] == 0.02

    spec["regions"][0]["task_conditions"] = {
        "forbidden_deposition_ratio_limit": 1.1
    }
    invalid_spec_path = source / "invalid_spec.json"
    invalid_spec_path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        build_from_spec(invalid_spec_path, tmp_path / "invalid_parts")
