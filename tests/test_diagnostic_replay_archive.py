from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from planning.archive_schema import file_hash
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG
from planning.deposition_kernel import recompute_thickness_exact
from planning.diagnostic_replay_archive import (
    DiagnosticReplayArchiveLoader,
    DiagnosticReplayArchiveWriter,
    compute_archive_hash,
    load_diagnostic_replay_archive,
)
from planning.execution_replay_contract import (
    M53_ACTUATOR_CONFIG,
    ExecutionReplayContract,
    build_m53_execution_replay_contract,
    require_execution_physical_replay,
)


CONTENT_FILES = (
    "manifest.json",
    "trajectory.npz",
    "thickness_online.npy",
    "thickness_offline_exact.npy",
    "metrics.json",
    "validation.json",
)


def _trajectory() -> dict[str, np.ndarray]:
    count = 3
    position = np.zeros((count, 3), dtype=np.float32)
    axis = np.tile(np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), (count, 1))
    request = np.asarray([False, True, False], dtype=bool)
    return {
        "absolute_joint_target": np.zeros((count, 5), dtype=np.float32),
        "actual_joint_state": np.zeros((count, 5), dtype=np.float32),
        "actual_joint_velocity": np.zeros((count, 5), dtype=np.float32),
        "expected_tcp_position": position.copy(),
        "actual_spray_tcp_position": position.copy(),
        "expected_spray_axis": axis.copy(),
        "actual_spray_axis": axis.copy(),
        "spray_request": request.copy(),
        "spray_enabled": request.copy(),
        "spray_effective": request.copy(),
        "affected_cell_count": np.asarray([0, 4, 0], dtype=np.int64),
        "step_dt": np.full(count, 0.02, dtype=np.float32),
        "timestamps": np.asarray([0.0, 0.02, 0.04], dtype=np.float32),
        "diagnostic_phase": np.asarray(
            ["home_off", "spray_line", "exit_off"]
        ),
    }


def _surface() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray(
        [
            [0.35, -0.01, -0.01],
            [0.35, -0.01, 0.01],
            [0.35, 0.01, -0.01],
            [0.35, 0.01, 0.01],
        ],
        dtype=np.float32,
    )
    normals = np.tile(
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), (len(positions), 1)
    )
    return positions, normals, np.ones(len(positions), dtype=bool)


def _contract(
    tmp_path: Path,
    trajectory: dict[str, np.ndarray] | None = None,
) -> ExecutionReplayContract:
    robot = tmp_path / "robot.usd"
    if not robot.exists():
        robot.write_bytes(b"local diagnostic robot USD")
    values = _trajectory() if trajectory is None else trajectory
    return build_m53_execution_replay_contract(
        trajectory=values,
        region_archive_hash="a" * 64,
        reset_joint_position=np.zeros(5),
        reset_joint_velocity=np.zeros(5),
        reset_tcp_position_world=values["expected_tcp_position"][0],
        reset_spray_axis_world=values["expected_spray_axis"][0],
        random_seed=20260723,
        robot_usd_path=robot,
    )


def _exact(trajectory: dict[str, np.ndarray]):
    positions, normals, valid = _surface()
    return recompute_thickness_exact(
        surface_positions=positions,
        surface_normals=normals,
        valid_cell_mask=valid,
        actual_spray_tcp_position=trajectory["actual_spray_tcp_position"],
        actual_spray_axis=trajectory["actual_spray_axis"],
        spray_enabled=trajectory["spray_enabled"],
        initial_thickness=np.zeros(len(positions), dtype=np.float32),
        step_dt=trajectory["step_dt"],
        deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(),
        device="cpu",
    )


def _write_archive(tmp_path: Path):
    trajectory = _trajectory()
    contract = _contract(tmp_path, trajectory)
    exact = _exact(trajectory)
    thickness = exact.final_thickness[0].cpu().numpy().reshape(2, 2)
    output = tmp_path / "diagnostic_archive"
    DiagnosticReplayArchiveWriter(output, contract).write(
        trajectory=trajectory,
        thickness_online=thickness,
        thickness_offline_exact=thickness.copy(),
        metrics={"status": "PASS", "spray_effective_count": 1},
        validation={"status": "PASS"},
        provenance={
            "source_m52_commit_sha": "m52-test",
            "source_m53_commit_sha": "m53-test",
            "source_output_directory": str((tmp_path / "source").resolve()),
            "part_id": "plane_fixture_001",
            "region_id": "region_001",
            "entry_id": "entry_001",
            "exit_id": "exit_right",
            "seed": 20260723,
        },
    )
    return output, contract, trajectory, thickness


def _refresh_integrity(directory: Path) -> None:
    records = {
        name: {
            "size_bytes": (directory / name).stat().st_size,
            "sha256": file_hash(directory / name),
        }
        for name in CONTENT_FILES
    }
    integrity = {
        "integrity_schema_version": "diagnostic_replay_integrity_v1",
        "content_files": records,
        "archive_hash": compute_archive_hash(records),
    }
    (directory / "integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_execution_contract_hash_is_canonical_and_deterministic(tmp_path) -> None:
    first = _contract(tmp_path)
    second = _contract(tmp_path)
    assert first.contract_hash == second.contract_hash
    assert len(first.contract_hash) == 64
    restored = ExecutionReplayContract.from_canonical_payload(first.canonical_payload())
    assert restored.contract_hash == first.contract_hash


def test_actuator_parameter_change_changes_execution_hash(tmp_path) -> None:
    contract = _contract(tmp_path)
    actuator = dict(M53_ACTUATOR_CONFIG)
    actuator["stiffness"] = float(actuator["stiffness"]) + 1.0
    assert replace(contract, actuator_config=actuator).contract_hash != contract.contract_hash


def test_physics_dt_change_changes_execution_hash(tmp_path) -> None:
    contract = _contract(tmp_path)
    changed = replace(contract, physics_dt_s=0.02, control_dt_s=0.04)
    assert changed.contract_hash != contract.contract_hash


def test_robot_usd_hash_change_changes_execution_hash(tmp_path) -> None:
    contract = _contract(tmp_path)
    assert replace(contract, robot_usd_sha256="b" * 64).contract_hash != contract.contract_hash


def test_plan_array_change_changes_execution_hash(tmp_path) -> None:
    first_values = _trajectory()
    second_values = {name: value.copy() for name, value in first_values.items()}
    second_values["absolute_joint_target"][1, 0] = np.float32(0.001)
    assert _contract(tmp_path, first_values).contract_hash != _contract(
        tmp_path, second_values
    ).contract_hash


def test_diagnostic_archive_round_trip_preserves_arrays_and_hash(tmp_path) -> None:
    output, contract, trajectory, thickness = _write_archive(tmp_path)
    first = load_diagnostic_replay_archive(output)
    second = load_diagnostic_replay_archive(output)
    assert first.archive_hash == second.archive_hash
    assert first.execution_contract.contract_hash == contract.contract_hash
    assert np.array_equal(first.thickness_online, thickness)
    assert np.array_equal(first.thickness_offline_exact, thickness)
    for name, expected in trajectory.items():
        assert first.trajectory[name].dtype == expected.dtype
        assert np.array_equal(first.trajectory[name], expected)


def test_array_tamper_is_rejected_even_if_file_integrity_is_refreshed(tmp_path) -> None:
    output, _, _, _ = _write_archive(tmp_path)
    with np.load(output / "trajectory.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    arrays["actual_joint_state"][1, 0] = np.float32(0.5)
    np.savez_compressed(output / "trajectory.npz", **arrays)
    _refresh_integrity(output)
    with pytest.raises(ValueError, match="array integrity mismatch"):
        DiagnosticReplayArchiveLoader(output).load()


def test_archive_content_cannot_be_silently_modified(tmp_path) -> None:
    output, _, _, _ = _write_archive(tmp_path)
    (output / "metrics.json").write_text('{"status":"changed"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="file integrity mismatch"):
        DiagnosticReplayArchiveLoader(output).load()


def test_global_planning_explicitly_rejects_diagnostic_archive(tmp_path) -> None:
    output, _, _, _ = _write_archive(tmp_path)
    with pytest.raises(ValueError, match="ineligible for global planning"):
        DiagnosticReplayArchiveLoader(output).load_for_global_planning()
    with pytest.raises(ValueError, match="ineligible for global planning"):
        DiagnosticReplayArchiveLoader(output).load().require_global_planning()


def test_physical_replay_accepts_compatible_diagnostic_archive(tmp_path) -> None:
    output, contract, _, _ = _write_archive(tmp_path)
    loaded = load_diagnostic_replay_archive(
        output,
        expected_execution_contract=contract,
        require_physical_replay=True,
    )
    assert loaded.manifest["eligible_for_physical_replay"] is True
    assert loaded.manifest["eligible_for_global_planning"] is False


def test_execution_contract_mismatch_rejects_physical_replay(tmp_path) -> None:
    output, contract, _, _ = _write_archive(tmp_path)
    actuator = dict(contract.actuator_config)
    actuator["damping"] = float(actuator["damping"]) + 1.0
    changed = replace(contract, actuator_config=actuator)
    with pytest.raises(ValueError, match="execution replay contract mismatch"):
        load_diagnostic_replay_archive(
            output,
            expected_execution_contract=changed,
            require_physical_replay=True,
        )


def test_legacy_execution_contract_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="legacy_unspecified"):
        require_execution_physical_replay({})

    output, _, _, _ = _write_archive(tmp_path)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("execution_replay_contract")
    manifest.pop("execution_replay_contract_schema_version")
    manifest.pop("execution_replay_contract_hash")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _refresh_integrity(output)
    with pytest.raises(ValueError, match="legacy_unspecified"):
        load_diagnostic_replay_archive(output, require_physical_replay=True)


def test_archive_offline_exact_recompute_is_cellwise_identical(tmp_path) -> None:
    output, _, _, _ = _write_archive(tmp_path)
    loaded = load_diagnostic_replay_archive(output)
    exact = _exact(loaded.trajectory)
    recomputed = exact.final_thickness[0].cpu().numpy().reshape(
        loaded.thickness_online.shape
    )
    error = recomputed - loaded.thickness_online
    assert float(np.sqrt(np.mean(error.astype(np.float64) ** 2))) <= 1.0e-7
    assert float(np.max(np.abs(error))) <= 1.0e-6
    assert np.array_equal(recomputed, loaded.thickness_online)
    assert np.array_equal(
        exact.spray_effective.cpu().numpy(),
        loaded.trajectory["spray_effective"],
    )
