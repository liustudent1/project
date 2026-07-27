from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from envs.project_paths import PROJECT_ROOT, REGION_ARCHIVE_ROOT
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.archive_schema import file_hash
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG
from planning.deposition_kernel import recompute_thickness_exact
from planning.full_region_kinematic_oracle import region_flat_masks
from planning.full_region_replay_archive import (
    FULL_REGION_CANDIDATE_KIND,
    FullRegionReplayArchiveLoader,
    FullRegionReplayArchiveWriter,
    M64_AUTHORITATIVE_SOURCE_DIRECTORY_NAME,
    M64_EXECUTION_REPLAY_CONTRACT_HASH,
    M64_HISTORIC_INCOMPATIBLE_EXECUTION_HASH,
    M64_PLAN_HASH,
    M64_REGION_HASH,
    M64_REJECTED_SOURCE_DIRECTORY_NAMES,
    M64_SOURCE_SEED,
    _ARCHIVE_FILE_ROLES,
    audit_m63b_authoritative_source,
    compute_full_region_archive_hash,
    load_full_region_replay_archive,
)


SOURCE = PROJECT_ROOT / "logs" / M64_AUTHORITATIVE_SOURCE_DIRECTORY_NAME


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    directory = tmp_path_factory.mktemp("m64") / "full_region_baseline_archive"
    FullRegionReplayArchiveWriter(directory).write(SOURCE)
    return directory


def _copy_archive(archive: Path, tmp_path: Path) -> Path:
    target = tmp_path / "archive_copy"
    shutil.copytree(archive, target)
    return target


def _refresh_integrity(directory: Path) -> None:
    records = {
        name: {
            "relative_path": name,
            "size_bytes": (directory / name).stat().st_size,
            "sha256": file_hash(directory / name),
            "role": role,
            "required": True,
        }
        for name, role in _ARCHIVE_FILE_ROLES.items()
    }
    integrity = {
        "integrity_schema_version": "full_region_baseline_integrity_v1",
        "required_files": records,
        "archive_hash": compute_full_region_archive_hash(records),
    }
    (directory / "integrity_manifest.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_authoritative_source_is_accepted_and_complete() -> None:
    audit = audit_m63b_authoritative_source(SOURCE)
    assert audit["status"] == "PASS"
    assert all(audit["checks"].values())


@pytest.mark.parametrize("name", sorted(M64_REJECTED_SOURCE_DIRECTORY_NAMES))
def test_early_non_authoritative_sources_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="non-authoritative early"):
        audit_m63b_authoritative_source(PROJECT_ROOT / "logs" / name)


def test_unrecognized_source_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only the authoritative"):
        audit_m63b_authoritative_source(tmp_path / "other_source")


def test_archive_round_trip_and_hash_are_stable(archive: Path) -> None:
    first = load_full_region_replay_archive(archive)
    second = load_full_region_replay_archive(archive)
    assert first.archive_hash == second.archive_hash
    assert len(first.archive_hash) == 64
    assert first.execution_contract.contract_hash == M64_EXECUTION_REPLAY_CONTRACT_HASH


def test_archive_hash_survives_directory_copy(archive: Path, tmp_path: Path) -> None:
    copied = _copy_archive(archive, tmp_path)
    assert load_full_region_replay_archive(copied).archive_hash == load_full_region_replay_archive(archive).archive_hash


def test_archive_does_not_persist_source_absolute_path(archive: Path) -> None:
    source_validation = json.loads((archive / "source_validation.json").read_text(encoding="utf-8"))
    encoded = json.dumps(source_validation, sort_keys=True)
    assert str(SOURCE.resolve()) not in encoded
    assert source_validation["authority_audit"]["source_directory_name"] == SOURCE.name


def test_command_and_source_actual_arrays_are_separated(archive: Path) -> None:
    loaded = load_full_region_replay_archive(archive)
    assert set(loaded.command_plan) == {
        "absolute_joint_targets", "expected_tcp_positions", "expected_spray_axes",
        "step_dt", "timestamps", "baseline_phase", "lane_index", "spray_request",
    }
    assert "actual_joint_positions" not in loaded.command_plan
    assert "actual_joint_positions" in loaded.source_rollout
    assert "absolute_joint_targets" not in loaded.source_rollout


def test_command_arrays_equal_frozen_source_commands(archive: Path) -> None:
    loaded = load_full_region_replay_archive(archive)
    with np.load(SOURCE / "spray_run_rollout.npz", allow_pickle=False) as source:
        assert np.array_equal(loaded.command_plan["absolute_joint_targets"], source["absolute_joint_target"])
        assert np.array_equal(loaded.command_plan["spray_request"], source["plan_spray_request"])
        assert np.array_equal(loaded.command_plan["timestamps"], source["timestamps"])
        assert np.array_equal(loaded.command_plan["step_dt"], source["step_dt"])
        assert np.array_equal(loaded.command_plan["baseline_phase"], source["baseline_phase"])
        assert np.array_equal(loaded.command_plan["lane_index"], source["lane_index"])


def test_source_actual_arrays_are_bitwise_preserved(archive: Path) -> None:
    loaded = load_full_region_replay_archive(archive)
    mapping = {
        "actual_joint_positions": "actual_joint_state",
        "actual_joint_velocities": "actual_joint_velocity",
        "actual_link5_positions": "actual_link5_position",
        "actual_link5_quat_xyzw": "actual_link5_quat_xyzw",
        "actual_tcp_positions": "actual_spray_tcp_position",
        "actual_spray_axes": "actual_spray_axis",
        "spray_enabled": "spray_enabled",
        "spray_effective": "spray_effective",
        "affected_cell_count": "affected_cell_count",
        "delta_thickness": "delta_thickness",
        "collision": "collision",
        "action_valid": "action_valid",
    }
    with np.load(SOURCE / "spray_run_rollout.npz", allow_pickle=False) as source:
        for archived_name, source_name in mapping.items():
            assert np.array_equal(loaded.source_rollout[archived_name], source[source_name])


def test_m6_contract_is_specific_and_uses_authoritative_seed(archive: Path) -> None:
    contract = load_full_region_replay_archive(archive).execution_contract
    assert contract.contract_hash == M64_EXECUTION_REPLAY_CONTRACT_HASH
    assert contract.contract_hash != M64_HISTORIC_INCOMPATIBLE_EXECUTION_HASH
    assert contract.random_seed == M64_SOURCE_SEED == 20260724


def test_archive_semantics_for_full_region_subtask(archive: Path) -> None:
    manifest = load_full_region_replay_archive(archive).manifest
    assert manifest["candidate_kind"] == FULL_REGION_CANDIDATE_KIND
    assert manifest["full_region_candidate"] is True
    assert manifest["full_part_coverage"] is False
    assert manifest["single_setup_full_part_feasible"] is False
    assert manifest["physical_confirmation_pending"] is True


def test_global_planning_and_rl_reference_are_rejected(archive: Path) -> None:
    loaded = load_full_region_replay_archive(archive)
    with pytest.raises(ValueError, match="ineligible for global planning"):
        loaded.require_global_planning()
    with pytest.raises(ValueError, match="ineligible as an RL reference"):
        loaded.require_rl_reference()


def test_compatible_physical_replay_is_accepted(archive: Path) -> None:
    loaded = load_full_region_replay_archive(archive)
    loaded.require_physical_replay()
    loaded.require_baseline_evaluation()
    assert loaded.manifest["physical_replay"] is True
    assert loaded.manifest["baseline_evaluation"] is True


def test_expected_archive_hash_mismatch_is_rejected(archive: Path) -> None:
    with pytest.raises(ValueError, match="unexpected full-region archive hash"):
        FullRegionReplayArchiveLoader(archive).load(expected_archive_hash="0" * 64)


def test_execution_contract_mismatch_is_rejected(archive: Path) -> None:
    loaded = load_full_region_replay_archive(archive)
    changed = loaded.execution_contract.__class__(
        **{**loaded.execution_contract.__dict__, "random_seed": 1}
    )
    with pytest.raises(ValueError, match="expected execution replay contract mismatch"):
        FullRegionReplayArchiveLoader(archive).load(expected_execution_contract=changed)


def test_missing_required_file_is_rejected(archive: Path, tmp_path: Path) -> None:
    copied = _copy_archive(archive, tmp_path)
    (copied / "command_plan.npz").unlink()
    with pytest.raises(FileNotFoundError, match="missing required archive file"):
        load_full_region_replay_archive(copied)


def test_file_tampering_is_rejected(archive: Path, tmp_path: Path) -> None:
    copied = _copy_archive(archive, tmp_path)
    (copied / "source_quality_metrics.json").write_text('{"status":"tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="archive file integrity mismatch"):
        load_full_region_replay_archive(copied)


def test_manifest_semantic_tamper_is_rejected_after_integrity_refresh(archive: Path, tmp_path: Path) -> None:
    copied = _copy_archive(archive, tmp_path)
    path = copied / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["global_planning_candidate"] = True
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _refresh_integrity(copied)
    with pytest.raises(ValueError, match="semantic contract mismatch"):
        load_full_region_replay_archive(copied)


def test_region_snapshot_tamper_is_rejected_after_integrity_refresh(archive: Path, tmp_path: Path) -> None:
    copied = _copy_archive(archive, tmp_path)
    path = copied / "region_task_snapshot.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    snapshot["region_archive_hash"] = "0" * 64
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _refresh_integrity(copied)
    with pytest.raises(ValueError, match="region task snapshot semantic mismatch"):
        load_full_region_replay_archive(copied)


def test_command_array_tamper_is_rejected_after_integrity_refresh(archive: Path, tmp_path: Path) -> None:
    copied = _copy_archive(archive, tmp_path)
    path = copied / "command_plan.npz"
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {name: loaded[name].copy() for name in loaded.files}
    arrays["absolute_joint_targets"][10, 0] += np.float32(0.001)
    np.savez_compressed(path, **arrays)
    _refresh_integrity(copied)
    with pytest.raises(ValueError, match="command array integrity mismatch"):
        load_full_region_replay_archive(copied)


def test_thickness_maps_are_cellwise_equal_to_source(archive: Path) -> None:
    loaded = load_full_region_replay_archive(archive)
    source_online = np.load(SOURCE / "thickness_online.npy", allow_pickle=False)
    source_offline = np.load(SOURCE / "thickness_offline_exact.npy", allow_pickle=False)
    assert np.array_equal(loaded.source_thickness_online, source_online)
    assert np.array_equal(loaded.source_thickness_offline_exact, source_offline)
    assert np.array_equal(loaded.source_thickness_online, loaded.source_thickness_offline_exact)


def test_archive_offline_exact_recompute_is_bitwise_equal(archive: Path) -> None:
    assert torch.cuda.is_available(), "M6.4 authoritative exact replay requires the source CUDA device"
    loaded = load_full_region_replay_archive(archive)
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id="plane_fixture_001",
        region_id="region_m6_reachable_001",
    )
    masks = region_flat_masks(task)
    result = recompute_thickness_exact(
        surface_positions=np.asarray(task.part.surface_cells["cell_center"], dtype=np.float32),
        surface_normals=np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float32),
        valid_cell_mask=masks["allowed"],
        actual_spray_tcp_position=loaded.source_rollout["actual_tcp_positions"],
        actual_spray_axis=loaded.source_rollout["actual_spray_axes"],
        spray_enabled=loaded.source_rollout["spray_enabled"],
        initial_thickness=np.zeros(1600, dtype=np.float32),
        step_dt=loaded.source_rollout["step_dt"],
        deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(),
        device="cuda:0",
    )
    recomputed = result.final_thickness[0].cpu().numpy().reshape(40, 40)
    assert np.array_equal(recomputed, loaded.source_thickness_online)
    assert np.array_equal(result.spray_effective.cpu().numpy(), loaded.source_rollout["spray_effective"])
    assert float(np.max(np.abs(recomputed - loaded.source_thickness_online))) == 0.0


def test_array_metadata_and_contract_hashes_are_recorded(archive: Path) -> None:
    manifest = load_full_region_replay_archive(archive).manifest
    assert manifest["plan_hash"] == M64_PLAN_HASH
    assert manifest["region_archive_hash"] == M64_REGION_HASH
    assert manifest["execution_replay_contract_hash"] == M64_EXECUTION_REPLAY_CONTRACT_HASH
    assert manifest["command_arrays"]["absolute_joint_targets"]["shape"] == [1623, 5]
    assert manifest["source_rollout_arrays"]["actual_tcp_positions"]["shape"] == [1623, 3]


def test_archive_validation_explicitly_stops_before_m7(archive: Path) -> None:
    validation = json.loads((archive / "archive_validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == "PASS"
    assert validation["m7_started"] is False
