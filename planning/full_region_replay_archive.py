"""Immutable full-region baseline archive for Gate M6.4 replay."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Mapping
import uuid

import numpy as np

from envs.project_paths import REGION_ARCHIVE_ROOT, ROBOT_USD_PATH
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.tool_frames import (
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_PHYSICAL_CONFIRMATION,
    TCP_FRAME_SCHEMA_VERSION,
)
from planning.actuated_diagnostic import array_sha256
from planning.archive_schema import file_hash
from planning.deposition_contract import (
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)
from planning.execution_replay_contract import (
    M53_ACTUATOR_CONFIG,
    M53_CONTROL_DECIMATION,
    M53_CONTROL_DT_S,
    M53_LINK5_BODY_INDEX,
    M53_PHYSICS_DT_S,
    M53_PHYSX_DETERMINISM_SETTINGS,
    M53_ROBOT_PRIM_PATH,
    ExecutionReplayContract,
    build_m53_execution_replay_contract,
    require_execution_physical_replay,
)


FULL_REGION_ARCHIVE_SCHEMA_VERSION = "full_region_baseline_replay_archive_v1"
FULL_REGION_INTEGRITY_SCHEMA_VERSION = "full_region_baseline_integrity_v1"
FULL_REGION_CANDIDATE_KIND = "rule_based_full_region_baseline"
M64_AUTHORITATIVE_SOURCE_DIRECTORY_NAME = "gate_m63b_20260724_165853"
M64_REJECTED_SOURCE_DIRECTORY_NAMES = frozenset(
    {"gate_m63b_20260724_163107", "gate_m63b_20260724_163755"}
)
M64_SOURCE_SEED = 20260724
M64_PLAN_HASH = "5fe7b5eaaa61a2e325f467522bddc42e1e345da52839e739c0fa70c2b08f3f94"
M64_REGION_HASH = "96753feeeb0c6aabab4c5abfec7157a66aa8b82380328c250c3efad8f6c3236b"
M64_EXECUTION_REPLAY_CONTRACT_HASH = "e97a3db62b93d3d79e82c8c50cf7ef9ed5355ca2e73134d65b93bb2df58436bc"
M64_HISTORIC_INCOMPATIBLE_EXECUTION_HASH = "b796dd1ebb985c2b08e80ddb2b882f931ce45158ce82207998a7b74ad7c89d88"

_SOURCE_REQUIRED = (
    "spray_run_rollout.npz",
    "thickness_online.npy",
    "thickness_offline_exact.npy",
    "quality_metrics.json",
    "m63b_validation.json",
    "error_scan.json",
    "input_integrity.json",
    "boundary_deposition_signature.npz",
    "same_step_tracking_metrics.json",
    "one_step_lag_tracking_metrics.json",
    "lane_metrics.csv",
    "turn_metrics.csv",
    "settle_metrics.csv",
)

_ARCHIVE_FILE_ROLES = {
    "manifest.json": "archive_manifest",
    "command_plan.npz": "replay_commands",
    "source_rollout.npz": "reference_only_actual_rollout",
    "source_thickness_online.npy": "reference_online_thickness",
    "source_thickness_offline_exact.npy": "reference_offline_exact_thickness",
    "source_quality_metrics.json": "reference_quality",
    "source_tracking_metrics.json": "reference_tracking",
    "boundary_deposition_signature.npz": "reference_boundary_signature",
    "region_task_snapshot.json": "region_contract_snapshot",
    "contract_snapshot.json": "execution_contract_snapshot",
    "environment_snapshot.json": "runtime_environment_snapshot",
    "source_validation.json": "authoritative_source_validation",
    "archive_validation.json": "post_write_archive_validation",
}

_COMMAND_DTYPES = {
    "absolute_joint_targets": np.dtype(np.float32),
    "expected_tcp_positions": np.dtype(np.float32),
    "expected_spray_axes": np.dtype(np.float32),
    "step_dt": np.dtype(np.float32),
    "timestamps": np.dtype(np.float32),
    "baseline_phase": None,
    "lane_index": np.dtype(np.int32),
    "spray_request": np.dtype(np.bool_),
}

_SOURCE_ROLLOUT_DTYPES = {
    "actual_joint_positions": np.dtype(np.float32),
    "actual_joint_velocities": np.dtype(np.float32),
    "actual_link5_positions": np.dtype(np.float32),
    "actual_link5_quat_xyzw": np.dtype(np.float32),
    "actual_tcp_positions": np.dtype(np.float32),
    "actual_spray_axes": np.dtype(np.float32),
    "spray_request": np.dtype(np.bool_),
    "spray_enabled": np.dtype(np.bool_),
    "spray_effective": np.dtype(np.bool_),
    "affected_cell_count": np.dtype(np.int64),
    "delta_thickness": np.dtype(np.float32),
    "collision": np.dtype(np.bool_),
    "action_valid": np.dtype(np.bool_),
    "step_dt": np.dtype(np.float32),
    "timestamps": np.dtype(np.float32),
    "baseline_phase": None,
    "lane_index": np.dtype(np.int32),
}


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path.name}")
    return value


def _array_record(value: np.ndarray) -> dict[str, object]:
    array = np.asarray(value)
    return {
        "dtype": array.dtype.str,
        "dtype_name": str(array.dtype),
        "shape": list(array.shape),
        "c_contiguous": bool(array.flags.c_contiguous),
        "f_contiguous": bool(array.flags.f_contiguous),
        "sha256": array_sha256(array),
        "finite": bool(np.isfinite(array).all()) if np.issubdtype(array.dtype, np.number) else True,
    }


def compute_full_region_archive_hash(records: Mapping[str, Mapping[str, object]]) -> str:
    normalized = {
        str(name): {
            "sha256": str(record["sha256"]).lower(),
            "size_bytes": int(record["size_bytes"]),
            "role": str(record["role"]),
            "required": bool(record["required"]),
        }
        for name, record in sorted(records.items())
    }
    return hashlib.sha256(_json_bytes({"required_files": normalized})).hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        return {name: loaded[name].copy() for name in loaded.files}


def _validate_arrays(
    values: Mapping[str, np.ndarray], expected: Mapping[str, np.dtype | None], *, label: str,
) -> dict[str, np.ndarray]:
    if set(values) != set(expected):
        raise ValueError(f"{label} array set mismatch")
    arrays = {name: np.asarray(values[name]) for name in expected}
    lengths = {len(value) for value in arrays.values()}
    if lengths != {1623}:
        raise ValueError(f"{label} must contain exactly 1623 steps")
    for name, dtype in expected.items():
        array = arrays[name]
        if dtype is not None and array.dtype != dtype:
            raise ValueError(f"{label}.{name} dtype mismatch: {array.dtype}")
        if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
            raise ValueError(f"{label}.{name} contains NaN/Inf")
    return arrays


def audit_m63b_authoritative_source(source_directory: str | Path) -> dict[str, object]:
    source = Path(source_directory).resolve()
    if source.name in M64_REJECTED_SOURCE_DIRECTORY_NAMES:
        raise ValueError("non-authoritative early M6.3B source is rejected")
    if source.name != M64_AUTHORITATIVE_SOURCE_DIRECTORY_NAME:
        raise ValueError("M6.4 accepts only the authoritative M6.3B source directory")
    missing = [name for name in _SOURCE_REQUIRED if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"authoritative M6.3B source is incomplete: {missing}")
    validation = _read_json(source / "m63b_validation.json")
    error_scan = _read_json(source / "error_scan.json")
    integrity = _read_json(source / "input_integrity.json")
    checks = {
        "validation_pass": validation.get("status") == "PASS",
        "recommendation_allow_m64": validation.get("recommendation") == "allow_m64",
        "error_scan_pass": error_scan.get("status") == "PASS",
        "completed_steps": validation.get("completed_steps") == 1623,
        "deposition_updates": validation.get("deposition_update_count") == 1623,
        "region_id": integrity.get("region_id") == "region_m6_reachable_001",
        "region_hash": integrity.get("region_archive_hash") == M64_REGION_HASH,
        "plan_hash": integrity.get("plan_hash") == M64_PLAN_HASH,
        "no_m64_started": validation.get("m64_started") is False,
    }
    if not all(checks.values()):
        raise ValueError(f"M6.3B source authority mismatch: {checks}")
    return {
        "status": "PASS",
        "source_directory": str(source),
        "checks": checks,
        "source_files": {
            name: {
                "size_bytes": (source / name).stat().st_size,
                "sha256": file_hash(source / name),
            }
            for name in _SOURCE_REQUIRED
        },
        "source_validation_sha256": file_hash(source / "m63b_validation.json"),
    }


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def source_arrays(source_directory: str | Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    source = Path(source_directory).resolve()
    rollout = _load_npz(source / "spray_run_rollout.npz")
    command = _validate_arrays(
        {
            "absolute_joint_targets": rollout["absolute_joint_target"],
            "expected_tcp_positions": rollout["expected_tcp_position"],
            "expected_spray_axes": rollout["expected_spray_axis"],
            "step_dt": rollout["step_dt"],
            "timestamps": rollout["timestamps"],
            "baseline_phase": rollout["baseline_phase"],
            "lane_index": rollout["lane_index"],
            "spray_request": rollout["plan_spray_request"],
        },
        _COMMAND_DTYPES,
        label="command_plan",
    )
    reference = _validate_arrays(
        {
            "actual_joint_positions": rollout["actual_joint_state"],
            "actual_joint_velocities": rollout["actual_joint_velocity"],
            "actual_link5_positions": rollout["actual_link5_position"],
            "actual_link5_quat_xyzw": rollout["actual_link5_quat_xyzw"],
            "actual_tcp_positions": rollout["actual_spray_tcp_position"],
            "actual_spray_axes": rollout["actual_spray_axis"],
            "spray_request": rollout["spray_request"],
            "spray_enabled": rollout["spray_enabled"],
            "spray_effective": rollout["spray_effective"],
            "affected_cell_count": rollout["affected_cell_count"],
            "delta_thickness": rollout["delta_thickness"],
            "collision": rollout["collision"],
            "action_valid": rollout["action_valid"],
            "step_dt": rollout["step_dt"],
            "timestamps": rollout["timestamps"],
            "baseline_phase": rollout["baseline_phase"],
            "lane_index": rollout["lane_index"],
        },
        _SOURCE_ROLLOUT_DTYPES,
        label="source_rollout",
    )
    if not np.array_equal(command["spray_request"], reference["spray_request"]):
        raise ValueError("source request differs from frozen command request")
    return command, reference


def build_m64_execution_contract(
    command: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray], task: RectangularRegionTaskSpec,
) -> ExecutionReplayContract:
    trajectory = {
        "absolute_joint_target": command["absolute_joint_targets"],
        "timestamps": command["timestamps"],
        "diagnostic_phase": command["baseline_phase"],
        "spray_request": command["spray_request"],
        "step_dt": command["step_dt"],
    }
    contract = build_m53_execution_replay_contract(
        trajectory=trajectory,
        region_archive_hash=task.region_archive_hash,
        reset_joint_position=command["absolute_joint_targets"][0],
        reset_joint_velocity=np.zeros(5, dtype=np.float32),
        reset_tcp_position_world=reference["actual_tcp_positions"][0],
        reset_spray_axis_world=reference["actual_spray_axes"][0],
        random_seed=M64_SOURCE_SEED,
        simulation_device="cuda:0",
        robot_usd_path=ROBOT_USD_PATH,
    )
    if contract.contract_hash != M64_EXECUTION_REPLAY_CONTRACT_HASH:
        raise ValueError(
            "M6 execution contract mismatch: "
            f"expected={M64_EXECUTION_REPLAY_CONTRACT_HASH} actual={contract.contract_hash}"
        )
    if contract.contract_hash == M64_HISTORIC_INCOMPATIBLE_EXECUTION_HASH:
        raise ValueError("historic M5 execution contract cannot label an M6 archive")
    return contract


@dataclass(frozen=True)
class LoadedFullRegionReplayArchive:
    directory: Path
    manifest: dict[str, object]
    integrity: dict[str, object]
    execution_contract: ExecutionReplayContract
    command_plan: dict[str, np.ndarray]
    source_rollout: dict[str, np.ndarray]
    source_thickness_online: np.ndarray
    source_thickness_offline_exact: np.ndarray

    @property
    def archive_hash(self) -> str:
        return str(self.integrity["archive_hash"])

    def require_physical_replay(self) -> None:
        if self.manifest.get("physical_replay") is not True:
            raise ValueError("full-region archive is not eligible for physical replay")
        require_execution_physical_replay(self.execution_contract)

    def require_baseline_evaluation(self) -> None:
        if self.manifest.get("baseline_evaluation") is not True:
            raise ValueError("full-region archive is ineligible for baseline evaluation")

    def require_global_planning(self) -> None:
        raise ValueError("rule-based full-region baseline is ineligible for global planning")

    def require_rl_reference(self) -> None:
        raise ValueError("rule-based full-region baseline is ineligible as an RL reference")


class FullRegionReplayArchiveWriter:
    def __init__(self, output_directory: str | Path) -> None:
        self.output_directory = Path(output_directory).resolve()

    def write(self, source_directory: str | Path) -> Path:
        source = Path(source_directory).resolve()
        audit = audit_m63b_authoritative_source(source)
        command, reference = source_arrays(source)
        task = RectangularRegionTaskSpec(
            archive_root=REGION_ARCHIVE_ROOT,
            part_id="plane_fixture_001",
            region_id="region_m6_reachable_001",
        )
        contract = build_m64_execution_contract(command, reference, task)
        if self.output_directory.exists():
            raise FileExistsError(f"refusing to overwrite archive: {self.output_directory}")
        staging = self.output_directory.with_name(
            f".{self.output_directory.name}.staging-{uuid.uuid4().hex}"
        )
        staging.mkdir(parents=True)
        try:
            np.savez_compressed(staging / "command_plan.npz", **command)
            np.savez_compressed(staging / "source_rollout.npz", **reference)
            shutil.copy2(source / "thickness_online.npy", staging / "source_thickness_online.npy")
            shutil.copy2(source / "thickness_offline_exact.npy", staging / "source_thickness_offline_exact.npy")
            shutil.copy2(source / "quality_metrics.json", staging / "source_quality_metrics.json")
            shutil.copy2(source / "boundary_deposition_signature.npz", staging / "boundary_deposition_signature.npz")
            tracking = {
                "same_step": _read_json(source / "same_step_tracking_metrics.json"),
                "one_step_lag": _read_json(source / "one_step_lag_tracking_metrics.json"),
                "lanes": _csv_rows(source / "lane_metrics.csv"),
                "turns": _csv_rows(source / "turn_metrics.csv"),
                "settles": _csv_rows(source / "settle_metrics.csv"),
            }
            _write_json(staging / "source_tracking_metrics.json", tracking)
            archive_audit = {
                name: value for name, value in audit.items() if name != "source_directory"
            }
            archive_audit["source_directory_name"] = source.name
            _write_json(staging / "source_validation.json", {
                "authority_audit": archive_audit,
                "m63b_validation": _read_json(source / "m63b_validation.json"),
                "error_scan": _read_json(source / "error_scan.json"),
            })
            _write_json(staging / "region_task_snapshot.json", {
                "part_id": task.part_id,
                "region_id": task.region_id,
                "region_archive_hash": task.region_archive_hash,
                "grid_shape": list(task.grid_shape),
                "task_scope": task.region.manifest.get("task_scope"),
                "full_part_coverage": task.region.manifest.get("full_part_coverage"),
                "single_setup_full_part_feasible": task.region.manifest.get("single_setup_full_part_feasible"),
            })
            _write_json(staging / "contract_snapshot.json", {
                "execution_replay_contract": contract.canonical_payload(),
                "execution_replay_contract_hash": contract.contract_hash,
                "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
                "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
                "deposition_model_schema_version": DEPOSITION_MODEL_SCHEMA_VERSION,
                "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
            })
            _write_json(staging / "environment_snapshot.json", {
                "seed": M64_SOURCE_SEED,
                "device": contract.simulation_device,
                "physics_dt_s": M53_PHYSICS_DT_S,
                "control_decimation": M53_CONTROL_DECIMATION,
                "control_dt_s": M53_CONTROL_DT_S,
                "robot_usd_canonical_path": str(ROBOT_USD_PATH.resolve()),
                "robot_usd_sha256": contract.robot_usd_sha256,
                "robot_prim_path": M53_ROBOT_PRIM_PATH,
                "link5_body_index": M53_LINK5_BODY_INDEX,
                "actuator_config": M53_ACTUATOR_CONFIG,
                "physx_determinism_settings": M53_PHYSX_DETERMINISM_SETTINGS,
            })
            manifest = {
                "archive_schema_version": FULL_REGION_ARCHIVE_SCHEMA_VERSION,
                "candidate_kind": FULL_REGION_CANDIDATE_KIND,
                "full_region_candidate": True,
                "full_part_coverage": False,
                "single_setup_full_part_feasible": False,
                "baseline_evaluation": True,
                "global_planning_candidate": False,
                "rl_reference": False,
                "bc_training_data": False,
                "physical_replay": True,
                "real_robot_confirmed": False,
                "simulation_canonical": True,
                "physical_confirmation_pending": not TCP_FRAME_PHYSICAL_CONFIRMATION,
                "source_directory_name": source.name,
                "source_validation_sha256": audit["source_validation_sha256"],
                "part_id": task.part_id,
                "region_id": task.region_id,
                "region_archive_hash": task.region_archive_hash,
                "plan_hash": M64_PLAN_HASH,
                "execution_replay_contract_schema_version": contract.schema_version,
                "execution_replay_contract_hash": contract.contract_hash,
                "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
                "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
                "deposition_model_schema_version": DEPOSITION_MODEL_SCHEMA_VERSION,
                "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
                "command_arrays": {name: _array_record(value) for name, value in command.items()},
                "source_rollout_arrays": {name: _array_record(value) for name, value in reference.items()},
            }
            _write_json(staging / "manifest.json", manifest)
            _write_json(staging / "archive_validation.json", {
                "status": "PASS",
                "authoritative_source": True,
                "command_source_actual_separated": True,
                "physical_replay_allowed": True,
                "global_planning_allowed": False,
                "rl_reference_allowed": False,
                "m7_started": False,
            })
            records = {
                name: {
                    "relative_path": name,
                    "size_bytes": (staging / name).stat().st_size,
                    "sha256": file_hash(staging / name),
                    "role": role,
                    "required": True,
                }
                for name, role in _ARCHIVE_FILE_ROLES.items()
            }
            integrity = {
                "integrity_schema_version": FULL_REGION_INTEGRITY_SCHEMA_VERSION,
                "required_files": records,
                "archive_hash": compute_full_region_archive_hash(records),
            }
            _write_json(staging / "integrity_manifest.json", integrity)
            os.replace(staging, self.output_directory)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        loaded = FullRegionReplayArchiveLoader(self.output_directory).load()
        loaded.require_physical_replay()
        return loaded.directory


class FullRegionReplayArchiveLoader:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve()

    def load(
        self,
        *,
        expected_archive_hash: str | None = None,
        expected_execution_contract: ExecutionReplayContract | None = None,
        verify_robot_usd: bool = True,
    ) -> LoadedFullRegionReplayArchive:
        integrity_path = self.directory / "integrity_manifest.json"
        if not integrity_path.is_file():
            raise FileNotFoundError("missing required integrity_manifest.json")
        integrity = _read_json(integrity_path)
        if integrity.get("integrity_schema_version") != FULL_REGION_INTEGRITY_SCHEMA_VERSION:
            raise ValueError("full-region integrity schema mismatch")
        records = integrity.get("required_files")
        if not isinstance(records, Mapping) or set(records) != set(_ARCHIVE_FILE_ROLES):
            raise ValueError("full-region required file manifest mismatch")
        for name, record in records.items():
            path = self.directory / name
            if not path.is_file():
                raise FileNotFoundError(f"missing required archive file: {name}")
            if path.stat().st_size != int(record["size_bytes"]) or file_hash(path) != record["sha256"]:
                raise ValueError(f"archive file integrity mismatch: {name}")
            if record.get("role") != _ARCHIVE_FILE_ROLES[name] or record.get("required") is not True:
                raise ValueError(f"archive role/required mismatch: {name}")
        archive_hash = compute_full_region_archive_hash(records)
        if archive_hash != integrity.get("archive_hash"):
            raise ValueError("full-region archive hash mismatch")
        if expected_archive_hash is not None and archive_hash != expected_archive_hash:
            raise ValueError("unexpected full-region archive hash")
        manifest = _read_json(self.directory / "manifest.json")
        if manifest.get("archive_schema_version") != FULL_REGION_ARCHIVE_SCHEMA_VERSION:
            raise ValueError("unsupported full-region archive schema")
        required_semantics = {
            "candidate_kind": FULL_REGION_CANDIDATE_KIND,
            "full_region_candidate": True,
            "full_part_coverage": False,
            "single_setup_full_part_feasible": False,
            "baseline_evaluation": True,
            "global_planning_candidate": False,
            "rl_reference": False,
            "bc_training_data": False,
            "physical_replay": True,
            "physical_confirmation_pending": True,
            "source_directory_name": M64_AUTHORITATIVE_SOURCE_DIRECTORY_NAME,
            "region_id": "region_m6_reachable_001",
            "region_archive_hash": M64_REGION_HASH,
            "plan_hash": M64_PLAN_HASH,
        }
        if any(manifest.get(name) != value for name, value in required_semantics.items()):
            raise ValueError("full-region archive semantic contract mismatch")
        region_snapshot = _read_json(self.directory / "region_task_snapshot.json")
        required_region = {
            "part_id": "plane_fixture_001",
            "region_id": "region_m6_reachable_001",
            "region_archive_hash": M64_REGION_HASH,
            "grid_shape": [40, 40],
            "task_scope": "reachable_subregion_baseline",
            "full_part_coverage": False,
            "single_setup_full_part_feasible": False,
        }
        if any(region_snapshot.get(name) != value for name, value in required_region.items()):
            raise ValueError("region task snapshot semantic mismatch")
        contract_snapshot = _read_json(self.directory / "contract_snapshot.json")
        contract = ExecutionReplayContract.from_canonical_payload(
            contract_snapshot["execution_replay_contract"]
        )
        if contract.contract_hash != M64_EXECUTION_REPLAY_CONTRACT_HASH:
            raise ValueError("M6 execution replay contract hash mismatch")
        if manifest.get("execution_replay_contract_hash") != contract.contract_hash:
            raise ValueError("manifest/execution contract mismatch")
        if expected_execution_contract is not None and contract.contract_hash != expected_execution_contract.contract_hash:
            raise ValueError("expected execution replay contract mismatch")
        if verify_robot_usd and file_hash(ROBOT_USD_PATH) != contract.robot_usd_sha256:
            raise ValueError("robot USD hash mismatch")
        command = _validate_arrays(_load_npz(self.directory / "command_plan.npz"), _COMMAND_DTYPES, label="command_plan")
        reference = _validate_arrays(_load_npz(self.directory / "source_rollout.npz"), _SOURCE_ROLLOUT_DTYPES, label="source_rollout")
        for name, value in command.items():
            if manifest["command_arrays"].get(name) != _array_record(value):
                raise ValueError(f"command array integrity mismatch: {name}")
        for name, value in reference.items():
            if manifest["source_rollout_arrays"].get(name) != _array_record(value):
                raise ValueError(f"source rollout array integrity mismatch: {name}")
        task = RectangularRegionTaskSpec(
            archive_root=REGION_ARCHIVE_ROOT,
            part_id="plane_fixture_001",
            region_id="region_m6_reachable_001",
        )
        rebuilt = build_m64_execution_contract(command, reference, task)
        if rebuilt.contract_hash != contract.contract_hash:
            raise ValueError("command plan does not reproduce execution contract")
        online = np.load(self.directory / "source_thickness_online.npy", allow_pickle=False)
        offline = np.load(self.directory / "source_thickness_offline_exact.npy", allow_pickle=False)
        if online.dtype != np.float32 or offline.dtype != np.float32 or online.shape != (40, 40) or offline.shape != (40, 40):
            raise ValueError("source thickness arrays are incompatible")
        loaded = LoadedFullRegionReplayArchive(
            directory=self.directory,
            manifest=manifest,
            integrity=integrity,
            execution_contract=contract,
            command_plan=command,
            source_rollout=reference,
            source_thickness_online=online,
            source_thickness_offline_exact=offline,
        )
        return loaded


def load_full_region_replay_archive(
    directory: str | Path, **kwargs: object,
) -> LoadedFullRegionReplayArchive:
    return FullRegionReplayArchiveLoader(directory).load(**kwargs)
