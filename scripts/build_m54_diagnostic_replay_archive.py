"""Build the immutable Gate M5.4 replay archive from completed M5.1/M5.3 data.

This is an offline conversion only.  It never starts Isaac, regenerates the
diagnostic path, or writes into either source run directory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Mapping

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.project_paths import REGION_ARCHIVE_ROOT, ROBOT_USD_PATH
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from planning.actuated_diagnostic import array_sha256, plan_array_hashes
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)
from planning.deposition_kernel import recompute_thickness_exact
from planning.diagnostic_replay_archive import (
    DiagnosticReplayArchiveLoader,
    DiagnosticReplayArchiveWriter,
    load_diagnostic_replay_archive,
)
from planning.diagnostic_spray_path import load_diagnostic_spray_path
from planning.execution_replay_contract import (
    M53_ACTUATOR_CONFIG,
    M53_CONTROL_DECIMATION,
    M53_CONTROL_DT_S,
    M53_LINK5_BODY_INDEX,
    M53_PHYSICS_DT_S,
    M53_PHYSX_DETERMINISM_SETTINGS,
    M53_ROBOT_PRIM_PATH,
    build_m53_execution_replay_contract,
)


DEFAULT_M53_DIRECTORY = PROJECT_ROOT / "logs" / "gate_m53_20260723_153535"
DEFAULT_PLAN_DIRECTORY = PROJECT_ROOT / "logs" / "gate_m51_m52_20260723_150019"
EXPECTED_M53_COMMIT_SUBJECT = "gate(m5): add actuated straight-line diagnostic"
EXPECTED_M53_COMMIT_FILES = {
    "planning/actuated_diagnostic.py",
    "scripts/run_m53_actuated_diagnostic.py",
    "tests/test_actuated_diagnostic.py",
}
EXPECTED_M53_ROBOT_USD_SHA256 = (
    "ee901752f2b16e1a8f24eaa22b39eb404ad9422a2445a9e2a443ec984f65b06a"
)

_SOURCE_TRAJECTORY_KEYS = (
    "absolute_joint_target",
    "actual_joint_state",
    "actual_joint_velocity",
    "expected_tcp_position",
    "actual_spray_tcp_position",
    "expected_spray_axis",
    "actual_spray_axis",
    "spray_request",
    "spray_enabled",
    "spray_effective",
    "affected_cell_count",
    "step_dt",
    "timestamps",
    "diagnostic_phase",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and statically verify the immutable Gate M5.4 replay archive."
    )
    parser.add_argument("--m53-dir", type=Path, default=DEFAULT_M53_DIRECTORY)
    parser.add_argument("--plan-dir", type=Path, default=DEFAULT_PLAN_DIRECTORY)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-m53-commit",
        default=None,
        help="Expected M5.3 commit (defaults to current HEAD).",
    )
    parser.add_argument(
        "--source-m52-commit",
        default=None,
        help="Expected M5.2 commit (defaults to the first parent of M5.3).",
    )
    parser.add_argument(
        "--expected-robot-usd-sha256",
        default=EXPECTED_M53_ROBOT_USD_SHA256,
        help="Robot USD digest observed for the accepted M5.3 source run.",
    )
    return parser


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"required JSON file is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"required NPZ file is missing: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def _git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _full_commit(value: str) -> str:
    commit = _git("rev-parse", f"{value}^{{commit}}")
    if len(commit) != 40:
        raise ValueError(f"git did not resolve a full commit SHA: {value}")
    return commit


def _source_commits(
    requested_m52: str | None, requested_m53: str | None
) -> tuple[str, str]:
    m53 = _full_commit(requested_m53 or "HEAD")
    m52 = _full_commit(requested_m52 or f"{m53}^1")
    parents = _git("show", "-s", "--format=%P", m53).split()
    if not parents or parents[0] != m52:
        raise ValueError("source M5.2 commit is not the first parent of source M5.3")
    subject = _git("show", "-s", "--format=%s", m53)
    if subject != EXPECTED_M53_COMMIT_SUBJECT:
        raise ValueError(f"unexpected M5.3 commit subject: {subject!r}")
    changed = {
        line.split("\t", 1)[1].replace("\\", "/")
        for line in _git(
            "diff-tree", "--no-commit-id", "--name-status", "-r", m53
        ).splitlines()
        if "\t" in line
    }
    if changed != EXPECTED_M53_COMMIT_FILES:
        raise ValueError(
            "M5.3 commit file set mismatch: "
            f"expected={sorted(EXPECTED_M53_COMMIT_FILES)} actual={sorted(changed)}"
        )
    return m52, m53


def _require_status(data: Mapping[str, object], *, name: str) -> None:
    if data.get("status") != "PASS":
        raise ValueError(f"{name} did not pass: {data.get('status')!r}")


def _equal(actual: np.ndarray, expected: np.ndarray, *, name: str) -> None:
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise ValueError(
            f"{name} shape/dtype mismatch: "
            f"{actual.shape}/{actual.dtype} != {expected.shape}/{expected.dtype}"
        )
    if not np.array_equal(actual, expected):
        raise ValueError(f"{name} values differ")


def _validate_source(
    m53_directory: Path,
    plan_directory: Path,
    task: RectangularRegionTaskSpec,
) -> tuple[
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    dict[str, object],
    dict[str, object],
    object,
]:
    plan = load_diagnostic_spray_path(plan_directory)
    plan_validation = _read_json(plan_directory / "diagnostic_path_validation.json")
    oracle_validation = _read_json(plan_directory / "oracle_validation.json")
    oracle_error_scan = _read_json(plan_directory / "oracle_error_scan.json")
    source_validation = _read_json(m53_directory / "spray_run_validation.json")
    source_metrics = _read_json(m53_directory / "spray_run_metrics.json")
    error_scan = _read_json(m53_directory / "m53_error_scan.json")
    plan_contract = _read_json(m53_directory / "m53_plan_contract.json")
    for name, value in (
        ("M5.1 plan", plan_validation),
        ("M5.2 oracle", oracle_validation),
        ("M5.2 error scan", oracle_error_scan),
        ("M5.3 spray run", source_validation),
        ("M5.3 error scan", error_scan),
    ):
        _require_status(value, name=name)
    runs = error_scan.get("runs")
    spray_run = runs.get("spray_run") if isinstance(runs, Mapping) else None
    if not isinstance(spray_run, Mapping) or spray_run.get("exit_code") != 0:
        raise ValueError("M5.3 error scan does not record spray-run exit_code=0")
    if spray_run.get("application_closed") is not True:
        raise ValueError("M5.3 spray-run application did not close normally")
    if plan_contract.get("dry_run_validation") != "PASS":
        raise ValueError("M5.3 spray source lacks a successful dry-run prerequisite")

    source = _load_npz(m53_directory / "spray_run_rollout.npz")
    if not set(_SOURCE_TRAJECTORY_KEYS).issubset(source):
        missing = sorted(set(_SOURCE_TRAJECTORY_KEYS) - set(source))
        raise ValueError(f"M5.3 spray rollout is missing arrays: {missing}")
    trajectory = {name: source[name] for name in _SOURCE_TRAJECTORY_KEYS}
    plan_pairs = {
        "absolute_joint_target": plan.absolute_joint_targets,
        "expected_tcp_position": plan.expected_tcp_positions,
        "expected_spray_axis": plan.expected_spray_axes,
        "spray_request": plan.spray_request,
        "step_dt": plan.step_dt,
        "timestamps": plan.timestamps,
        "diagnostic_phase": plan.diagnostic_phase,
    }
    for name, expected in plan_pairs.items():
        _equal(trajectory[name], np.asarray(expected), name=f"source/plan {name}")
    recorded_reset_joint = np.asarray(
        plan_contract.get("reset_joint_state"), dtype=np.float32
    )
    if recorded_reset_joint.shape != (5,) or not np.array_equal(
        recorded_reset_joint, trajectory["absolute_joint_target"][0]
    ):
        raise ValueError("M5.3 recorded reset joint state does not match plan step zero")
    _equal(
        source["planned_spray_request"],
        plan.spray_request,
        name="planned_spray_request",
    )
    _equal(
        source["actual_spray_request"],
        trajectory["spray_request"],
        name="actual_spray_request alias",
    )
    if not np.array_equal(trajectory["spray_request"], trajectory["spray_enabled"]):
        raise ValueError("M5.3 request/enabled arrays differ")
    if not np.array_equal(trajectory["spray_enabled"], trajectory["spray_effective"]):
        raise ValueError("M5.3 enabled/effective arrays differ")
    if int(np.count_nonzero(trajectory["spray_request"])) != 260:
        raise ValueError("M5.3 spray request count is not 260")
    if any(
        not np.isfinite(value).all()
        for value in trajectory.values()
        if value.dtype.kind == "f"
    ):
        raise ValueError("M5.3 trajectory contains NaN or Inf")

    source_hashes = plan_array_hashes(plan)
    for container_name, container in (
        ("spray metrics", source_metrics.get("plan_array_hashes")),
        ("M5.3 plan contract", plan_contract.get("plan_array_hashes")),
    ):
        if not isinstance(container, Mapping) or dict(container) != source_hashes:
            raise ValueError(f"{container_name} plan hashes do not match M5.1 arrays")

    artifact = source_metrics.get("artifact")
    if not isinstance(artifact, Mapping):
        raise ValueError("M5.3 metrics lack artifact metadata")
    if artifact.get("execution_mode") != "spray_run":
        raise ValueError("M5.3 source is not the spray-run execution")
    if any(bool(artifact.get(key)) for key in ("full_region_candidate", "eligible_for_global_planning", "eligible_for_physical_replay")):
        raise ValueError("M5.3 source artifact eligibility flags are unsafe")
    if source_metrics.get("terminated_or_timeout") is not False:
        raise ValueError("M5.3 source terminated or timed out")
    if source_metrics.get("legacy_sensor_used_for_spray_tcp") is not False:
        raise ValueError("M5.3 source used the legacy sensor for spray TCP")
    if source_metrics.get("tcp_frame_contract_hash") != TCP_FRAME_CONTRACT_HASH:
        raise ValueError("M5.3 TCP contract hash mismatch")
    if source_metrics.get("deposition_model_contract_hash") != DEPOSITION_MODEL_CONTRACT_HASH:
        raise ValueError("M5.3 deposition contract hash mismatch")
    if plan.metadata.get("region_archive_hash") != task.region_archive_hash:
        raise ValueError("M5.1 plan region archive hash mismatch")
    if source_metrics.get("link5_body_index") != M53_LINK5_BODY_INDEX:
        raise ValueError("M5.3 Link_5 body index mismatch")
    if source_metrics.get("physics_device") != "cuda:0":
        raise ValueError("M5.3 source physics device mismatch")
    if int(source_metrics.get("control_decimation", -1)) != M53_CONTROL_DECIMATION:
        raise ValueError("M5.3 source control decimation mismatch")
    if not np.isclose(float(source_metrics.get("physics_dt_s", -1.0)), M53_PHYSICS_DT_S, atol=1.0e-12, rtol=0.0):
        raise ValueError("M5.3 source physics dt mismatch")
    if not np.isclose(float(source_metrics.get("control_dt_s", -1.0)), M53_CONTROL_DT_S, atol=1.0e-8, rtol=0.0):
        raise ValueError("M5.3 source control dt mismatch")
    if int(source_metrics.get("seed", -1)) != 20260723:
        raise ValueError("M5.3 source seed mismatch")
    if source_metrics.get("deposition_updates_per_step_unique") != [1]:
        raise ValueError("M5.3 source did not use one deposition update per step")
    if int(source_metrics.get("deposition_update_total", -1)) != len(trajectory["timestamps"]):
        raise ValueError("M5.3 deposition update total mismatch")

    online = np.load(
        m53_directory / "spray_run_thickness_online.npy", allow_pickle=False
    )
    stored_offline = np.load(
        m53_directory / "spray_run_thickness_offline_exact.npy",
        allow_pickle=False,
    )
    _equal(online, stored_offline, name="M5.3 online/offline thickness")
    if online.dtype != np.dtype(np.float32) or online.shape != task.grid_shape:
        raise ValueError("M5.3 thickness grid shape/dtype mismatch")
    return (
        trajectory,
        online,
        stored_offline,
        source_metrics,
        source_validation,
        plan,
    )


def _surface_inputs(task: RectangularRegionTaskSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cell_ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    mapping = np.asarray(task.region.grid["global_cell_id_grid"], dtype=np.int64)
    valid = np.asarray(task.region.grid["valid_mask"], dtype=bool)
    if not np.array_equal(mapping[valid], cell_ids):
        raise ValueError("region grid order does not match authoritative surface-cell order")
    return (
        np.asarray(task.part.surface_cells["cell_center"], dtype=np.float32),
        np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float32),
        valid.reshape(-1),
    )


def _offline_exact(
    task: RectangularRegionTaskSpec,
    trajectory: Mapping[str, np.ndarray],
    expected: np.ndarray,
    *,
    device: str,
) -> tuple[np.ndarray, dict[str, object]]:
    positions, normals, valid = _surface_inputs(task)
    result = recompute_thickness_exact(
        surface_positions=positions,
        surface_normals=normals,
        valid_cell_mask=valid,
        actual_spray_tcp_position=trajectory["actual_spray_tcp_position"],
        actual_spray_axis=trajectory["actual_spray_axis"],
        spray_enabled=trajectory["spray_enabled"],
        initial_thickness=np.zeros(len(positions), dtype=np.float32),
        step_dt=trajectory["step_dt"],
        deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(),
        device=device,
    )
    recomputed = (
        result.final_thickness[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32, copy=False)
        .reshape(task.grid_shape)
    )
    delta = recomputed.astype(np.float64) - expected.astype(np.float64)
    effective = result.spray_effective.detach().cpu().numpy().astype(bool, copy=False)
    expected_effective = np.asarray(trajectory["spray_effective"], dtype=bool)
    metrics = {
        "device": device,
        "dtype": str(recomputed.dtype),
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "max_abs_error": float(np.max(np.abs(delta))),
        "affected_set_equal": bool(
            np.array_equal(recomputed > 0.0, expected > 0.0)
        ),
        "spray_effective_equal": bool(np.array_equal(effective, expected_effective)),
        "final_cellwise_equal": bool(np.array_equal(recomputed, expected)),
    }
    if not (
        metrics["rmse"] <= 1.0e-7
        and metrics["max_abs_error"] <= 1.0e-6
        and metrics["affected_set_equal"]
        and metrics["spray_effective_equal"]
        and metrics["final_cellwise_equal"]
    ):
        raise ValueError(f"M5.4 offline exact replay mismatch: {metrics}")
    return recomputed, metrics


def _post_write_validation(
    archive_directory: Path,
    contract,
    task: RectangularRegionTaskSpec,
) -> tuple[object, dict[str, bool], dict[str, object]]:
    loaded = load_diagnostic_replay_archive(
        archive_directory,
        expected_execution_contract=contract,
        require_physical_replay=True,
    )
    global_rejected = False
    try:
        DiagnosticReplayArchiveLoader(archive_directory).load_for_global_planning()
    except ValueError as exc:
        global_rejected = "ineligible" in str(exc)
    recomputed, exact = _offline_exact(
        task,
        loaded.trajectory,
        loaded.thickness_online,
        device=contract.simulation_device,
    )
    checks = {
        "archive_reload": True,
        "archive_hash_repeatable": (
            DiagnosticReplayArchiveLoader(archive_directory).load().archive_hash
            == loaded.archive_hash
        ),
        "global_planning_rejected": global_rejected,
        "physical_replay_accepted": True,
        "offline_exact_rmse": exact["rmse"] <= 1.0e-7,
        "offline_exact_max": exact["max_abs_error"] <= 1.0e-6,
        "offline_exact_affected_set": bool(exact["affected_set_equal"]),
        "offline_exact_effective": bool(exact["spray_effective_equal"]),
        "offline_exact_cellwise": bool(exact["final_cellwise_equal"]),
        "stored_offline_exact": bool(
            np.array_equal(recomputed, loaded.thickness_offline_exact)
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"M5.4 post-write validation failed: {checks}")
    return loaded, checks, exact


def main() -> None:
    args = _parser().parse_args()
    m53_directory = args.m53_dir.resolve()
    plan_directory = args.plan_dir.resolve()
    output_directory = args.output_dir.resolve()
    for name, path in (("M5.3", m53_directory), ("M5.1/M5.2", plan_directory)):
        if not path.is_dir():
            raise FileNotFoundError(f"{name} source directory is missing: {path}")
        if PROJECT_ROOT not in path.parents:
            raise ValueError(f"{name} source must be inside the migration project")
    if PROJECT_ROOT not in output_directory.parents:
        raise ValueError("M5.4 output must be inside the migration project")
    if output_directory == m53_directory or output_directory == plan_directory:
        raise ValueError("M5.4 output cannot overwrite a source directory")

    source_m52_commit, source_m53_commit = _source_commits(
        args.source_m52_commit, args.source_m53_commit
    )
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id="plane_fixture_001",
        region_id="region_001",
    )
    (
        trajectory,
        thickness_online,
        source_offline,
        source_metrics,
        source_validation,
        plan,
    ) = _validate_source(m53_directory, plan_directory, task)
    recomputed, exact_metrics = _offline_exact(
        task,
        trajectory,
        source_offline,
        device=str(source_metrics["physics_device"]),
    )

    reset_joint_position = np.asarray(trajectory["absolute_joint_target"][0])
    reset_joint_velocity = np.zeros_like(reset_joint_position)
    # M5.3 did not persist a separate pre-command TCP vector.  Step zero sends
    # the same zero reset target, so its post-step runtime TCP/axis are the
    # archived physical reset observations used by M5.5.
    reset_tcp = np.asarray(trajectory["actual_spray_tcp_position"][0])
    reset_axis = np.asarray(trajectory["actual_spray_axis"][0])
    contract = build_m53_execution_replay_contract(
        trajectory=trajectory,
        region_archive_hash=task.region_archive_hash,
        reset_joint_position=reset_joint_position,
        reset_joint_velocity=reset_joint_velocity,
        reset_tcp_position_world=reset_tcp,
        reset_spray_axis_world=reset_axis,
        random_seed=int(source_metrics["seed"]),
        simulation_device=str(source_metrics["physics_device"]),
        robot_usd_path=ROBOT_USD_PATH,
    )
    if contract.tcp_frame_schema_version != TCP_FRAME_SCHEMA_VERSION or contract.tcp_frame_contract_hash != TCP_FRAME_CONTRACT_HASH:
        raise ValueError("execution contract TCP binding mismatch")
    if contract.deposition_model_schema_version != DEPOSITION_MODEL_SCHEMA_VERSION or contract.deposition_model_contract_hash != DEPOSITION_MODEL_CONTRACT_HASH:
        raise ValueError("execution contract deposition binding mismatch")
    if contract.robot_prim_path != M53_ROBOT_PRIM_PATH:
        raise ValueError("execution contract robot prim path mismatch")
    if contract.robot_usd_sha256 != str(args.expected_robot_usd_sha256).lower():
        raise ValueError(
            "M5.3 robot USD hash mismatch: "
            f"expected={args.expected_robot_usd_sha256} "
            f"actual={contract.robot_usd_sha256}"
        )
    if dict(contract.actuator_config) != dict(M53_ACTUATOR_CONFIG):
        raise ValueError("execution contract actuator config mismatch")
    if dict(contract.physx_determinism_settings) != dict(M53_PHYSX_DETERMINISM_SETTINGS):
        raise ValueError("execution contract PhysX settings mismatch")
    if contract.physics_dt_s != M53_PHYSICS_DT_S or contract.control_decimation != M53_CONTROL_DECIMATION or contract.control_dt_s != M53_CONTROL_DT_S:
        raise ValueError("execution contract timing mismatch")

    prewrite_checks = {
        "source_m51_validation_pass": True,
        "source_m52_validation_pass": True,
        "source_m53_validation_pass": source_validation.get("status") == "PASS",
        "source_arrays_match_plan": True,
        "source_online_offline_equal": bool(
            np.array_equal(thickness_online, source_offline)
        ),
        "offline_exact_rmse": exact_metrics["rmse"] <= 1.0e-7,
        "offline_exact_max": exact_metrics["max_abs_error"] <= 1.0e-6,
        "offline_exact_affected_set": bool(exact_metrics["affected_set_equal"]),
        "offline_exact_effective": bool(exact_metrics["spray_effective_equal"]),
        "offline_exact_cellwise": bool(exact_metrics["final_cellwise_equal"]),
        "tcp_contract_match": True,
        "deposition_contract_match": True,
        "execution_contract_match": True,
        "robot_usd_hash_verified": True,
        "region_archive_hash_verified": True,
        # The dedicated loader rejects this schema before consulting a global
        # candidate graph; physical replay is enabled only with all contracts.
        "global_planning_schema_rejected": True,
        "physical_replay_contract_eligible": True,
    }
    validation = {
        "status": "PASS" if all(prewrite_checks.values()) else "FAIL",
        "checks": prewrite_checks,
        "offline_exact": exact_metrics,
    }
    if validation["status"] != "PASS":
        raise ValueError(f"M5.4 pre-write validation failed: {prewrite_checks}")
    metrics = {
        "source_m53_metrics": source_metrics,
        "archive_offline_exact": exact_metrics,
        "execution_replay_contract_hash": contract.contract_hash,
        "trajectory_steps": len(trajectory["timestamps"]),
        "spray_request_count": int(np.count_nonzero(trajectory["spray_request"])),
        "spray_enabled_count": int(np.count_nonzero(trajectory["spray_enabled"])),
        "spray_effective_count": int(np.count_nonzero(trajectory["spray_effective"])),
    }
    provenance = {
        "source_m52_commit_sha": source_m52_commit,
        "source_m53_commit_sha": source_m53_commit,
        "source_output_directory": str(m53_directory),
        "source_plan_directory": str(plan_directory),
        "part_id": task.part_id,
        "region_id": task.region_id,
        "entry_id": plan.selected_entry,
        "exit_id": plan.selected_exit,
        "seed": int(source_metrics["seed"]),
        "source_process": {
            "python_executable": str(Path(sys.executable).resolve()),
            "script": str(
                (PROJECT_ROOT / "scripts" / "run_m53_actuated_diagnostic.py").resolve()
            ),
            "mode": "spray_run",
            "exit_code": 0,
            "seed": int(source_metrics["seed"]),
            "device": str(source_metrics["physics_device"]),
            "source_output_directory": str(m53_directory),
        },
    }
    written = DiagnosticReplayArchiveWriter(output_directory, contract).write(
        trajectory=trajectory,
        thickness_online=thickness_online,
        thickness_offline_exact=recomputed,
        metrics=metrics,
        validation=validation,
        provenance=provenance,
    )
    loaded, post_checks, loaded_exact = _post_write_validation(written, contract, task)
    result = {
        "status": "PASS",
        "archive_directory": str(written),
        "archive_hash": loaded.archive_hash,
        "execution_replay_contract_schema_version": contract.schema_version,
        "execution_replay_contract_hash": contract.contract_hash,
        "source_m52_commit_sha": source_m52_commit,
        "source_m53_commit_sha": source_m53_commit,
        "source_checks": prewrite_checks,
        "post_write_checks": post_checks,
        "offline_exact": loaded_exact,
        "global_planning_allowed": False,
        "physical_replay_allowed": True,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
