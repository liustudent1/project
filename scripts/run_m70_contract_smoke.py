from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import warp as wp

from envs.region_autonomous.action_adapter import RegionActionContext
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG, DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_leakage_audit import audit_no_expert_policy_boundary
from planning.no_expert_observation_contract import (
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_HASH,
    NoExpertObservationState,
    build_no_expert_observation,
    observation_contract_payload,
    observation_dependency_registry,
)
from planning.no_expert_region_mdp import (
    PROBLEM_SCHEMA_HASH,
    ActualRuntimeState,
    NoExpertCMDPConfig,
    NoExpertSingleEnvSkeleton,
    action_contract_payload,
    constraint_contract_payload,
    problem_contract_payload,
    termination_contract_payload,
)
from planning.no_expert_reward_model import (
    RewardState,
    compute_reward_components,
    reward_contract_payload,
    reward_dependency_registry,
)


class _Tee:
    def __init__(self, primary, path: Path) -> None:
        self.primary = primary
        self.file = path.open("w", encoding="utf-8", buffering=1)

    def write(self, value: str) -> int:
        self.primary.write(value); self.file.write(value); return len(value)

    def flush(self) -> None:
        self.primary.flush(); self.file.flush()

    def close(self) -> None:
        self.file.close()

    def __getattr__(self, name: str):
        return getattr(self.primary, name)


class _DeterministicNormalActuator:
    """Contract smoke double; the real Isaac binding is the M7.1 scope."""

    def __init__(self, state: ActualRuntimeState, control_dt_s: float) -> None:
        self.state = state
        self.target = state.joint_position.clone()
        self.control_dt_s = float(control_dt_s)
        self.physics_step_calls = 0

    def write_joint_position_target(self, target: torch.Tensor) -> None:
        self.target = target.clone()

    def step_physics(self, substeps: int) -> None:
        before = self.state.joint_position
        self.physics_step_calls += int(substeps)
        self.state = replace(
            self.state,
            joint_position=self.target.clone(),
            joint_velocity=(self.target - before) / self.control_dt_s,
        )

    def read_actual_runtime_state(self) -> ActualRuntimeState:
        return self.state


def _write_json(output: Path, name: str, value: object) -> None:
    (output / name).write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _flat_region_masks(task) -> dict[str, np.ndarray]:
    grid = task.region.grid
    valid = np.asarray(grid["valid_mask"], dtype=bool).reshape(-1)
    target = np.asarray(grid["current_target_mask"], dtype=bool).reshape(-1) & valid
    forbidden = np.asarray(grid["hard_forbidden_mask"], dtype=bool).reshape(-1)
    seam = np.asarray(grid["artificial_seam_mask"], dtype=bool).reshape(-1) & valid & ~target
    neighbor = np.asarray(grid["neighbor_region_mask"], dtype=bool).reshape(-1) & valid & ~target
    return {"valid": valid, "target": target, "forbidden": forbidden, "allowed": valid & ~forbidden & (target | seam | neighbor)}


def _local_point(world: torch.Tensor, task, device: torch.device) -> torch.Tensor:
    relative = world - torch.tensor(task.surface_center, dtype=torch.float32, device=device)
    u = torch.tensor(task.surface_u, dtype=torch.float32, device=device)
    v = torch.tensor(task.surface_v, dtype=torch.float32, device=device)
    normal = torch.tensor(task.surface_normal, dtype=torch.float32, device=device)
    return torch.stack((torch.dot(relative, u), torch.dot(relative, v), -torch.dot(relative, normal)))


def _error_scan(output: Path) -> dict[str, object]:
    patterns = {
        "Warp CUDA error": r"Warp CUDA error", "CUDA error": r"CUDA error",
        "cuDeviceGetUuid": r"cuDeviceGetUuid", "unsupported architecture": r"unsupported architecture",
        "http": r"http://", "https": r"https://", "omniverse": r"omniverse://",
        "old_arm_project": r"D:\\arm_project(?!_isaac601_migration)",
        "old_IsaacLab": r"D:\\IsaacLab(?!_3_0_beta2_patch1)",
        "old_isaacsim": r"D:\\isaacsim(?!_6_0_1)",
        "NaN": r"\bNaN\b", "Inf": r"\bInf\b",
    }
    hits = {name: 0 for name in patterns}
    files = [output / "stdout.txt", output / "stderr.txt"]
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pattern in patterns.items():
            hits[name] += len(re.findall(pattern, text, flags=re.IGNORECASE))
    return {"status": "PASS" if not any(hits.values()) else "FAIL", "pattern_hit_counts": hits, "scanned_files": [str(path) for path in files]}


def main(output: Path) -> dict[str, object]:
    config = NoExpertCMDPConfig()
    np.random.seed(config.fixed_seed)
    torch.manual_seed(config.fixed_seed)
    device = torch.device(config.simulation_device)
    if not torch.cuda.is_available():
        raise RuntimeError("M7.0 CUDA contract smoke requires cuda:0")
    task = RectangularRegionTaskSpec(region_id="region_m6_reachable_001")
    masks = _flat_region_masks(task)
    positions = torch.tensor(task.part.surface_cells["cell_center"], dtype=torch.float32, device=device)
    normals = torch.tensor(task.part.surface_cells["cell_normal"], dtype=torch.float32, device=device)
    normal = torch.tensor(task.surface_normal, dtype=torch.float32, device=device)
    center = torch.tensor(task.surface_center, dtype=torch.float32, device=device)
    actual_tcp = center - CANONICAL_DEPOSITION_MODEL_CONFIG.standard_standoff_m * normal
    actual = ActualRuntimeState(
        joint_position=task.entry_joints().to(device),
        joint_velocity=torch.zeros(5, dtype=torch.float32, device=device),
        spray_tcp_position=actual_tcp,
        spray_axis=normal,
    )
    actuator = _DeterministicNormalActuator(actual, config.control_dt_s)
    context = RegionActionContext(
        joint_lower=task.joint_lower.to(device), joint_upper=task.joint_upper.to(device),
        frame_origin=center, frame_u=torch.tensor(task.surface_u, dtype=torch.float32, device=device),
        frame_v=torch.tensor(task.surface_v, dtype=torch.float32, device=device), frame_normal=normal,
        standoff_m=task.standoff_m,
    )
    exits = task.exit_tcp_positions().to(device)
    skeleton = NoExpertSingleEnvSkeleton(
        actuator=actuator, action_context=context,
        surface_positions=positions, surface_normals=normals,
        valid_mask=torch.tensor(masks["valid"], dtype=torch.bool, device=device),
        target_mask=torch.tensor(masks["target"], dtype=torch.bool, device=device),
        forbidden_mask=torch.tensor(masks["forbidden"], dtype=torch.bool, device=device),
        allowed_deposition_mask=torch.tensor(masks["allowed"], dtype=torch.bool, device=device),
        legal_exit_positions=exits, initial_thickness=torch.zeros(1600, device=device),
        episode_steps=2400, config=config,
    )
    before = skeleton.thickness.clone()
    off = skeleton.step(torch.zeros(6, dtype=torch.float32, device=device))
    after_off = skeleton.thickness.clone()
    spray_action = torch.zeros(6, dtype=torch.float32, device=device); spray_action[5] = 1.0
    on = skeleton.step(spray_action)
    after_on = skeleton.thickness.clone()
    local_tcp = _local_point(on.actual_state.spray_tcp_position, task, device)
    exit_local = torch.stack([_local_point(value, task, device) for value in exits])
    observation_state = NoExpertObservationState(
        thickness=after_on.reshape(task.grid_shape),
        target_mask=torch.tensor(task.region.grid["current_target_mask"], dtype=torch.bool, device=device),
        forbidden_mask=torch.tensor(task.region.grid["hard_forbidden_mask"], dtype=torch.bool, device=device),
        valid_mask=torch.tensor(task.region.grid["valid_mask"], dtype=torch.bool, device=device),
        boundary_distance_m=torch.tensor(task.region.grid["boundary_distance_grid"], dtype=torch.float32, device=device),
        actual_joint_position=on.actual_state.joint_position,
        actual_joint_velocity=on.actual_state.joint_velocity,
        joint_lower=task.joint_lower.to(device), joint_upper=task.joint_upper.to(device),
        joint_velocity_limit=torch.full((5,), 2.0, dtype=torch.float32, device=device),
        actual_tcp_local=local_tcp, actual_spray_axis=on.actual_state.spray_axis,
        surface_normal=normal, legal_exit_local=exit_local,
        previous_action=spray_action, spray_enabled=on.spray_enabled,
        consecutive_spray_on_steps=1, consecutive_spray_off_steps=0,
        elapsed_steps=2, episode_steps=2400,
        half_extent_u_m=task.half_extent_u, half_extent_v_m=task.half_extent_v,
        maximum_allowed_standoff_m=CANONICAL_DEPOSITION_MODEL_CONFIG.allowed_standoff_max_m,
        deposition_max_thickness=CANONICAL_DEPOSITION_MODEL_CONFIG.max_accumulated_thickness,
        minimum_thickness=CANONICAL_DEPOSITION_MODEL_CONFIG.h_min,
        maximum_thickness=CANONICAL_DEPOSITION_MODEL_CONFIG.h_max,
    )
    fields, vector = build_no_expert_observation(observation_state)
    target_mask = torch.tensor(masks["target"], dtype=torch.bool, device=device)
    valid_mask = torch.tensor(masks["valid"], dtype=torch.bool, device=device)
    forbidden_mask = torch.tensor(masks["forbidden"], dtype=torch.bool, device=device)
    allowed_mask = torch.tensor(masks["allowed"], dtype=torch.bool, device=device)
    current_reward_state = RewardState(before[0], target_mask, forbidden_mask, valid_mask, allowed_mask, float(torch.min(torch.linalg.vector_norm(exits - off.actual_state.spray_tcp_position, dim=1)).item()))
    next_reward_state = RewardState(after_on[0], target_mask, forbidden_mask, valid_mask, allowed_mask, float(torch.min(torch.linalg.vector_norm(exits - on.actual_state.spray_tcp_position, dim=1)).item()))
    reward = compute_reward_components(
        current_reward_state, next_reward_state, spray_action,
        previous_spray_request=False, spray_request=True,
        target_thickness=CANONICAL_DEPOSITION_MODEL_CONFIG.target_thickness,
        h_min=CANONICAL_DEPOSITION_MODEL_CONFIG.h_min,
        h_max=CANONICAL_DEPOSITION_MODEL_CONFIG.h_max,
    )
    runtime_dependencies = {**observation_dependency_registry(), **reward_dependency_registry()}
    audit = audit_no_expert_policy_boundary(PROJECT_ROOT, runtime_access_log=runtime_dependencies)
    checks = {
        "cuda_available": torch.cuda.is_available(),
        "single_environment": config.num_envs == 1,
        "normal_actuator_contract": config.control_mode == "normal_actuator_relative_joint_target",
        "off_step_zero_deposition": bool(torch.count_nonzero(after_off - before).item() == 0),
        "on_step_positive_deposition": float((after_on - after_off).sum().item()) > 0.0,
        "on_step_effective": on.spray_effective,
        "actual_tcp_source": torch.equal(on.actual_state.spray_tcp_position, actuator.state.spray_tcp_position),
        "one_update_per_control_step": skeleton.deposition_update_count == 2 and off.deposition_update_count == on.deposition_update_count == 1,
        "observation_dimension": vector.shape == (OBSERVATION_DIM,),
        "observation_finite": bool(torch.isfinite(vector).all().item()),
        "observation_schema_hash": len(OBSERVATION_SCHEMA_HASH) == 64,
        "reward_components_finite": all(np.isfinite(value) for value in reward.as_dict().values()),
        "leakage_audit": audit["status"] == "PASS",
        "physical_confirmation_pending": not TCP_FRAME_PHYSICAL_CONFIRMATION,
    }
    smoke = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "device": str(device), "num_envs": 1, "fixed_seed": config.fixed_seed,
        "headless_contract": True, "isaac_application_started": False,
        "normal_actuator_interface": "deterministic_contract_double",
        "actual_isaac_binding_deferred_to": "M7.1",
        "physics_dt_s": config.physics_dt_s, "control_decimation": config.control_decimation,
        "deposition_update_count": skeleton.deposition_update_count,
        "off_deposition_sum": float((after_off - before).sum().item()),
        "on_deposition_sum": float((after_on - after_off).sum().item()),
        "spray_request_enabled_effective": [on.spray_request, on.spray_enabled, on.spray_effective],
        "observation_dimension": OBSERVATION_DIM,
        "observation_schema_hash": OBSERVATION_SCHEMA_HASH,
        "observation_fields": {name: list(value.shape) for name, value in fields.items()},
        "reward_components": reward.as_dict(),
        "torch_version": torch.__version__, "warp_version": getattr(wp, "__version__", "unknown"),
        "training_started": False, "actor_loaded": False, "ppo_used": False, "bc_used": False,
        "expert_trajectory_used": False, "m6_archive_used_as_reference": False,
    }
    _write_json(output, "m70_problem_definition.json", {**problem_contract_payload(config), "problem_schema_hash": PROBLEM_SCHEMA_HASH})
    _write_json(output, "m70_observation_contract.json", {**observation_contract_payload(), "observation_schema_hash": OBSERVATION_SCHEMA_HASH})
    _write_json(output, "m70_action_contract.json", action_contract_payload(config))
    _write_json(output, "m70_reward_contract.json", reward_contract_payload())
    _write_json(output, "m70_constraint_contract.json", constraint_contract_payload())
    _write_json(output, "m70_termination_contract.json", termination_contract_payload())
    _write_json(output, "m70_information_leakage_audit.json", audit)
    _write_json(output, "m70_environment_smoke_test.json", smoke)
    validation = {
        "status": smoke["status"], "checks": checks,
        "training_started": False, "actor_loaded": False, "ppo_used": False,
        "bc_used": False, "expert_trajectory_used": False,
        "m6_archive_used_as_reference": False,
        "recommendation": "allow_m71_environment_implementation" if all(checks.values()) else "do_not_allow_m71",
    }
    _write_json(output, "m70_validation.json", validation)
    print(f"[M7.0] status={validation['status']} observation_dim={OBSERVATION_DIM} observation_hash={OBSERVATION_SCHEMA_HASH} deposition_sum={smoke['on_deposition_sum']:.9e} leakage={audit['status']} training_started=False", flush=True)
    if validation["status"] != "PASS":
        raise RuntimeError("M7.0 contract smoke failed")
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate and validate Gate M7.0 contracts without training.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    stdout_tee = _Tee(sys.stdout, output / "stdout.txt")
    stderr_tee = _Tee(sys.stderr, output / "stderr.txt")
    sys.stdout = stdout_tee; sys.stderr = stderr_tee
    code = 0
    try:
        main(output)
    except BaseException as exc:
        code = 1
        print(f"[M7.0-ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
    stdout_tee.flush(); stderr_tee.flush()
    scan = _error_scan(output)
    _write_json(output, "error_scan.json", scan)
    validation_path = output / "m70_validation.json"
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        validation.setdefault("checks", {})["error_scan"] = scan["status"] == "PASS"
        validation["status"] = "PASS" if all(validation["checks"].values()) else "FAIL"
        validation["recommendation"] = "allow_m71_environment_implementation" if validation["status"] == "PASS" else "do_not_allow_m71"
        _write_json(output, "m70_validation.json", validation)
        if validation["status"] != "PASS": code = 1
    elif scan["status"] != "PASS":
        code = 1
    sys.stdout = stdout_tee.primary; sys.stderr = stderr_tee.primary
    stdout_tee.close(); stderr_tee.close()
    if code:
        raise SystemExit(code)
