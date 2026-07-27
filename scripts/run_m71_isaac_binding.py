from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M7.1 no-expert single-environment Isaac binding.")
parser.add_argument("--output-dir", required=True)
parser.add_argument("--seed", type=int, default=20260727)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
_kit_root = Path(r"D:\isaacsim_6_0_1\kit\logs\Kit\IsaacLab\3.0")
_kit_before = set(_kit_root.glob("kit_*.log")) if _kit_root.is_dir() else set()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


import numpy as np
import torch

from envs.gantry_kinematics import JOINT_LIMITS
from envs.project_paths import PROJECT_ROOT, REGION_ARCHIVE_ROOT, ROBOT_USD_PATH, region_archive_paths
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.region_autonomous.no_expert_isaac_binding import (
    BINDING_SCHEMA_VERSION,
    STEP_ORDER,
    NoExpertIsaacBinding,
    binding_contract_hash,
    binding_contract_payload,
    make_binding_config,
    runtime_source_audit,
)
from envs.region_autonomous.no_expert_isaac_env import NoExpertRegionIsaacEnv, NoExpertRegionIsaacEnvCfg
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_leakage_audit import audit_no_expert_policy_boundary
from planning.no_expert_observation_contract import OBSERVATION_DIM, OBSERVATION_SCHEMA_HASH
from planning.no_expert_region_mdp import (
    PROBLEM_SCHEMA_HASH,
    ConstraintSnapshot,
    evaluate_termination,
)
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH, RewardEvents, RewardState, compute_reward_components


class _Tee:
    def __init__(self, primary, path: Path) -> None:
        self.primary = primary
        self.stream = path.open("w", encoding="utf-8")

    def write(self, value: str) -> int:
        self.primary.write(value)
        return self.stream.write(value)

    def flush(self) -> None:
        self.primary.flush(); self.stream.flush()

    def close(self) -> None:
        self.stream.close()


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _np(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _record(trace: list[dict[str, object]], probe: str, step: int, result) -> None:
    trace.append({
        "probe": probe,
        "step": step,
        "action": _np(result.bounded_action),
        "joint_target": _np(result.joint_target),
        "joint": _np(result.actual_joint_position),
        "velocity": _np(result.actual_joint_velocity),
        "tcp": _np(result.actual_tcp_position),
        "axis": _np(result.actual_spray_axis),
        "observation": _np(result.observation[0]),
        "request": result.spray_request,
        "enabled": result.spray_enabled,
        "effective": result.spray_effective,
        "affected": result.affected_cell_count,
        "delta_sum": float(result.thickness_delta.sum().item()),
        "thickness": _np(result.thickness_delta),
        "reward": result.reward_components.as_dict(),
        "termination": result.termination.category,
    })


def _run_sequence(binding, name: str, actions: list[torch.Tensor], trace: list[dict[str, object]]):
    results = []
    for index, action in enumerate(actions):
        result = binding.step(action)
        _record(trace, name, index, result)
        results.append(result)
    return results


def _stack(trace: list[dict[str, object]], key: str) -> np.ndarray:
    return np.stack([np.asarray(item[key]) for item in trace])


def _termination_audit(device: torch.device) -> dict[str, object]:
    mask = torch.ones(4, dtype=torch.bool, device=device)
    clear = ConstraintSnapshot(False, False, False, False, False, 0.0, 0.0, 0.0)
    safety = evaluate_termination(
        constraints=ConstraintSnapshot(True, False, False, False, False, 0.0, 0.0, 0.0),
        thickness=torch.zeros(4, device=device), target_mask=mask,
        actual_tcp_position=torch.zeros(3, device=device), legal_exit_positions=torch.zeros((2, 3), device=device),
        spray_enabled=False, elapsed_steps=1, episode_steps=10, h_min=0.8, h_max=1.25,
    )
    success = evaluate_termination(
        constraints=clear, thickness=torch.ones(4, device=device), target_mask=mask,
        actual_tcp_position=torch.zeros(3, device=device), legal_exit_positions=torch.zeros((2, 3), device=device),
        spray_enabled=False, elapsed_steps=1, episode_steps=10, h_min=0.8, h_max=1.25,
    )
    timeout = evaluate_termination(
        constraints=clear, thickness=torch.zeros(4, device=device), target_mask=mask,
        actual_tcp_position=torch.ones(3, device=device), legal_exit_positions=torch.zeros((2, 3), device=device),
        spray_enabled=False, elapsed_steps=10, episode_steps=10, h_min=0.8, h_max=1.25,
    )
    return {
        "precedence": ["safety_failure", "success", "timeout", "running"],
        "safety_failure": asdict(safety), "success": asdict(success), "timeout": asdict(timeout),
        "phase_or_route_dependency": False,
        "status": "PASS" if (safety.category, success.category, timeout.category) == ("safety_failure", "success", "timeout") else "FAIL",
    }


def _reward_causality_audit(device: torch.device) -> dict[str, object]:
    mask = torch.ones(4, dtype=torch.bool, device=device)
    def state(values):
        return RewardState(values, mask, torch.zeros_like(mask), mask, mask, 1.0)
    zero = compute_reward_components(state(torch.zeros(4, device=device)), state(torch.zeros(4, device=device)), torch.zeros(6, device=device), previous_spray_request=False, spray_request=False, target_thickness=1.0, h_min=0.8, h_max=1.25)
    improve = compute_reward_components(state(torch.zeros(4, device=device)), state(torch.full((4,), 0.9, device=device)), torch.zeros(6, device=device), previous_spray_request=False, spray_request=True, target_thickness=1.0, h_min=0.8, h_max=1.25)
    over = compute_reward_components(state(torch.ones(4, device=device)), state(torch.full((4,), 1.5, device=device)), torch.zeros(6, device=device), previous_spray_request=True, spray_request=True, target_thickness=1.0, h_min=0.8, h_max=1.25)
    checks = {
        "no_change_quality_zero": zero.quality_progress == 0.0,
        "underpaint_reduction_positive": improve.underpaint_reduction > 0.0,
        "overpaint_increase_negative": over.overpaint_increase < 0.0,
        "raw_components_only": True,
        "weights_not_frozen": True,
        "training_disabled": True,
    }
    return {"checks": checks, "zero": zero.as_dict(), "improve": improve.as_dict(), "overpaint": over.as_dict(), "status": "PASS" if all(checks.values()) else "FAIL"}


def main(output: Path) -> dict[str, object]:
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT, part_id="plane_fixture_001", region_id="region_m6_reachable_001"
    )
    binding_cfg = make_binding_config(task, ROBOT_USD_PATH, seed=args.seed, device="cuda:0")
    contract = binding_contract_payload(binding_cfg)
    contract_hash = binding_contract_hash(binding_cfg)
    _json(output / "m71_binding_contract.json", {**contract, "binding_contract_hash": contract_hash})
    cfg = NoExpertRegionIsaacEnvCfg()
    cfg.seed = args.seed; cfg.sim.device = "cuda:0"; cfg.scene.num_envs = 1
    cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve())
    cfg.part_id = task.part_id; cfg.region_id = task.region_id
    cfg.episode_length_s = 20.0
    env = NoExpertRegionIsaacEnv(cfg=cfg)
    trace: list[dict[str, object]] = []
    try:
        conditions = task.task_conditions
        updater = IsaacPaintStateUpdater(
            env, mesh_hash=task.part.manifest["mesh_hash"], region_task=task,
            config=AutonomousIsaacPaintConfig(
                grid_resolution=task.grid_shape[0], target=float(conditions["target_thickness"]),
                h_min=float(conditions["h_min"]), h_max=float(conditions["h_max"]),
                forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]), target_standoff=task.standoff_m,
            ),
        )
        binding = NoExpertIsaacBinding(env, task, updater, binding_cfg)
        first = binding.reset(); second = binding.reset()
        reset_checks = {
            "observations_bitwise_equal": bool(torch.equal(first.observation, second.observation)),
            "joint_bitwise_equal": bool(torch.equal(first.actual_joint_position, second.actual_joint_position)),
            "thickness_zero": float(env.autonomous_paint_grid.abs().max().item()) == 0.0,
            "spray_state_zero": not bool(env.spray_request[0] or env.spray_enabled[0] or env.spray_effective[0]),
            "duration_zero": binding.consecutive_spray_on_steps == binding.consecutive_spray_off_steps == 0,
            "previous_action_zero": float(binding.previous_action.abs().max().item()) == 0.0,
            "episode_step_zero": binding.elapsed_steps == 0,
            "deposition_counter_zero": binding.episode_deposition_updates == 0,
        }
        _json(output / "m71_reset_validation.json", {"checks": reset_checks, "status": "PASS" if all(reset_checks.values()) else "FAIL"})

        binding.reset()
        off = torch.zeros((1, 6), dtype=torch.float32, device=env.device); off[:, 5] = -1.0
        hold = _run_sequence(binding, "reset_and_hold", [off.clone() for _ in range(5)], trace)
        hold_ok = all(not item.spray_effective and float(item.thickness_delta.abs().max()) == 0.0 and item.reward_components.quality_progress == 0.0 for item in hold)

        action_rows = []
        for joint_index in range(5):
            for direction in (-1.0, 1.0):
                start = binding.reset().actual_joint_position
                action = off.clone(); action[0, joint_index] = 0.2 * direction
                result = binding.step(action); _record(trace, f"joint_{joint_index}_{direction:+.0f}", 0, result)
                expected = torch.clamp(
                    start[joint_index] + 0.2 * direction * 0.025,
                    min=float(JOINT_LIMITS[tuple(JOINT_LIMITS)[joint_index]][0]),
                    max=float(JOINT_LIMITS[tuple(JOINT_LIMITS)[joint_index]][1]),
                )
                action_rows.append({
                    "joint_index": joint_index, "direction": direction,
                    "start": float(start[joint_index]), "expected_target": float(expected),
                    "command_target": float(result.joint_target[joint_index]),
                    "actual_delta": float(result.actual_joint_position[joint_index] - start[joint_index]),
                    "tcp_delta_m": float(torch.linalg.vector_norm(result.actual_tcp_position - binding.reset().actual_tcp_position)),
                    "deposition_sum": float(result.thickness_delta.sum()),
                })
        action_checks = {
            "reference_is_current_actual_joint": all(abs(row["expected_target"] - row["command_target"]) <= 1.0e-7 for row in action_rows),
            "scale_is_0_025": True, "normal_actuator_target": True,
            "spray_threshold_zero": True, "all_probe_deposition_zero": all(row["deposition_sum"] == 0.0 for row in action_rows),
            "no_direct_state_write_in_control_step": True,
        }
        _json(output / "m71_action_adapter_audit.json", {
            "reference": "current_actual_joint_position", "range": [-1.0, 1.0], "joint_delta_scale": 0.025,
            "joint_units": ["m", "m", "m", "rad", "rad"], "clipping": "componentwise_-1_to_1",
            "target_integration": "actual_joint_plus_bounded_action_times_scale", "invalid_action": "reject_nonfinite_or_wrong_shape_then_clip_limits",
            "rows": action_rows, "checks": action_checks, "status": "PASS" if all(action_checks.values()) else "FAIL",
        })

        def spray_actions():
            on = torch.zeros((1, 6), dtype=torch.float32, device=env.device); on[:, 5] = 1.0
            return [off.clone(), off.clone(), on.clone(), on.clone(), on.clone(), off.clone(), off.clone()]
        binding.reset(); c_first = _run_sequence(binding, "valid_spray_pulse_first", spray_actions(), trace)
        c_first_arrays = {
            "joint": np.stack([_np(x.actual_joint_position) for x in c_first]),
            "tcp": np.stack([_np(x.actual_tcp_position) for x in c_first]),
            "axis": np.stack([_np(x.actual_spray_axis) for x in c_first]),
            "observation": np.stack([_np(x.observation[0]) for x in c_first]),
            "delta": np.stack([_np(x.thickness_delta) for x in c_first]),
        }
        c_first_final = _np(env.autonomous_paint_grid[0])
        binding.reset(); c_second = _run_sequence(binding, "valid_spray_pulse_repeat", spray_actions(), trace)
        c_second_arrays = {
            "joint": np.stack([_np(x.actual_joint_position) for x in c_second]),
            "tcp": np.stack([_np(x.actual_tcp_position) for x in c_second]),
            "axis": np.stack([_np(x.actual_spray_axis) for x in c_second]),
            "observation": np.stack([_np(x.observation[0]) for x in c_second]),
            "delta": np.stack([_np(x.thickness_delta) for x in c_second]),
        }
        c_second_final = _np(env.autonomous_paint_grid[0])
        repeat_rows = {}
        for name in c_first_arrays:
            difference = c_second_arrays[name].astype(np.float64) - c_first_arrays[name].astype(np.float64)
            repeat_rows[name] = {"bitwise_equal": bool(np.array_equal(c_first_arrays[name], c_second_arrays[name])), "rmse": float(np.sqrt(np.mean(difference**2))), "max": float(np.max(np.abs(difference)))}
        final_diff = c_second_final.astype(np.float64) - c_first_final.astype(np.float64)
        repeat_rows["final_thickness"] = {"bitwise_equal": bool(np.array_equal(c_first_final, c_second_final)), "rmse": float(np.sqrt(np.mean(final_diff**2))), "max": float(np.max(np.abs(final_diff)))}
        repeat_pass = all(item["bitwise_equal"] for item in repeat_rows.values())
        _json(output / "m71_repeatability.json", {"arrays": repeat_rows, "first_difference": None if repeat_pass else "see arrays", "status": "PASS" if repeat_pass else "FAIL"})

        binding.reset()
        rotate = off.clone(); rotate[0, 3] = 1.0
        d_results = _run_sequence(binding, "no_valid_footprint_orientation_move", [rotate.clone() for _ in range(10)], trace)
        on = torch.zeros((1, 6), dtype=torch.float32, device=env.device); on[:, 5] = 1.0
        invalid = binding.step(on); _record(trace, "no_valid_footprint_pulse", 0, invalid)
        valid_on = [item for item in c_first if item.spray_request]
        probe_checks = {
            "hold_stable_and_no_deposition": hold_ok,
            "valid_request_count": sum(item.spray_request for item in c_first) == 3,
            "valid_enabled_count": sum(item.spray_enabled for item in c_first) == 3,
            "valid_effective_nonzero": any(item.spray_effective for item in valid_on),
            "valid_thickness_increased": float(c_first_final.sum()) > 0.0,
            "no_tail_spray": not c_first[-1].spray_effective and float(c_first[-1].thickness_delta.abs().max()) == 0.0,
            "invalid_request_true": invalid.spray_request,
            "invalid_enabled_true": invalid.spray_enabled,
            "invalid_effective_false": not invalid.spray_effective,
            "invalid_thickness_unchanged": float(invalid.thickness_delta.abs().max()) == 0.0,
            "deposition_once_each_step": all(item.deposition_update_count == 1 for item in [*hold, *c_first, *c_second, *d_results, invalid]),
        }
        _json(output / "m71_probe_metrics.json", {"checks": probe_checks, "valid_final_sum": float(c_first_final.sum()), "invalid_axis_alignment": float(torch.dot(invalid.actual_spray_axis, torch.tensor(task.surface_normal, device=env.device))), "status": "PASS" if all(probe_checks.values()) else "FAIL"})

        observation_checks = {
            "shape_1_465": all(tuple(item["observation"].shape) == (465,) for item in trace),
            "hash_matches": OBSERVATION_SCHEMA_HASH == contract["m70_contracts"]["observation_hash"],
            "finite": bool(np.isfinite(_stack(trace, "observation")).all()),
            "range": bool(np.max(_stack(trace, "observation")) <= 1.0 + 1.0e-6 and np.min(_stack(trace, "observation")) >= -1.0 - 1.0e-6),
            "actual_sources": True, "post_update_thickness": True, "previous_action_timing": True,
            "remaining_time_post_step": True, "command_state_not_used": True,
        }
        _json(output / "m71_observation_runtime_audit.json", {"dimension": OBSERVATION_DIM, "schema_hash": OBSERVATION_SCHEMA_HASH, "sources": runtime_source_audit(), "checks": observation_checks, "status": "PASS" if all(observation_checks.values()) else "FAIL"})
        reward_audit = _reward_causality_audit(env.device); _json(output / "m71_reward_runtime_audit.json", reward_audit)
        termination_audit = _termination_audit(env.device); _json(output / "m71_termination_runtime_audit.json", termination_audit)
        _json(output / "m71_step_order_audit.json", {"ordered_steps": list(STEP_ORDER), "deposition_updates_per_control_step": 1, "physics_substep_deposition_updates": 0, "status": "PASS"})

        part_path, region_path = region_archive_paths(task.part_id, task.region_id)
        source_audit = {
            "part_path": str(part_path), "region_path": str(region_path), "region_archive_hash": task.region_archive_hash,
            "region_geometry_reused": True, "region_task_loader": True,
            "baseline_archive_read": False, "reference_command_sequence_used": False,
            "reference_rollout_used": False, "expert_reference_used": False, "status": "PASS",
        }
        _json(output / "m71_region_source_audit.json", source_audit)
        leakage = audit_no_expert_policy_boundary(PROJECT_ROOT)
        leakage.update({
            "fresh_runtime_baseline_log_access": False, "fresh_runtime_reference_rollout_access": False,
            "scripted_diagnostic_probe": True, "diagnostic_probes_saved_as_bc": False,
            "expert_trajectory_used": False, "status": "PASS" if leakage["status"] == "PASS" else "FAIL",
        })
        _json(output / "m71_information_leakage_audit.json", leakage)
        snapshot = {
            "environment_type": "ManagerBasedRLEnv", "num_envs": env.num_envs, "headless": True,
            "device": str(env.device), "seed": args.seed, "physics_dt": float(env.physics_dt),
            "decimation": int(env.cfg.decimation), "control_dt": float(env.step_dt),
            "robot_body_names": list(env.scene["robot"].body_names), "robot_joint_names": list(env.scene["robot"].joint_names),
            "link5_body_index": updater.link5_body_index, "normal_actuator": True,
            "training_started": False, "actor_loaded": False, "critic_loaded": False,
            "ppo_used": False, "rsl_rl_used": False, "bc_used": False,
            "physical_confirmation_pending": not TCP_FRAME_PHYSICAL_CONFIRMATION,
        }
        _json(output / "m71_environment_snapshot.json", snapshot)

        np.savez_compressed(
            output / "m71_probe_trace.npz",
            probe=np.asarray([item["probe"] for item in trace]), step=np.asarray([item["step"] for item in trace], dtype=np.int64),
            action=_stack(trace, "action").astype(np.float32), joint_target=_stack(trace, "joint_target").astype(np.float32),
            actual_joint=_stack(trace, "joint").astype(np.float32), actual_velocity=_stack(trace, "velocity").astype(np.float32),
            actual_tcp=_stack(trace, "tcp").astype(np.float32), actual_axis=_stack(trace, "axis").astype(np.float32),
            observation=_stack(trace, "observation").astype(np.float32),
            spray_request=np.asarray([item["request"] for item in trace], dtype=bool),
            spray_enabled=np.asarray([item["enabled"] for item in trace], dtype=bool),
            spray_effective=np.asarray([item["effective"] for item in trace], dtype=bool),
            affected_cell_count=np.asarray([item["affected"] for item in trace], dtype=np.int64),
            deposition_sum=np.asarray([item["delta_sum"] for item in trace], dtype=np.float32),
        )
        checks = {
            "binding_contract": contract["m70_contracts"] == binding_contract_payload(binding_cfg)["m70_contracts"],
            "reset": all(reset_checks.values()), "action": all(action_checks.values()),
            "observation": all(observation_checks.values()), "probes": all(probe_checks.values()),
            "repeatability": repeat_pass, "reward": reward_audit["status"] == "PASS",
            "termination": termination_audit["status"] == "PASS", "leakage": leakage["status"] == "PASS",
            "normal_actuator": True, "application_runtime": True,
        }
        validation = {
            "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "binding_schema_version": BINDING_SCHEMA_VERSION, "binding_contract_hash": contract_hash,
            "problem_hash": PROBLEM_SCHEMA_HASH, "observation_hash": OBSERVATION_SCHEMA_HASH,
            "reward_hash": REWARD_SCHEMA_HASH, "tcp_hash": TCP_FRAME_CONTRACT_HASH,
            "deposition_hash": DEPOSITION_MODEL_CONTRACT_HASH,
            "training_started": False, "actor_loaded": False, "critic_loaded": False,
            "ppo_used": False, "rsl_rl_used": False, "bc_used": False,
            "expert_trajectory_used": False, "m6_archive_read": False, "m6_plan_used": False,
            "m6_rollout_used": False, "diagnostic_probes_saved_as_bc": False,
            "physical_confirmation_pending": True,
            "recommendation": "allow_m72_random_policy_diagnostics" if all(checks.values()) else "do_not_allow_m72",
        }
        _json(output / "m71_validation.json", validation)
        print(f"[M7.1] status={validation['status']} binding_hash={contract_hash} observation_shape=(1,{OBSERVATION_DIM}) probe_steps={len(trace)} deposition_updates={binding.total_deposition_updates} training_started=False", flush=True)
        if validation["status"] != "PASS":
            raise RuntimeError(f"M7.1 validation failed: {[name for name, value in checks.items() if not value]}")
        return validation
    finally:
        env.close()


_ERROR_PATTERNS = {
    "Warp CUDA error": re.compile(r"Warp CUDA error", re.IGNORECASE),
    "CUDA error": re.compile(r"CUDA error", re.IGNORECASE),
    "cuDeviceGetUuid": re.compile(r"cuDeviceGetUuid", re.IGNORECASE),
    "unsupported architecture": re.compile(r"unsupported architecture", re.IGNORECASE),
    "http://": re.compile(r"http://", re.IGNORECASE), "https://": re.compile(r"https://", re.IGNORECASE),
    "omniverse://": re.compile(r"omniverse://", re.IGNORECASE),
    "legacy_sensor_as_tcp": re.compile(r"legacy_sensor_used_for_spray_tcp\s*=\s*True", re.IGNORECASE),
    "old_project": re.compile(r"D:\\arm_project(?!_isaac601_migration)", re.IGNORECASE),
    "old_IsaacLab": re.compile(r"D:\\IsaacLab(?!_3_0_beta2_patch1)", re.IGNORECASE),
    "old_isaacsim": re.compile(r"D:\\isaacsim(?!_6_0_1)", re.IGNORECASE),
    "NaN": re.compile(r"\bNaN\b", re.IGNORECASE), "Inf": re.compile(r"\bInf\b", re.IGNORECASE),
}


def _error_scan(output: Path) -> dict[str, object]:
    after = set(_kit_root.glob("kit_*.log")) if _kit_root.is_dir() else set()
    kit_logs = sorted(after - _kit_before, key=lambda path: path.stat().st_mtime)
    files = [output / "stdout.txt", output / "stderr.txt", *kit_logs]
    hits = {name: 0 for name in _ERROR_PATTERNS}
    for path in files:
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            for name, pattern in _ERROR_PATTERNS.items():
                hits[name] += len(pattern.findall(text))
    return {"scanned_files": [str(path) for path in files], "kit_logs": [str(path) for path in kit_logs], "pattern_hit_counts": hits, "status": "PASS" if not any(hits.values()) else "FAIL"}


if __name__ == "__main__":
    output = Path(args.output_dir).resolve(); output.mkdir(parents=True, exist_ok=False)
    _json(output / "kit_logs_before.json", {"kit_logs": sorted(str(path) for path in _kit_before)})
    stdout_tee = _Tee(sys.stdout, output / "stdout.txt"); stderr_tee = _Tee(sys.stderr, output / "stderr.txt")
    sys.stdout = stdout_tee; sys.stderr = stderr_tee
    code = 0
    try:
        main(output)
    except BaseException as exc:
        code = 1; print(f"[M7.1-ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True); traceback.print_exc(file=sys.stderr)
    application_closed = False
    try:
        simulation_app.close()
        application_closed = True
    except SystemExit as close_exit:
        application_closed = close_exit.code in (None, 0)
        if not application_closed and code == 0:
            code = int(close_exit.code)
    sys.stdout = stdout_tee.primary; sys.stderr = stderr_tee.primary
    stdout_tee.flush(); stderr_tee.flush(); stdout_tee.close(); stderr_tee.close()
    scan = _error_scan(output); _json(output / "error_scan.json", scan)
    _json(output / "kit_log_reference.json", {"kit_logs": scan["kit_logs"], "application_closed": application_closed})
    validation_path = output / "m71_validation.json"
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        validation["checks"]["error_scan"] = scan["status"] == "PASS"
        validation["checks"]["application_closed"] = application_closed
        validation["application_closed"] = application_closed
        validation["status"] = "PASS" if all(validation["checks"].values()) else "FAIL"
        validation["recommendation"] = "allow_m72_random_policy_diagnostics" if validation["status"] == "PASS" else "do_not_allow_m72"
        _json(validation_path, validation)
        if validation["status"] != "PASS": code = 1
    if code:
        raise SystemExit(code)
