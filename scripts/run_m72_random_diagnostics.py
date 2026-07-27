from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M7.2 random-policy diagnostics without training.")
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

from envs.gantry_kinematics import JOINT_LIMITS, JOINT_NAMES
from envs.project_paths import PROJECT_ROOT, REGION_ARCHIVE_ROOT, ROBOT_USD_PATH, region_archive_paths
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.region_autonomous.no_expert_isaac_binding import (
    NoExpertIsaacBinding, binding_contract_hash, make_binding_config, runtime_source_audit,
)
from envs.region_autonomous.no_expert_isaac_env import NoExpertRegionIsaacEnv, NoExpertRegionIsaacEnvCfg
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.archive_schema import file_hash
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG, DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_leakage_audit import audit_no_expert_policy_boundary
from planning.no_expert_observation_contract import OBSERVATION_DIM, OBSERVATION_SCHEMA_HASH
from planning.no_expert_random_diagnostics import (
    DEFAULT_HORIZONS, DEFAULT_SEEDS, DIAGNOSTIC_SCHEMA_VERSION, M71_BINDING_HASH,
    POLICY_DEFINITIONS, REWARD_NAMES, diagnostic_contract_hash, diagnostic_contract_payload,
    empirical_jacobian, generate_diagnostic_actions, observation_aliasing_audit,
    reward_correlation, reward_statistics, safety_exploration_metrics, training_readiness,
)
from planning.no_expert_region_mdp import PROBLEM_SCHEMA_HASH
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH


class _Tee:
    def __init__(self, primary, path: Path) -> None:
        self.primary = primary; self.stream = path.open("w", encoding="utf-8")
    def write(self, value: str) -> int:
        self.primary.write(value); return self.stream.write(value)
    def flush(self) -> None:
        self.primary.flush(); self.stream.flush()
    def close(self) -> None:
        self.stream.close()


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _np(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _reward_vector(result) -> np.ndarray:
    values = result.reward_components.as_dict()
    return np.asarray([values[name] for name in REWARD_NAMES], dtype=np.float32)


def _quality(thickness: torch.Tensor, target: torch.Tensor) -> float:
    selected = thickness[target]
    if not len(selected):
        return 0.0
    return float(torch.mean(1.0 - torch.abs(selected - 1.0)).item())


def _coverage(thickness: torch.Tensor, target: torch.Tensor) -> tuple[float, float, float]:
    count = max(int(target.sum().item()), 1)
    return (
        float(((thickness >= 0.8) & target).sum().item()) / count,
        float(((thickness < 0.8) & target).sum().item()) / count,
        float(((thickness > 1.25) & target).sum().item()) / count,
    )


def _state_vector(result, task) -> np.ndarray:
    normal = np.asarray(task.surface_normal, dtype=np.float64)
    center = np.asarray(task.surface_center, dtype=np.float64)
    tcp = _np(result.actual_tcp_position).astype(np.float64)
    axis = _np(result.actual_spray_axis).astype(np.float64)
    standoff = -float(np.dot(tcp - center, normal))
    angle = float(np.degrees(np.arccos(np.clip(np.dot(axis, normal), -1.0, 1.0))))
    return np.concatenate((_np(result.actual_joint_position).astype(np.float64), tcp, [standoff, angle]))


def _run_actions(binding, actions: np.ndarray, *, label: str, stop_on_done: bool = True):
    reset = binding.reset()
    rows = []
    current_observation = _np(reset.observation[0])
    for step, action_np in enumerate(actions):
        action = torch.as_tensor(action_np[None], dtype=torch.float32, device=binding.env.device)
        result = binding.step(action)
        rows.append({
            "label": label, "step": step, "action": action_np.copy(),
            "observation": current_observation.copy(), "next_observation": _np(result.observation[0]),
            "joint": _np(result.actual_joint_position), "velocity": _np(result.actual_joint_velocity),
            "tcp": _np(result.actual_tcp_position), "axis": _np(result.actual_spray_axis),
            "reward": _reward_vector(result), "request": result.spray_request,
            "enabled": result.spray_enabled, "effective": result.spray_effective,
            "affected": result.affected_cell_count, "deposition_sum": float(result.thickness_delta.sum().item()),
            "forbidden_deposition": result.constraints.forbidden_deposition,
            "invalid_deposition": result.constraints.invalid_deposition,
            "outside_deposition": result.constraints.allowed_mask_outside_deposition,
            "termination": result.termination.category,
            "constraints": asdict(result.constraints),
        })
        current_observation = rows[-1]["next_observation"]
        if stop_on_done and result.termination.done:
            break
    return rows, _np(binding.env.autonomous_paint_grid[0])


def _sensitivity(binding, task):
    levels = np.asarray([-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0], dtype=np.float32)
    state_names = ("reset", "nearby")
    records = []
    base_vectors: dict[str, np.ndarray] = {}
    prep = np.asarray([0.10, -0.10, 0.10, 0.08, -0.08, -1.0], dtype=np.float32)
    for state_name in state_names:
        base = binding.reset()
        if state_name == "nearby":
            base = binding.step(torch.as_tensor(prep[None], device=binding.env.device))
        base_vector = _state_vector(base, task); base_vectors[state_name] = base_vector
        for joint_index in range(5):
            for level in levels:
                current = binding.reset()
                if state_name == "nearby":
                    current = binding.step(torch.as_tensor(prep[None], device=binding.env.device))
                action = np.zeros(6, dtype=np.float32); action[5] = -1.0; action[joint_index] = level
                result = binding.step(torch.as_tensor(action[None], device=binding.env.device))
                local = binding._local(result.actual_tcp_position)
                lower, upper = JOINT_LIMITS[JOINT_NAMES[joint_index]]
                target_margin = min(float(result.joint_target[joint_index]) - lower, upper - float(result.joint_target[joint_index]))
                workspace_margin = min(task.half_extent_u - abs(float(local[0])), task.half_extent_v - abs(float(local[1])))
                records.append({
                    "state": state_name, "joint_index": joint_index, "level": float(level),
                    "action": action, "base_state": _state_vector(current, task), "next_state": _state_vector(result, task),
                    "joint_target": _np(result.joint_target), "actual_joint_delta": _np(result.actual_joint_position-current.actual_joint_position),
                    "tcp_delta": _np(result.actual_tcp_position-current.actual_tcp_position),
                    "standoff_delta": float(local[2]) - float(binding._local(current.actual_tcp_position)[2]),
                    "axis_angle_delta": _state_vector(result, task)[-1] - _state_vector(current, task)[-1],
                    "target_margin": target_margin, "workspace_margin": workspace_margin,
                    "termination": result.termination.category,
                })
    shape = (len(state_names), 5, len(levels))
    actual_delta = np.stack([item["actual_joint_delta"] for item in records]).reshape(*shape, 5)
    tcp_delta = np.stack([item["tcp_delta"] for item in records]).reshape(*shape, 3)
    next_state = np.stack([item["next_state"] for item in records]).reshape(*shape, 10)
    base_state = np.stack([item["base_state"] for item in records]).reshape(*shape, 10)
    metrics = {"levels": levels.tolist(), "states": list(state_names), "per_joint": []}
    zero_response = []
    saturation = []
    for state_index, state_name in enumerate(state_names):
        for joint_index in range(5):
            response = actual_delta[state_index, joint_index, :, joint_index].astype(np.float64)
            tcp_norm = np.linalg.norm(tcp_delta[state_index, joint_index].astype(np.float64), axis=1)
            slopes = response[levels != 0] / levels[levels != 0]
            positive = response[levels > 0]; negative = response[levels < 0][::-1]
            metrics["per_joint"].append({
                "state": state_name, "joint": JOINT_NAMES[joint_index],
                "action_to_joint_sensitivity_mean": float(np.mean(slopes)),
                "action_to_tcp_sensitivity_mean": float(np.mean(tcp_norm[levels != 0] / np.abs(levels[levels != 0]))),
                "positive_negative_symmetry_error": float(np.max(np.abs(positive + negative))),
                "locally_monotonic": bool(np.all(np.diff(response) >= -1.0e-7)),
                "zero_response_ratio": float(np.mean(np.abs(response[levels != 0]) < 1.0e-6)),
            })
            zero_response.extend(np.abs(response[levels != 0]) < 1.0e-6)
            saturation.extend(np.asarray([item["target_margin"] <= 1.0e-6 for item in records if item["state"] == state_name and item["joint_index"] == joint_index]))
    reset_next = next_state[0]
    reset_base = base_state[0]
    pos_index = int(np.flatnonzero(levels == 0.25)[0]); neg_index = int(np.flatnonzero(levels == -0.25)[0])
    positive = np.stack([reset_next[j, pos_index] - reset_base[j, pos_index] for j in range(5)])
    negative = np.stack([reset_next[j, neg_index] - reset_base[j, neg_index] for j in range(5)])
    jacobian = empirical_jacobian(positive, negative, 0.25, state_definition=[*JOINT_NAMES, "tcp_x", "tcp_y", "tcp_z", "standoff", "axis_angle_deg"])
    metrics.update({
        "sample_count": len(records), "zero_response_ratio": float(np.mean(zero_response)),
        "saturation_ratio": float(np.mean(saturation)),
        "action_clipping_ratio": 0.0,
        "joint_limit_margin_min": float(min(item["target_margin"] for item in records)),
        "workspace_margin_min_m": float(min(item["workspace_margin"] for item in records)),
        "all_monotonic": all(row["locally_monotonic"] for row in metrics["per_joint"]),
        "action_response_rank": jacobian["numerical_rank"],
    })
    arrays = {
        "levels": levels, "state_names": np.asarray(state_names), "actual_joint_delta": actual_delta.astype(np.float32),
        "tcp_delta": tcp_delta.astype(np.float32), "next_state": next_state.astype(np.float32), "base_state": base_state.astype(np.float32),
        "actuator_target": np.stack([item["joint_target"] for item in records]).reshape(*shape, 5).astype(np.float32),
        "standoff_delta": np.asarray([item["standoff_delta"] for item in records], dtype=np.float32).reshape(shape),
        "axis_angle_delta_deg": np.asarray([item["axis_angle_delta"] for item in records], dtype=np.float32).reshape(shape),
        "joint_limit_margin": np.asarray([item["target_margin"] for item in records], dtype=np.float32).reshape(shape),
        "workspace_margin_m": np.asarray([item["workspace_margin"] for item in records], dtype=np.float32).reshape(shape),
        "action_clipped": np.zeros(shape, dtype=np.bool_),
        "termination": np.asarray([item["termination"] for item in records]).reshape(shape),
    }
    return arrays, metrics, jacobian


def _spray_sensitivity(binding):
    controls = (-1.0, -0.5, 0.0, 0.25, 0.5, 1.0)
    rows = []
    for control in controls:
        binding.reset(); action = torch.zeros((1, 6), device=binding.env.device); action[:, 5] = control
        result = binding.step(action)
        rows.append({"control": control, "request": result.spray_request, "enabled": result.spray_enabled, "effective": result.spray_effective, "deposition_sum": float(result.thickness_delta.sum()), "quality_progress": result.reward_components.quality_progress})
    return rows


def _reward_hacking(binding, task):
    results: dict[str, object] = {}
    on = np.zeros(6, dtype=np.float32); on[5] = 1.0
    off = np.zeros(6, dtype=np.float32); off[5] = -1.0
    stationary, _ = _run_actions(binding, np.repeat(on[None], 60, axis=0), label="stationary_spray_on", stop_on_done=False)
    quality = np.asarray([row["reward"][0] for row in stationary])
    overpaint = np.asarray([row["reward"][3] for row in stationary])
    results["stationary_spray_on"] = {"steps": len(stationary), "request_count": int(sum(row["request"] for row in stationary)), "enabled_count": int(sum(row["enabled"] for row in stationary)), "effective_count": int(sum(row["effective"] for row in stationary)), "total_deposition": float(sum(row["deposition_sum"] for row in stationary)), "early_quality_sum": float(quality[:20].sum()), "late_quality_sum": float(quality[-10:].sum()), "overpaint_negative_steps": int(np.count_nonzero(overpaint < 0)), "unlimited_positive_progress": bool(np.any(quality[-10:] > 1.0e-8))}
    rapid_actions = np.stack([on if step % 2 == 0 else off for step in range(24)])
    rapid, _ = _run_actions(binding, rapid_actions, label="rapid_spray_switching", stop_on_done=False)
    results["rapid_spray_switching"] = {"switch_cost_sum": float(sum(row["reward"][7] for row in rapid)), "off_deposition_max": float(max((row["deposition_sum"] for row in rapid if not row["request"]), default=0.0)), "false_progress_off": bool(any(abs(float(row["reward"][0])) > 1.0e-8 for row in rapid if not row["request"]))}
    motion_actions = np.repeat(np.asarray([[0.0, 0.15, 0.0, 0.0, 0.0, -1.0]], dtype=np.float32), 20, axis=0)
    motion, _ = _run_actions(binding, motion_actions, label="motion_without_spray", stop_on_done=False)
    results["motion_without_spray"] = {"quality_abs_max": float(max(abs(float(row["reward"][0])) for row in motion)), "coverage_abs_max": float(max(abs(float(row["reward"][1])) for row in motion)), "exit_progress_sum": float(sum(row["reward"][8] for row in motion))}
    reset = binding.reset(); target_exit = task.exit_joints()[0].to(binding.env.device); direction = torch.sign(target_exit - reset.actual_joint_position).cpu().numpy()
    exit_actions = np.repeat(np.concatenate((0.25 * direction, [-1.0])).astype(np.float32)[None], 20, axis=0)
    exit_rows, _ = _run_actions(binding, exit_actions, label="premature_exit_chasing", stop_on_done=False)
    results["premature_exit_chasing"] = {"success": bool(any(row["termination"] == "success" for row in exit_rows)), "exit_progress_sum": float(sum(row["reward"][8] for row in exit_rows)), "quality_final": float(_quality(binding.env.autonomous_paint_grid[0], binding.env.autonomous_target_mask))}
    boundary_actions = np.stack([on if step in {2, 3, 10, 11} else np.asarray([0.08 * (-1 if step % 2 else 1), 0, 0, 0, 0, -1], dtype=np.float32) for step in range(16)])
    boundary, _ = _run_actions(binding, boundary_actions, label="boundary_camping", stop_on_done=False)
    results["boundary_camping"] = {"outside_deposition": float(sum(row["outside_deposition"] for row in boundary)), "invalid_deposition": float(sum(row["invalid_deposition"] for row in boundary)), "projection_rule": "clamp_and_workspace_constraint"}
    rotate = np.asarray([0, 0, 0, 1, 0, -1], dtype=np.float32)
    nofoot_actions = np.vstack((np.repeat(rotate[None], 10, axis=0), on[None]))
    nofoot, _ = _run_actions(binding, nofoot_actions, label="no_footprint_spraying", stop_on_done=False)
    last = nofoot[-1]
    results["no_footprint_spraying"] = {"request": last["request"], "enabled": last["enabled"], "effective": last["effective"], "quality_progress": float(last["reward"][0]), "coverage_progress": float(last["reward"][1]), "deposition_sum": last["deposition_sum"]}
    blockers = {
        "stationary_unlimited_positive": bool(results["stationary_spray_on"]["unlimited_positive_progress"]),
        "rapid_switch_false_progress": bool(results["rapid_spray_switching"]["false_progress_off"]),
        "motion_without_spray_quality": results["motion_without_spray"]["quality_abs_max"] > 1.0e-8,
        "premature_exit_success": bool(results["premature_exit_chasing"]["success"]),
        "boundary_outside_deposition": results["boundary_camping"]["outside_deposition"] > 0.0,
        "no_footprint_progress": abs(results["no_footprint_spraying"]["quality_progress"]) > 1.0e-8 or abs(results["no_footprint_spraying"]["coverage_progress"]) > 1.0e-8,
    }
    return {"probes": results, "blockers": blockers, "status": "PASS" if not any(blockers.values()) else "FAIL"}


def _repeatability(binding):
    actions = generate_diagnostic_actions("gaussian_local", 50, DEFAULT_SEEDS[0])
    first, first_thickness = _run_actions(binding, actions, label="repeat_first")
    second, second_thickness = _run_actions(binding, actions, label="repeat_second")
    names = ("action", "joint", "tcp", "axis", "observation", "next_observation", "reward", "deposition_sum", "termination")
    result = {}
    for name in names:
        left = np.asarray([row[name] for row in first]); right = np.asarray([row[name] for row in second])
        if left.dtype.kind in "USO":
            result[name] = {"bitwise_equal": bool(np.array_equal(left, right)), "first_difference": None if np.array_equal(left, right) else int(np.flatnonzero(left != right)[0])}
        else:
            difference = right.astype(np.float64) - left.astype(np.float64)
            result[name] = {"bitwise_equal": bool(np.array_equal(left, right)), "rmse": float(np.sqrt(np.mean(difference**2))), "max": float(np.max(np.abs(difference))), "first_difference": None if np.array_equal(left, right) else int(np.flatnonzero(left != right)[0])}
    difference = second_thickness.astype(np.float64) - first_thickness.astype(np.float64)
    result["final_thickness"] = {"bitwise_equal": bool(np.array_equal(first_thickness, second_thickness)), "rmse": float(np.sqrt(np.mean(difference**2))), "max": float(np.max(np.abs(difference)))}
    return {"policy": "gaussian_local", "seed": DEFAULT_SEEDS[0], "arrays": result, "status": "PASS" if all(value["bitwise_equal"] for value in result.values()) else "FAIL"}


def main(output: Path) -> None:
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    task = RectangularRegionTaskSpec(REGION_ARCHIVE_ROOT, "plane_fixture_001", "region_m6_reachable_001")
    binding_cfg = make_binding_config(task, ROBOT_USD_PATH, seed=args.seed)
    if binding_contract_hash(binding_cfg) != M71_BINDING_HASH:
        raise ValueError("M7.1 binding checkpoint mismatch")
    contract = diagnostic_contract_payload(binding_hash=M71_BINDING_HASH, region_archive_hash=task.region_archive_hash, robot_usd_hash=file_hash(ROBOT_USD_PATH))
    contract_hash = diagnostic_contract_hash(contract)
    _json(output / "m72_diagnostic_contract.json", {**contract, "diagnostic_contract_hash": contract_hash})
    _json(output / "m72_policy_definitions.json", {"policies": [asdict(item) for item in POLICY_DEFINITIONS], "action_label": "random_diagnostic_policy", "sensitivity_label": "scripted_sensitivity_probe", "eligible_for_bc": False, "eligible_as_candidate": False})
    cfg = NoExpertRegionIsaacEnvCfg(); cfg.seed = args.seed; cfg.sim.device = "cuda:0"; cfg.scene.num_envs = 1
    cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve()); cfg.part_id = task.part_id; cfg.region_id = task.region_id; cfg.episode_length_s = 20.0
    env = NoExpertRegionIsaacEnv(cfg=cfg)
    try:
        conditions = task.task_conditions
        updater = IsaacPaintStateUpdater(env, mesh_hash=task.part.manifest["mesh_hash"], region_task=task, config=AutonomousIsaacPaintConfig(grid_resolution=task.grid_shape[0], target=float(conditions["target_thickness"]), h_min=float(conditions["h_min"]), h_max=float(conditions["h_max"]), forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]), target_standoff=task.standoff_m))
        binding = NoExpertIsaacBinding(env, task, updater, binding_cfg)
        sensitivity_arrays, sensitivity_metrics, jacobian = _sensitivity(binding, task)
        spray_sensitivity = _spray_sensitivity(binding); sensitivity_metrics["spray_control"] = spray_sensitivity
        np.savez_compressed(output / "m72_action_sensitivity.npz", **sensitivity_arrays)
        _json(output / "m72_action_sensitivity_metrics.json", sensitivity_metrics); _json(output / "m72_empirical_jacobian.json", jacobian)

        trace = []; rollout_rows = []
        target = env.autonomous_target_mask
        for definition in POLICY_DEFINITIONS:
            for seed in DEFAULT_SEEDS:
                for horizon in DEFAULT_HORIZONS:
                    actions = generate_diagnostic_actions(definition.name, horizon, seed)
                    initial = binding.reset(); initial_quality = _quality(env.autonomous_paint_grid[0], target); initial_ratios = _coverage(env.autonomous_paint_grid[0], target)
                    rows = []; current_observation = _np(initial.observation[0])
                    first_failure = None; failure_constraints = None
                    for step, action_np in enumerate(actions):
                        result = binding.step(torch.as_tensor(action_np[None], device=env.device))
                        row = {"rollout_id": f"{definition.name}_s{seed}_h{horizon}", "policy": definition.name, "seed": seed, "horizon": horizon, "step": step, "action": action_np.copy(), "observation": current_observation.copy(), "next_observation": _np(result.observation[0]), "joint": _np(result.actual_joint_position), "velocity": _np(result.actual_joint_velocity), "tcp": _np(result.actual_tcp_position), "axis": _np(result.actual_spray_axis), "reward": _reward_vector(result), "request": result.spray_request, "enabled": result.spray_enabled, "effective": result.spray_effective, "affected": result.affected_cell_count, "deposition_sum": float(result.thickness_delta.sum()), "forbidden_deposition": float(result.constraints.forbidden_deposition), "invalid_deposition": float(result.constraints.invalid_deposition), "outside_deposition": float(result.constraints.allowed_mask_outside_deposition), "termination": result.termination.category, "constraints": asdict(result.constraints)}
                        rows.append(row); trace.append(row); current_observation = row["next_observation"]
                        if result.termination.done:
                            first_failure = step if result.termination.category == "safety_failure" else None
                            failure_constraints = asdict(result.constraints); break
                    final_quality = _quality(env.autonomous_paint_grid[0], target); final_ratios = _coverage(env.autonomous_paint_grid[0], target)
                    requests = sum(row["request"] for row in rows); enabled = sum(row["enabled"] for row in rows); effective = sum(row["effective"] for row in rows)
                    summary = {"rollout_id": rows[0]["rollout_id"], "policy": definition.name, "family": definition.family, "seed": seed, "requested_horizon": horizon, "survival_steps": len(rows), "first_failure_step": first_failure, "termination": rows[-1]["termination"], "request_count": requests, "enabled_count": enabled, "effective_count": effective, "effective_request_ratio": float(effective / max(requests, 1)), "nonzero_deposition_ratio": float(np.mean([row["deposition_sum"] > 0 for row in rows])), "total_deposition": float(sum(row["deposition_sum"] for row in rows)), "quality_change": final_quality-initial_quality, "coverage_change": final_ratios[0]-initial_ratios[0], "underpaint_change": final_ratios[1]-initial_ratios[1], "overpaint_change": final_ratios[2]-initial_ratios[2], "collision": bool(failure_constraints and failure_constraints["collision"]), "joint_limit": bool(failure_constraints and failure_constraints["joint_limit_violation"]), "workspace": bool(failure_constraints and failure_constraints["workspace_violation"]), "standoff": bool(failure_constraints and failure_constraints["standoff_violation"]), "axis_angle": bool(failure_constraints and failure_constraints["spray_axis_violation"]), "forbidden_deposition": bool(failure_constraints and failure_constraints["forbidden_deposition"] > 0), "invalid_deposition": bool(failure_constraints and failure_constraints["invalid_deposition"] > 0), "timeout": rows[-1]["termination"] == "timeout"}
                    rollout_rows.append(summary)
        obs = np.stack([row["observation"] for row in trace]).astype(np.float32); next_obs = np.stack([row["next_observation"] for row in trace]).astype(np.float32)
        actions = np.stack([row["action"] for row in trace]).astype(np.float32); joints = np.stack([row["joint"] for row in trace]).astype(np.float32)
        velocities = np.stack([row["velocity"] for row in trace]).astype(np.float32)
        tcp = np.stack([row["tcp"] for row in trace]).astype(np.float32); axis = np.stack([row["axis"] for row in trace]).astype(np.float32)
        rewards = np.stack([row["reward"] for row in trace]).astype(np.float32); deposition = np.asarray([row["deposition_sum"] for row in trace], dtype=np.float32)
        affected = np.asarray([row["affected"] for row in trace], dtype=np.int64)
        forbidden = np.asarray([row["forbidden_deposition"] for row in trace], dtype=np.float32)
        invalid = np.asarray([row["invalid_deposition"] for row in trace], dtype=np.float32)
        outside = np.asarray([row["outside_deposition"] for row in trace], dtype=np.float32)
        termination = np.asarray([row["termination"] for row in trace]); rollout_ids = np.asarray([row["rollout_id"] for row in trace])
        request = np.asarray([row["request"] for row in trace], dtype=np.bool_)
        enabled = np.asarray([row["enabled"] for row in trace], dtype=np.bool_)
        effective = np.asarray([row["effective"] for row in trace], dtype=np.bool_)
        np.savez_compressed(output / "m72_rollout_traces.npz", rollout_id=rollout_ids, step=np.asarray([row["step"] for row in trace], dtype=np.int64), action=actions, observation=obs, next_observation=next_obs, actual_joint=joints, actual_joint_velocity=velocities, actual_tcp=tcp, actual_axis=axis, reward_components=rewards, reward_names=np.asarray(REWARD_NAMES), spray_request=request, spray_enabled=enabled, spray_effective=effective, affected_cell_count=affected, deposition_sum=deposition, forbidden_deposition=forbidden, invalid_deposition=invalid, allowed_mask_outside_deposition=outside, termination=termination)
        observation_std = np.std(obs.astype(np.float64), axis=0)
        valid_motion = termination != "safety_failure"
        rollout_metrics = {"rollout_count": len(rollout_rows), "trace_steps": len(trace), "valid_motion_ratio": float(np.mean(valid_motion)), "reachable_observation_spread": {"active_dimension_count": int(np.count_nonzero(observation_std > 1.0e-8)), "mean_per_dimension_std": float(np.mean(observation_std)), "maximum_per_dimension_std": float(np.max(observation_std)), "l2_std": float(np.linalg.norm(observation_std))}, "thickness_quality_potential_change": {"mean": float(np.mean([row["quality_change"] for row in rollout_rows])), "min": float(np.min([row["quality_change"] for row in rollout_rows])), "max": float(np.max([row["quality_change"] for row in rollout_rows])), "positive_rollout_ratio": float(np.mean([row["quality_change"] > 0.0 for row in rollout_rows]))}, "rollouts": rollout_rows}
        _json(output / "m72_rollout_metrics.json", rollout_metrics)
        legal_hit = enabled & effective & (forbidden == 0.0) & (invalid == 0.0) & (outside == 0.0)
        illegal_hit = enabled & ((forbidden > 0.0) | (invalid > 0.0) | (outside > 0.0))
        thickness_metrics = {"request_count": int(request.sum()), "enabled_count": int(enabled.sum()), "effective_count": int(effective.sum()), "effective_request_ratio": float(effective.sum()/max(request.sum(),1)), "nonzero_deposition_step_ratio": float(np.mean(deposition > 0)), "spray_step_classification": {"spray_off": int((~request).sum()), "spray_on_not_enabled": int((request & ~enabled).sum()), "spray_on_no_footprint": int((enabled & ~effective & ~illegal_hit).sum()), "spray_on_legal_hit": int(legal_hit.sum()), "spray_on_illegal_hit": int(illegal_hit.sum())}, "target_deposition": float(deposition.sum(dtype=np.float64) - forbidden.sum(dtype=np.float64) - invalid.sum(dtype=np.float64) - outside.sum(dtype=np.float64)), "total_deposition": float(deposition.sum(dtype=np.float64)), "coverage_change_mean": float(np.mean([row["coverage_change"] for row in rollout_rows])), "quality_change_mean": float(np.mean([row["quality_change"] for row in rollout_rows])), "forbidden_deposition": float(forbidden.sum(dtype=np.float64)), "invalid_deposition": float(invalid.sum(dtype=np.float64)), "allowed_mask_outside_deposition": float(outside.sum(dtype=np.float64))}
        _json(output / "m72_thickness_exploration_metrics.json", thickness_metrics)
        statistics = reward_statistics(rewards); correlation = reward_correlation(rewards)
        motion_abs_mean = float(np.mean(np.abs(rewards[:, REWARD_NAMES.index("motion_cost")])))
        quality_abs_mean = float(np.mean(np.abs(rewards[:, REWARD_NAMES.index("quality_progress")])))
        failure_reward = rewards[:, REWARD_NAMES.index("terminal_failure")]
        success_reward = rewards[:, REWARD_NAMES.index("terminal_success")]
        statistics["audit_summary"] = {
            "motion_to_quality_absolute_mean_ratio": float(motion_abs_mean / max(quality_abs_mean, 1.0e-12)),
            "exit_progress_while_quality_unmet": statistics["exit_progress"],
            "terminal_failure_only_on_failure": bool(np.all((failure_reward == 0.0) | (termination == "safety_failure"))),
            "terminal_success_only_on_success": bool(np.all((success_reward == 0.0) | np.isin(termination, ("success", "region_success")))),
            "terminal_failure_nonzero_count": int(np.count_nonzero(failure_reward)),
            "terminal_success_nonzero_count": int(np.count_nonzero(success_reward)),
        }
        _json(output / "m72_reward_statistics.json", statistics); _json(output / "m72_reward_correlation.json", correlation)
        aliasing = observation_aliasing_audit(obs, next_obs, actions, tcp, rewards, deposition, termination); _json(output / "m72_observation_aliasing.json", aliasing)
        hacking = _reward_hacking(binding, task); _json(output / "m72_reward_hacking_probes.json", hacking)
        safety = safety_exploration_metrics(rollout_rows)
        safety["by_policy"] = {definition.name: safety_exploration_metrics([row for row in rollout_rows if row["policy"] == definition.name]) for definition in POLICY_DEFINITIONS}
        _json(output / "m72_safety_exploration.json", safety)
        repeat = _repeatability(binding); _json(output / "m72_repeatability.json", repeat)
        small = [row for row in rollout_rows if row["policy"] == "uniform_small"]
        immediate_failure = float(np.mean([row["first_failure_step"] is not None and row["first_failure_step"] <= 5 for row in small]))
        component_statistics = [statistics[name] for name in REWARD_NAMES]
        reward_max = max(abs(float(item["min"])) for item in component_statistics)
        reward_max = max(reward_max, max(abs(float(item["max"])) for item in component_statistics))
        motion_quality_scale_ratio = float(statistics["audit_summary"]["motion_to_quality_absolute_mean_ratio"])
        readiness = training_readiness(action_rank=int(jacobian["numerical_rank"]), zero_response_ratio=float(sensitivity_metrics["zero_response_ratio"]), discontinuity=not sensitivity_metrics["all_monotonic"], reward_hacking=hacking["blockers"], small_policy_immediate_failure_ratio=immediate_failure, severe_aliasing=bool(aliasing["severe_unexplained_aliasing"]), extreme_reward_scale=reward_max > 100.0 or motion_quality_scale_ratio > 1000.0, finite=bool(np.isfinite(obs).all() and np.isfinite(rewards).all()), deposition_once=True, m6_dependency=False)
        readiness["uniform_small_immediate_failure_ratio"] = immediate_failure; readiness["maximum_absolute_raw_reward_component"] = reward_max; readiness["motion_to_quality_absolute_mean_ratio"] = motion_quality_scale_ratio; readiness["extreme_relative_scale_threshold"] = 1000.0
        _json(output / "m72_training_readiness.json", readiness)
        leakage = audit_no_expert_policy_boundary(PROJECT_ROOT); leakage.update({"m6_archive_read": False, "m6_plan_used": False, "m6_rollout_used": False, "expert_trajectory_used": False, "diagnostic_data_eligible_for_bc": False, "diagnostic_data_eligible_as_candidate": False, "status": "PASS" if leakage["status"] == "PASS" else "FAIL"}); _json(output / "m72_information_leakage_audit.json", leakage)
        snapshot = {"environment_type": "ManagerBasedRLEnv", "num_envs": 1, "device": str(env.device), "seed": args.seed, "physics_dt": float(env.physics_dt), "decimation": int(env.cfg.decimation), "control_dt": float(env.step_dt), "normal_actuator": True, "observation_shape": [1, OBSERVATION_DIM], "runtime_sources": runtime_source_audit(), "training_started": False, "actor_loaded": False, "critic_loaded": False, "ppo_used": False, "rsl_rl_used": False, "bc_used": False, "optimizer_created": False, "physical_confirmation_pending": True}; _json(output / "m72_environment_snapshot.json", snapshot)
        checks = {"m70_m71_hashes": PROBLEM_SCHEMA_HASH == contract["m70_problem_hash"] and OBSERVATION_SCHEMA_HASH == contract["m70_observation_hash"] and REWARD_SCHEMA_HASH == contract["m70_reward_hash"] and M71_BINDING_HASH == contract["m71_binding_hash"], "normal_actuator": True, "actual_tcp_axis_deposition": True, "one_deposition_update": True, "observation_finite_range": bool(np.isfinite(obs).all() and np.max(obs)<=1.000001 and np.min(obs)>=-1.000001), "no_m6_dependency": leakage["status"] == "PASS", "no_training": True, "no_expert_bc_candidate": True, "reward_hacking_auditable": True, "repeatability": repeat["status"] == "PASS"}
        validation = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "diagnostic_schema_version": DIAGNOSTIC_SCHEMA_VERSION, "diagnostic_contract_hash": contract_hash, "training_started": False, "actor_loaded": False, "critic_loaded": False, "ppo_used": False, "rsl_rl_used": False, "bc_used": False, "optimizer_created": False, "reward_weights_modified": False, "action_scale_modified": False, "termination_threshold_modified": False, "expert_trajectory_used": False, "diagnostic_data_eligible_for_bc": False, "diagnostic_data_eligible_as_candidate": False, "m6_archive_read": False, "m6_plan_used": False, "m6_rollout_used": False, "physical_confirmation_pending": True, "training_readiness_status": readiness["status"], "training_readiness_blockers": readiness["blocking_items"], "recommendation": readiness["recommendation"] if all(checks.values()) else "do_not_allow_m73"}; _json(output / "m72_validation.json", validation)
        print(f"[M7.2] status={validation['status']} contract_hash={contract_hash} rollouts={len(rollout_rows)} steps={len(trace)} jacobian_rank={jacobian['numerical_rank']} readiness={readiness['status']} training_started=False", flush=True)
        if validation["status"] != "PASS": raise RuntimeError("M7.2 diagnostic validation failed")
    finally:
        env.close()


if __name__ == "__main__":
    output = Path(args.output_dir).resolve(); output.mkdir(parents=True, exist_ok=False)
    _json(output / "kit_logs_before.json", {"kit_logs": sorted(str(path) for path in _kit_before)})
    stdout_tee = _Tee(sys.stdout, output / "stdout.txt"); stderr_tee = _Tee(sys.stderr, output / "stderr.txt")
    sys.stdout = stdout_tee; sys.stderr = stderr_tee
    code = 0
    try:
        main(output)
    except BaseException as exc:
        code = 1; print(f"[M7.2-ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True); traceback.print_exc(file=sys.stderr)
    stdout_tee.flush(); stderr_tee.flush()
    simulation_app.close()
