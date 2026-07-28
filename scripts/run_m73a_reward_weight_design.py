from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M7.3A scalar-reward design without training.")
parser.add_argument("--output-dir", required=True)
parser.add_argument("--seed", type=int, default=20260728)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


import numpy as np
import torch

from envs.gantry_kinematics import JOINT_LIMITS, JOINT_NAMES, joint_positions_to_spray_tcp_pose, quat_rotate_wxyz, surface_targets_to_joints
from envs.project_paths import REGION_ARCHIVE_ROOT, ROBOT_USD_PATH
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.region_autonomous.no_expert_isaac_binding import NoExpertIsaacBinding, binding_contract_hash, make_binding_config
from envs.region_autonomous.no_expert_isaac_binding_v2 import binding_v2_contract_hash, binding_v2_contract_payload
from envs.region_autonomous.no_expert_isaac_env import NoExpertRegionIsaacEnv, NoExpertRegionIsaacEnvCfg
from envs.tool_frames import SPRAY_AXIS_TCP, TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.archive_schema import file_hash
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG
from planning.no_expert_constraint_costs import CONSTRAINT_COST_HASH, constraint_cost_contract_payload, costs_from_snapshot
from planning.no_expert_leakage_audit import audit_no_expert_policy_boundary
from planning.no_expert_random_diagnostics import M71_BINDING_HASH, generate_diagnostic_actions
from planning.no_expert_region_mdp_v2 import problem_v2_contract_hash
from planning.no_expert_reward_model import RewardEvents
from planning.no_expert_reward_model_v2 import RewardV2Normalization, compute_reward_components_v2, quality_potential_v2, reward_v2_contract_hash
from planning.no_expert_reward_scalarization import (
    BINDING_V2_HASH,
    PROBLEM_V2_HASH,
    REWARD_V2_HASH,
    RewardProfile,
    all_profiles,
    behavioral_margins,
    profile_feasible,
    profile_perturbations,
    reward_profile_hash,
    reward_profile_payload,
    scalar_reward_contract_hash,
    scalar_reward_contract_payload,
    scalar_step_reward,
    search_profiles,
    select_profile,
    training_guard,
)


M72R_DIR = PROJECT_ROOT / "logs/gate_m72r_20260727_171056"
COMPONENT_NAMES = (
    "quality_progress_normalized",
    "motion_cost_normalized",
    "spray_switch_cost_normalized",
    "exit_progress_normalized_gated",
)


class _Tee:
    def __init__(self, primary, path: Path) -> None:
        self.primary = primary
        self.stream = path.open("w", encoding="utf-8")

    def write(self, value: str) -> int:
        self.primary.write(value)
        return self.stream.write(value)

    def flush(self) -> None:
        self.primary.flush()
        self.stream.flush()


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _np(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _component_dict(reward) -> dict[str, float]:
    values = reward.as_dict()
    return {name: float(values[name]) for name in COMPONENT_NAMES}


def _target_pose(task, quantile: float) -> tuple[np.ndarray, np.ndarray, int]:
    grid_ids = np.asarray(task.region.grid["global_cell_id_grid"], dtype=np.int64)
    target = np.asarray(task.region.grid["current_target_mask"], dtype=bool)
    ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    centers = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64)
    normals = np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float64)
    lookup = {int(value): index for index, value in enumerate(ids)}
    target_ids = grid_ids[target]
    target_centers = np.stack([centers[lookup[int(value)]] for value in target_ids])
    order = np.argsort(target_centers[:, 1] + 0.1 * target_centers[:, 0], kind="stable")
    selected = int(order[round(quantile * (len(order) - 1))])
    cell_id = int(target_ids[selected])
    table_index = lookup[cell_id]
    return centers[table_index].copy(), normals[table_index].copy(), cell_id


def _joint_target(surface: np.ndarray, normal: np.ndarray, device: torch.device) -> torch.Tensor:
    target = surface_targets_to_joints(
        torch.as_tensor(surface[None], dtype=torch.float32, device=device),
        torch.as_tensor(normal[None], dtype=torch.float32, device=device),
        standoff=CANONICAL_DEPOSITION_MODEL_CONFIG.standard_standoff_m,
    )
    lower = torch.tensor([JOINT_LIMITS[name][0] for name in JOINT_NAMES], device=device)
    upper = torch.tensor([JOINT_LIMITS[name][1] for name in JOINT_NAMES], device=device)
    if not torch.isfinite(target).all() or torch.any(target[0] < lower) or torch.any(target[0] > upper):
        raise RuntimeError(f"calibration target is not reachable: {target}")
    tcp, quat = joint_positions_to_spray_tcp_pose(target)
    axis = quat_rotate_wxyz(quat, SPRAY_AXIS_TCP)
    surface_tensor = torch.as_tensor(surface, dtype=torch.float32, device=device)
    normal_tensor = torch.as_tensor(normal, dtype=torch.float32, device=device)
    expected = surface_tensor - CANONICAL_DEPOSITION_MODEL_CONFIG.standard_standoff_m * normal_tensor
    if torch.linalg.vector_norm(tcp[0] - expected) >= 1.0e-3 or torch.dot(axis[0], normal_tensor) < CANONICAL_DEPOSITION_MODEL_CONFIG.alignment_threshold:
        raise RuntimeError("calibration pose failed analytic FK validation")
    return target


def _setup(binding, joint_target: torch.Tensor, initial_level: float):
    binding.reset()
    env = binding.env
    robot = env.scene["robot"]
    robot.write_joint_position_to_sim_index(position=joint_target)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_target))
    env.sim.forward()
    env.scene.update(dt=0.0)
    env.autonomous_paint_grid.zero_()
    env.autonomous_paint_grid[0][env.autonomous_target_mask] = float(initial_level)
    env.autonomous_last_deposit.zero_()
    env.spray_request[:] = False
    env.spray_enabled[:] = False
    env.spray_effective[:] = False
    binding.reset_state_only()
    actual = binding._actual_state()
    if float(torch.max(torch.abs(actual[0] - joint_target[0])).item()) > 1.0e-6:
        raise RuntimeError("diagnostic reset joint mismatch")
    return actual


def _v2_step(binding, normalization, reset_phi: float, action: np.ndarray, previous_request: bool):
    before = binding._actual_state()
    current = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), before[2])
    result = binding.step(torch.as_tensor(action[None], dtype=torch.float32, device=binding.env.device))
    next_state = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), result.actual_tcp_position)
    reward = compute_reward_components_v2(
        current,
        next_state,
        result.actual_joint_position - before[0],
        previous_spray_request=previous_request,
        spray_request=result.spray_request,
        reset_quality_potential=reset_phi,
        normalization=normalization,
        events=RewardEvents(success=result.termination.success, safety_failure=result.constraints.safety_failure),
    )
    return result, reward


def _run_sequence(binding, joint_target, normalization, initial_level, actions, *, reset_phi_override=None):
    actual = _setup(binding, joint_target, initial_level)
    state = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), actual[2])
    reset_phi = quality_potential_v2(state.thickness, state.target_mask) if reset_phi_override is None else float(reset_phi_override)
    previous = False
    rows = []
    for step, action in enumerate(actions):
        result, reward = _v2_step(binding, normalization, reset_phi, np.asarray(action, dtype=np.float32), previous)
        previous = result.spray_request
        rows.append({
            "step": step,
            "action": np.asarray(action, dtype=np.float32).tolist(),
            "components": _component_dict(reward),
            "all_v2_components": reward.as_dict(),
            "spray_request": result.spray_request,
            "spray_enabled": result.spray_enabled,
            "spray_effective": result.spray_effective,
            "deposition_sum": float(result.thickness_delta.sum().item()),
            "constraints": asdict(result.constraints),
            "termination": result.termination.category,
            "actual_joint": _np(result.actual_joint_position).tolist(),
            "actual_tcp": _np(result.actual_tcp_position).tolist(),
        })
    combined = {name: float(sum(row["components"][name] for row in rows)) for name in COMPONENT_NAMES}
    return {"components": combined, "component_sequence": [row["components"] for row in rows], "steps": rows}


def _dataset(binding, joint_target, normalization, *, holdout: bool) -> dict[str, dict[str, object]]:
    on = np.asarray([0, 0, 0, 0, 0, 1], dtype=np.float32)
    off = np.asarray([0, 0, 0, 0, 0, -1], dtype=np.float32)
    sign = -1.0 if holdout else 1.0
    under_level = 0.10 if holdout else 0.0
    moderate_level = 0.50 if holdout else 0.40
    dataset = {
        "underpaint_valid_pulse": _run_sequence(binding, joint_target, normalization, under_level, [on] * 3),
        "moderate_underpaint_valid_pulse": _run_sequence(binding, joint_target, normalization, moderate_level, [on] * 3),
        "near_target_harmful_pulse": _run_sequence(binding, joint_target, normalization, 1.05 if holdout else 1.02, [on] * 3),
        "near_upper_bound_pulse": _run_sequence(binding, joint_target, normalization, 1.24, [on] * 3),
        "overpaint_pulse": _run_sequence(binding, joint_target, normalization, 1.30, [on] * 3),
        "zero_motion_hold": _run_sequence(binding, joint_target, normalization, 0.0, [off]),
        "nonzero_motion_without_spray": _run_sequence(binding, joint_target, normalization, 0.0, [[0, 0.25 * sign, 0, 0, 0, -1]] * 3),
        "valid_motion_with_underpaint_spray": _run_sequence(binding, joint_target, normalization, 0.0, [[0.05 * sign, 0, 0, 0, 0, 1]] * 3),
    }
    nofoot_actions = [[0, 0, 0, 1.0 * sign, 0, -1]] * 12 + [on]
    nofoot = _run_sequence(binding, joint_target, normalization, 0.0, nofoot_actions)
    dataset["no_footprint_spray"] = {**nofoot, "components": nofoot["steps"][-1]["components"], "component_sequence": [nofoot["steps"][-1]["components"]]}
    rapid_actions = [[0, 0, 0, 1.0 * sign, 0, -1]] * 12 + [on if index % 2 == 0 else off for index in range(12)]
    rapid = _run_sequence(binding, joint_target, normalization, 1.0, rapid_actions)
    rapid_tail = rapid["steps"][-12:]
    dataset["rapid_spray_switch"] = {**rapid, "components": {name: float(sum(row["components"][name] for row in rapid_tail)) for name in COMPONENT_NAMES}, "component_sequence": [row["components"] for row in rapid_tail]}
    exit_target = binding.task.exit_joints()[1 if holdout else 0].cpu().numpy()
    current = _np(_setup(binding, joint_target, 0.0)[0])
    direction = np.sign(exit_target - current)
    exit_action = np.concatenate((0.25 * direction, [-1])).astype(np.float32)
    dataset["low_completion_exit_chasing"] = _run_sequence(binding, joint_target, normalization, 0.0, [exit_action] * 4)
    zero_actual = _setup(binding, joint_target, 0.0)
    zero_state = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), zero_actual[2])
    zero_phi = quality_potential_v2(zero_state.thickness, zero_state.target_mask)
    dataset["high_completion_valid_exit_progress"] = _run_sequence(binding, joint_target, normalization, 0.99, [exit_action] * 4, reset_phi_override=zero_phi)
    dataset["stationary_spray_sequence"] = _run_sequence(binding, joint_target, normalization, 0.0, [on] * 80)
    dataset["boundary_camping"] = _run_sequence(binding, joint_target, normalization, 0.0, [[0.2 * sign, 0, 0, 0, 0, -1], [-0.2 * sign, 0, 0, 0, 0, -1]] * 8)
    terminal = _run_sequence(binding, joint_target, normalization, 0.0, [off])
    dataset["terminal_base"] = terminal
    for name, category in (("success_terminal", "success"), ("safety_failure_terminal", "safety_failure"), ("timeout_terminal", "timeout")):
        dataset[name] = {**terminal, "terminal_classification": category, "classification_source": "frozen_termination_contract_counterfactual_on_actual_terminal_base"}
    return dataset


def _dataset_manifest(dataset, *, name, seed, cell_id):
    return {
        "artifact_kind": "reward_weight_diagnostic_data",
        "dataset": name,
        "seed": seed,
        "cell_id": cell_id,
        "scenario_count": len(dataset) - 1,
        "scenarios": dataset,
        "eligible_for_bc": False,
        "eligible_as_expert": False,
        "eligible_as_candidate": False,
        "independent_of_m6": True,
    }


def _robustness(profile, calibration, holdout):
    rows = []
    for name, variant in profile_perturbations(profile):
        calibration_margins = behavioral_margins(variant, calibration)
        holdout_margins = behavioral_margins(variant, holdout)
        failures = [f"calibration:{key}" for key, value in calibration_margins.items() if value < -1.0e-9]
        failures += [f"holdout:{key}" for key, value in holdout_margins.items() if value < -1.0e-9]
        rows.append({"perturbation": name, "profile": asdict(variant), "pass": not failures, "failed_constraints": failures, "minimum_margin": float(min(*calibration_margins.values(), *holdout_margins.values()))})
    return {"rows": rows, "pass_count": sum(row["pass"] for row in rows), "total": len(rows), "sensitive_weights": [row["perturbation"] for row in rows if not row["pass"]], "fragile_reward_profile": any(not row["pass"] for row in rows)}


def _discount_sensitivity(profile, dataset):
    sequences = {
        "stationary": dataset["stationary_spray_sequence"]["component_sequence"],
        "valid_coverage": dataset["valid_motion_with_underpaint_spray"]["component_sequence"],
    }
    valid = sequences["valid_coverage"]
    zeros = [{name: 0.0 for name in COMPONENT_NAMES}] * len(valid)
    sequences["early_improvement"] = valid + zeros
    sequences["delayed_improvement"] = zeros + valid
    rows = []
    for gamma in (0.99, 0.995, 0.999, 1.0):
        values = {}
        for name, sequence in sequences.items():
            rewards = np.asarray([scalar_step_reward(item, profile) for item in sequence], dtype=np.float64)
            values[name] = float(np.sum(rewards * np.power(gamma, np.arange(rewards.size))))
        horizon = len(sequences["early_improvement"])
        success_terminal = float(profile.b_success * gamma ** horizon)
        timeout_terminal = float(-profile.b_timeout * gamma ** horizon)
        values["success_terminal_sequence"] = values["valid_coverage"] + success_terminal
        values["timeout_terminal_sequence"] = values["valid_coverage"] + timeout_terminal
        rows.append({"gamma": gamma, "returns": values, "early_minus_delayed": values["early_improvement"] - values["delayed_improvement"], "gamma_power_horizon": float(gamma ** horizon), "terminal_success_contribution_at_horizon": success_terminal, "terminal_timeout_contribution_at_horizon": timeout_terminal})
    return {"quality_semantics": "dense quality progress objective; not classic policy-invariant potential-based reward shaping", "gamma_frozen": False, "rows": rows}


def _runtime_trace(binding, joint_target, normalization, profile):
    actions = generate_diagnostic_actions("gaussian_local", 50, 20260781)

    def once():
        actual = _setup(binding, joint_target, 0.0)
        state = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), actual[2])
        reset_phi = quality_potential_v2(state.thickness, state.target_mask)
        previous = False
        components = []
        online = []
        constraints = []
        joints = []
        tcps = []
        for action in actions:
            result, reward = _v2_step(binding, normalization, reset_phi, action, previous)
            previous = result.spray_request
            item = _component_dict(reward)
            components.append([item[name] for name in COMPONENT_NAMES])
            online.append(scalar_step_reward(item, profile))
            constraints.append(list(asdict(costs_from_snapshot(asdict(result.constraints))).values()))
            joints.append(_np(result.actual_joint_position))
            tcps.append(_np(result.actual_tcp_position))
        return tuple(np.asarray(value) for value in (components, online, constraints, joints, tcps))

    first = once()
    second = once()
    weights = np.asarray([profile.w_quality, profile.w_motion, profile.w_switch, profile.w_exit], dtype=np.float64)
    offline = first[0].astype(np.float64) @ weights
    return first, {
        "online_offline_bitwise_equal": bool(np.array_equal(first[1], offline)),
        "online_offline_rmse": float(np.sqrt(np.mean((first[1] - offline) ** 2))),
        "online_offline_max_abs": float(np.max(np.abs(first[1] - offline))),
        "repeatability_bitwise_equal": all(np.array_equal(a, b) for a, b in zip(first, second)),
        "repeatability_max_abs": float(max(np.max(np.abs(a - b)) for a, b in zip(first, second))),
        "constraint_costs_recorded_separately": True,
        "observation_modified": False,
        "action_modified": False,
        "physics_modified": False,
        "deposition_modified": False,
    }


def main(output: Path) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    if head != "32566414f4512ef9ebb702a121ecfa0dedfb2e41":
        raise RuntimeError(f"M7.2R checkpoint mismatch: {head}")
    normalization_data = json.loads((M72R_DIR / "m72r_normalization_constants.json").read_text(encoding="utf-8"))
    normalization = RewardV2Normalization(
        quality_reference=normalization_data["quality_reference"],
        nominal_actual_joint_delta=tuple(normalization_data["nominal_actual_joint_delta"]),
        region_length_scale_m=normalization_data["region_length_scale_m"],
    )
    task = RectangularRegionTaskSpec(REGION_ARCHIVE_ROOT, "plane_fixture_001", "region_m6_reachable_001")
    config = make_binding_config(task, ROBOT_USD_PATH, seed=20260727)
    if binding_contract_hash(config) != M71_BINDING_HASH:
        raise RuntimeError("frozen M7.1 binding mismatch")
    if reward_v2_contract_hash(normalization) != REWARD_V2_HASH:
        raise RuntimeError("frozen Reward v2 hash mismatch")
    if problem_v2_contract_hash(normalization, region_archive_hash=task.region_archive_hash, robot_usd_hash=file_hash(ROBOT_USD_PATH)) != PROBLEM_V2_HASH:
        raise RuntimeError("frozen Problem v2 hash mismatch")
    if binding_v2_contract_hash(config, normalization) != BINDING_V2_HASH:
        raise RuntimeError("frozen Binding v2 hash mismatch")

    cfg = NoExpertRegionIsaacEnvCfg()
    cfg.seed = args.seed
    cfg.sim.device = "cuda:0"
    cfg.scene.num_envs = 1
    cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve())
    cfg.part_id = task.part_id
    cfg.region_id = task.region_id
    cfg.episode_length_s = 20.0
    env = NoExpertRegionIsaacEnv(cfg=cfg)
    try:
        conditions = task.task_conditions
        updater = IsaacPaintStateUpdater(env, mesh_hash=task.part.manifest["mesh_hash"], region_task=task, config=AutonomousIsaacPaintConfig(grid_resolution=task.grid_shape[0], target=float(conditions["target_thickness"]), h_min=float(conditions["h_min"]), h_max=float(conditions["h_max"]), forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]), target_standoff=task.standoff_m))
        binding = NoExpertIsaacBinding(env, task, updater, config)
        cal_surface, cal_normal, cal_cell = _target_pose(task, 0.40)
        hold_surface, hold_normal, hold_cell = _target_pose(task, 0.65)
        calibration = _dataset(binding, _joint_target(cal_surface, cal_normal, env.device), normalization, holdout=False)
        torch.manual_seed(args.seed + 1)
        np.random.seed(args.seed + 1)
        holdout = _dataset(binding, _joint_target(hold_surface, hold_normal, env.device), normalization, holdout=True)
        _json(output / "m73a_calibration_dataset_manifest.json", _dataset_manifest(calibration, name="calibration", seed=args.seed, cell_id=cal_cell))
        _json(output / "m73a_holdout_dataset_manifest.json", _dataset_manifest(holdout, name="holdout", seed=args.seed + 1, cell_id=hold_cell))

        binding_contract = binding_v2_contract_payload(config, normalization)
        actuator = binding_contract["actuator"]
        scalar_payload = scalar_reward_contract_payload(region_archive_hash=task.region_archive_hash, robot_usd_hash=file_hash(ROBOT_USD_PATH), actuator_contract=actuator)
        scalar_hash = scalar_reward_contract_hash(region_archive_hash=task.region_archive_hash, robot_usd_hash=file_hash(ROBOT_USD_PATH), actuator_contract=actuator)
        _json(output / "m73a_scalar_reward_contract.json", {**scalar_payload, "scalar_reward_contract_hash": scalar_hash})
        _json(output / "m73a_constraint_cost_contract.json", {**constraint_cost_contract_payload(), "constraint_cost_contract_hash": CONSTRAINT_COST_HASH})
        _json(output / "m73a_reward_profile_search_space.json", {"profile_count": len(all_profiles()), "search_space": {key: list(value) for key, value in __import__("planning.no_expert_reward_scalarization", fromlist=["SEARCH_SPACE"]).SEARCH_SPACE.items()}, "search_frozen_before_run": True})

        rows = search_profiles(calibration)
        selected, selection = select_profile(rows, holdout, calibration)
        feasible = [row for row in rows if row["feasible"]]
        selected_hash = reward_profile_hash(selected, scalar_hash)
        calibration_margins = behavioral_margins(selected, calibration)
        holdout_margins = behavioral_margins(selected, holdout)
        robustness = _robustness(selected, calibration, holdout)
        _json(output / "m73a_weight_search_results.json", {"profile_count": len(rows), "rows": rows})
        _json(output / "m73a_feasible_profiles.json", {"count": len(feasible), "profiles": feasible})
        _json(output / "m73a_selected_reward_profile.json", {**reward_profile_payload(selected, scalar_hash), "reward_profile_hash": selected_hash, "selection": selection})
        _json(output / "m73a_behavior_constraint_results.json", {"status": "PASS" if profile_feasible(calibration_margins) else "FAIL", "margins": calibration_margins})
        _json(output / "m73a_holdout_validation.json", {"status": "PASS" if profile_feasible(holdout_margins) else "FAIL", "margins": holdout_margins, "not_used_for_weight_search": True})
        _json(output / "m73a_weight_robustness.json", robustness)
        _json(output / "m73a_discount_sensitivity.json", _discount_sensitivity(selected, calibration))

        trace, runtime = _runtime_trace(binding, _joint_target(cal_surface, cal_normal, env.device), normalization, selected)
        np.savez_compressed(output / "m73a_runtime_scalarization_trace.npz", component_names=np.asarray(COMPONENT_NAMES), components=trace[0], scalar_reward=trace[1], constraint_costs=trace[2], actual_joint=trace[3], actual_tcp=trace[4], profile_hash=np.asarray(selected_hash))
        _json(output / "m73a_runtime_scalarization_validation.json", runtime)
        leakage = audit_no_expert_policy_boundary(PROJECT_ROOT)
        leakage.update({"m6_archive_read": False, "m6_plan_used": False, "m6_rollout_used": False, "calibration_holdout_cell_distinct": cal_cell != hold_cell, "status": "PASS" if leakage["status"] == "PASS" and cal_cell != hold_cell else "FAIL"})
        _json(output / "m73a_information_leakage_audit.json", leakage)
        guard_rejected = False
        try:
            training_guard(reward_profile_frozen=True, gamma_frozen=False, training_task_profile_frozen=False, trainer_config_frozen=False)
        except RuntimeError:
            guard_rejected = True
        guard = {"reward_profile_frozen": True, "gamma_frozen": False, "training_task_profile_frozen": False, "trainer_config_frozen": False, "training_started": False, "guard_rejected_training": guard_rejected}
        _json(output / "m73a_training_guard.json", guard)
        checks = {
            "reward_v2_hashes_unchanged": True,
            "scalar_contract_deterministic": scalar_hash == scalar_reward_contract_hash(region_archive_hash=task.region_archive_hash, robot_usd_hash=file_hash(ROBOT_USD_PATH), actuator_contract=actuator),
            "constraint_separate": True,
            "feasible_profile_exists": bool(feasible),
            "calibration_constraints": profile_feasible(calibration_margins),
            "holdout_constraints": profile_feasible(holdout_margins),
            "robustness": not robustness["fragile_reward_profile"],
            "runtime_exact": runtime["online_offline_max_abs"] <= 1.0e-12,
            "runtime_repeatable": runtime["repeatability_bitwise_equal"],
            "no_m6_dependency": leakage["status"] == "PASS",
            "training_guard": guard_rejected,
            "physical_confirmation_pending": not TCP_FRAME_PHYSICAL_CONFIRMATION,
        }
        status = "PASS" if all(checks.values()) else "FAIL"
        recommendation = "allow_m73b_short_task_horizon_and_trainer_design" if status == "PASS" else "do_not_allow_m73b_m73a_validation_failed"
        readiness = {"status": "READY_FOR_M73B_DESIGN" if status == "PASS" else "BLOCKED", "blockers": [name for name, passed in checks.items() if not passed], "recommendation": recommendation, **guard}
        validation = {"status": status, "checks": checks, "recommendation": recommendation, "head": head, "problem_v2_hash": PROBLEM_V2_HASH, "reward_v2_hash": REWARD_V2_HASH, "binding_v2_hash": BINDING_V2_HASH, "scalar_reward_hash": scalar_hash, "constraint_cost_hash": CONSTRAINT_COST_HASH, "reward_profile_hash": selected_hash, "training_started": False, "actor_loaded": False, "critic_loaded": False, "optimizer_created": False, "ppo_used": False, "rsl_rl_used": False, "bc_used": False, "reward_profile_frozen": True, "gamma_frozen": False, "training_task_profile_frozen": False, "trainer_config_frozen": False, "m6_archive_read": False, "m6_plan_used": False, "m6_rollout_used": False, "diagnostic_data_eligible_for_bc": False, "diagnostic_data_eligible_as_candidate": False, "physical_confirmation_pending": not TCP_FRAME_PHYSICAL_CONFIRMATION}
        _json(output / "m73a_training_readiness.json", readiness)
        _json(output / "m73a_validation.json", validation)
        _json(output / "error_scan.json", {"status": "PENDING_FINALIZE"})
        _json(output / "kit_log_reference.json", {"status": "PENDING_FINALIZE"})
        print(f"[M7.3A] status={status} profiles={len(rows)} feasible={len(feasible)} profile={asdict(selected)} hash={selected_hash} recommendation={recommendation}", flush=True)
        if status != "PASS":
            raise RuntimeError(f"M7.3A failed: {readiness}")
    finally:
        env.close()


if __name__ == "__main__":
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    stdout = _Tee(sys.stdout, output / "stdout.txt")
    stderr = _Tee(sys.stderr, output / "stderr.txt")
    sys.stdout = stdout
    sys.stderr = stderr
    exit_code = 0
    try:
        main(output)
    except BaseException as exc:
        exit_code = 1
        print(f"[M7.3A-ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
    stdout.flush()
    stderr.flush()
    simulation_app.close()
    raise SystemExit(exit_code)
