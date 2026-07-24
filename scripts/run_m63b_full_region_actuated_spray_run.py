from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M6.3B actuated full-region spray-run.")
parser.add_argument("--plan-root", required=True)
parser.add_argument("--dry-run-dir", required=True)
parser.add_argument("--oracle-dir", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--seed", type=int, default=20260724)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


import numpy as np
import torch

from envs.isaaclab3_compat import torch_snapshot, torch_view
from envs.project_paths import REGION_ARCHIVE_ROOT, ROBOT_USD_PATH
from envs.region_autonomous import isaac_terms
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.isaac_env import AbsoluteReplayIsaacEnvCfg, RegionAutonomousIsaacEnv
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.tool_frames import SPRAY_AXIS_TCP, TCP_FRAME_CONTRACT_HASH, link5_spray_tcp_pose_torch, quat_rotate_wxyz_torch
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG, DEPOSITION_MODEL_CONTRACT_HASH
from planning.deposition_kernel import recompute_thickness_exact
from planning.full_region_actuated_diagnostic import (
    DepositionUpdateCounter, lane_tracking_rows, same_and_lag_tracking,
    settle_tracking_rows, turn_tracking_rows, validate_m63a_plan_contract,
)
from planning.full_region_actuated_spray import (
    EXECUTION_REPLAY_CONTRACT_HASH, EXECUTION_REPLAY_SCHEMA_VERSION,
    array_metadata, classify_failure, dry_spray_motion_comparison,
    edge_aware_oracle_actuated_comparison, spray_run_sequences,
    spray_state_metrics, target_statistics, validate_m63b,
)
from planning.full_region_kinematic_oracle import (
    compare_thickness_maps, load_frozen_full_region_input, region_flat_masks,
)
from planning.hard_cone_edge_sensitivity import (
    classify_edge_ambiguity, classify_edge_difference, derived_edge_band,
    hard_cone_geometry, recompute_expected_runtime_pair, stable_cell_metrics,
)


def _runtime_tcp(env, link5_index: int):
    robot = env.scene["robot"]
    link_position = torch_view(robot.data.body_pos_w, name="robot.data.body_pos_w")[:, link5_index] - env.scene.env_origins
    link_quat = torch_view(robot.data.body_quat_w, name="robot.data.body_quat_w")[:, link5_index]
    tcp, quat_wxyz = link5_spray_tcp_pose_torch(link_position, link_quat)
    axis = quat_rotate_wxyz_torch(quat_wxyz, torch.as_tensor(SPRAY_AXIS_TCP, dtype=torch.float32, device=env.device))
    return tcp, torch.nn.functional.normalize(axis, dim=1), link_position, link_quat


def _capture(env, link5_index: int) -> dict[str, object]:
    robot = env.scene["robot"]
    tcp, axis, link_position, link_quat = _runtime_tcp(env, link5_index)
    return {
        "joint": torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy(),
        "velocity": torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy(),
        "tcp": tcp[0].detach().cpu().numpy(), "axis": axis[0].detach().cpu().numpy(),
        "link5_position": link_position[0].detach().cpu().numpy(),
        "link5_quat": link_quat[0].detach().cpu().numpy(),
        "request": bool(env.spray_request[0].item()), "enabled": bool(env.spray_enabled[0].item()),
        "effective": bool(env.spray_effective[0].item()),
        "affected": int(env.autonomous_affected_cell_count[0].item()),
        "delta": env.autonomous_last_deposit[0].reshape(-1).detach().cpu().numpy().copy(),
        "action_valid": bool(env.autonomous_action_valid[0].item()),
        "collision": bool(isaac_terms.autonomous_collision(env)[0].item()),
    }


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value for name, value in row.items()})


def _tracking_pass(same, lag, lanes, turns, settles) -> bool:
    joints = same["full_joint"]
    return bool(
        all(item["rmse"] <= 0.02 and item["max_abs_error"] <= 0.05 for item in joints[:3])
        and all(item["rmse"] <= 0.02 and item["max_abs_error"] <= 0.05 for item in joints[3:])
        and all(row["tcp_rmse_m"] <= 0.01 and row["tcp_max_m"] <= 0.02 and row["cross_track_error_max_m"] <= 0.01 and row["standoff_error_max_m"] <= 0.03 and row["axis_error_max_deg"] <= 2.0 and row["direction_reversal_count"] == 0 for row in lanes)
        and all(row["tcp_max_m"] <= 0.05 for row in turns)
        and all(row["end_tcp_error_m"] <= 0.01 and row["end_prismatic_error_max_m"] <= 0.005 and row["end_revolute_error_max_rad"] <= 0.005 and not row["sustained_oscillation"] for row in settles)
        and not lag["timing_comparison"]["lag_clearly_better"]
    )


def _request_without_effective_rows(rollout, masks, positions, normals, global_ids) -> list[dict[str, object]]:
    rows = []
    indices = np.flatnonzero(rollout["spray_request"] & ~rollout["spray_effective"])
    for step in indices.tolist():
        geometry = [hard_cone_geometry(cell_position=positions[index], cell_normal=normals[index], tcp_position=rollout["actual_spray_tcp_position"][step], spray_axis=rollout["actual_spray_axis"][step]) for index in range(len(global_ids))]
        included = np.asarray([item["geometry_included"] for item in geometry], dtype=bool)
        distance = np.linalg.norm(positions.astype(np.float64) - rollout["actual_spray_tcp_position"][step].astype(np.float64), axis=1)
        valid_indices = np.flatnonzero(masks["valid"])
        nearest = int(valid_indices[np.argmin(distance[valid_indices])])
        delta = rollout["delta_thickness"][step]
        lane = int(rollout["lane_index"][step])
        lane_steps = np.flatnonzero((rollout["baseline_phase"] == "spray_lane") & (rollout["lane_index"] == lane))
        endpoint = "start" if step == int(lane_steps[0]) else "end" if step == int(lane_steps[-1]) else "interior"
        rows.append({
            "step": step, "lane_index": lane, "phase": str(rollout["baseline_phase"][step]),
            "lane_endpoint": endpoint, "actual_tcp": rollout["actual_spray_tcp_position"][step].tolist(),
            "target_footprint_cells": int(np.count_nonzero(included & masks["target"])),
            "seam_footprint_cells": int(np.count_nonzero(included & masks["seam"])),
            "neighbor_footprint_cells": int(np.count_nonzero(included & masks["neighbor"])),
            "valid_footprint_cells": int(np.count_nonzero(included & masks["valid"])),
            "nearest_valid_global_cell_id": int(global_ids[nearest]),
            "nearest_valid_surface_distance_m": float(distance[nearest]),
            "nearest_valid_signed_cone_margin_m": float(geometry[nearest]["signed_cone_margin_m"]),
            "endpoint_discretization": bool(endpoint in {"start", "end"} and not np.any(included & masks["valid"])),
            "deposition_sum": float(np.sum(delta, dtype=np.float64)),
            "forbidden_deposition": float(np.sum(delta[masks["forbidden"]], dtype=np.float64)),
            "invalid_deposition": float(np.sum(delta[masks["invalid"]], dtype=np.float64)),
            "outside_allowed_deposition": float(np.sum(delta[masks["outside_allowed"]], dtype=np.float64)),
        })
    return rows


def _edge_compare(task, positions64, normals, masks, oracle_rollout, spray_rollout, oracle_map, spray_map) -> dict[str, object]:
    return edge_aware_oracle_actuated_comparison(
        task=task,
        surface_positions_archive=positions64,
        surface_normals=normals,
        masks=masks,
        oracle_rollout=oracle_rollout,
        actuated_rollout=spray_rollout,
        oracle_map=oracle_map,
        actuated_map=spray_map,
    )


def main() -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output_dir).resolve()
    dry_root = Path(args.dry_run_dir).resolve()
    oracle_root = Path(args.oracle_dir).resolve()
    if PROJECT_ROOT.resolve() not in output.parents or not output.is_dir():
        raise ValueError("M6.3B requires preflight-created output directory")
    frozen = load_frozen_full_region_input(args.plan_root)
    plan = frozen.plan
    task = RectangularRegionTaskSpec(archive_root=REGION_ARCHIVE_ROOT, part_id="plane_fixture_001", region_id="region_m6_reachable_001")
    validate_m63a_plan_contract(plan, task)
    integrity = json.loads((output / "input_integrity.json").read_text(encoding="utf-8"))
    if integrity.get("plan_hash") != plan.plan_hash or integrity.get("execution_replay_contract_hash") != EXECUTION_REPLAY_CONTRACT_HASH:
        raise ValueError("M6.3B preflight/runtime contract mismatch")
    planned_request, actual_request_plan = spray_run_sequences(plan.spray_request)
    with np.load(dry_root / "dry_run_rollout.npz", allow_pickle=False) as loaded:
        dry_rollout = {name: loaded[name].copy() for name in loaded.files}
    with np.load(oracle_root / "oracle_rollout.npz", allow_pickle=False) as loaded:
        oracle_rollout = {name: loaded[name].copy() for name in loaded.files}
    oracle_map = np.load(oracle_root / "oracle_thickness_online.npy", allow_pickle=False).astype(np.float32)
    static_map = np.load(oracle_root / "expected_thickness_static.npy", allow_pickle=False).astype(np.float32)

    conditions = task.task_conditions
    paint_config = AutonomousIsaacPaintConfig(grid_resolution=task.grid_shape[0], target=float(conditions["target_thickness"]), h_min=float(conditions["h_min"]), h_max=float(conditions["h_max"]), forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]), target_standoff=task.standoff_m)
    cfg = AbsoluteReplayIsaacEnvCfg()
    cfg.seed = int(args.seed); cfg.sim.device = args.device
    cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve()); cfg.part_id = task.part_id; cfg.region_id = task.region_id
    cfg.scene.num_envs = 1; cfg.scene.env_spacing = 5.0
    cfg.episode_length_s = (len(plan.timestamps) + 20) * float(plan.step_dt[0])
    env = RegionAutonomousIsaacEnv(cfg=cfg)
    try:
        updater = IsaacPaintStateUpdater(env, mesh_hash=task.part.manifest["mesh_hash"], config=paint_config, region_task=task)
        if updater.link5_body_index != 5 or not np.isclose(float(env.physics_dt), 0.01) or int(env.cfg.decimation) != 2:
            raise RuntimeError("M6.3B runtime execution contract mismatch")
        print(f"[M6.3B-SOURCE] project_root={PROJECT_ROOT} robot_usd_path={ROBOT_USD_PATH} plan_hash={plan.plan_hash} dry_reference={dry_root} oracle_reference={oracle_root} region_hash={task.region_archive_hash} execution_schema={EXECUTION_REPLAY_SCHEMA_VERSION} execution_hash={EXECUTION_REPLAY_CONTRACT_HASH} tcp_contract={TCP_FRAME_CONTRACT_HASH} deposition_contract={DEPOSITION_MODEL_CONTRACT_HASH} device={env.device} actual_spray_restored_from_frozen_plan=True legacy_sensor_used_for_spray_tcp=False", flush=True)
        env.reset()
        robot = env.scene["robot"]
        reset_target = torch.as_tensor(plan.absolute_joint_targets[0:1], dtype=torch.float32, device=env.device)
        robot.write_joint_position_to_sim_index(position=reset_target)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(reset_target))
        env.sim.forward(); env.scene.update(dt=0.0)
        reset_joint = torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy()
        reset_velocity = torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy()
        reset_tcp = _runtime_tcp(env, updater.link5_body_index)[0][0].detach().cpu().numpy()
        reset_metrics = {
            "joint_position_max_difference": float(np.max(np.abs(reset_joint - plan.absolute_joint_targets[0]))),
            "joint_velocity_max": float(np.max(np.abs(reset_velocity))),
            "tcp_position_difference_m": float(np.linalg.norm(reset_tcp - plan.expected_tcp_positions[0])),
        }
        reset_ok = reset_metrics["joint_position_max_difference"] <= 1.0e-6 and reset_metrics["joint_velocity_max"] <= 1.0e-6 and reset_metrics["tcp_position_difference_m"] <= 1.0e-4
        reset_metrics["status"] = "PASS" if reset_ok else "FAIL"
        _write_json(output / "reset_metrics.json", reset_metrics)
        if not reset_ok:
            raise RuntimeError(f"M6.3B reset mismatch: {reset_metrics}")

        counter = DepositionUpdateCounter(); original_update = updater.update
        def counted_update(env_value, *, dt: float):
            counter.record(); original_update(env_value, dt=dt)
        updater.update = counted_update
        count = len(plan.timestamps)
        arrays = {
            "actual_joint_state": np.empty((count, 5), np.float32), "actual_joint_velocity": np.empty((count, 5), np.float32),
            "actual_spray_tcp_position": np.empty((count, 3), np.float32), "actual_spray_axis": np.empty((count, 3), np.float32),
            "actual_link5_position": np.empty((count, 3), np.float32), "actual_link5_quat_xyzw": np.empty((count, 4), np.float32),
            "spray_request": np.empty(count, bool), "spray_enabled": np.empty(count, bool), "spray_effective": np.empty(count, bool),
            "affected_cell_count": np.empty(count, np.int64), "delta_thickness": np.empty((count, 1600), np.float32),
            "collision": np.empty(count, bool), "action_valid": np.empty(count, bool),
        }
        terminated_steps = []
        for step in range(count):
            spray_action = 1.0 if actual_request_plan[step] else -1.0
            action = torch.as_tensor(np.concatenate((plan.absolute_joint_targets[step], np.asarray([spray_action], np.float32)))[None], dtype=torch.float32, device=env.device)
            counter.begin(); result = env.step(action); counter.end()
            captured = _capture(env, updater.link5_body_index)
            if bool(result[2][0].item()) or bool(result[3][0].item()): terminated_steps.append(step)
            for name in ("actual_joint_state", "actual_joint_velocity", "actual_spray_tcp_position", "actual_spray_axis", "actual_link5_position", "actual_link5_quat_xyzw", "spray_request", "spray_enabled", "spray_effective", "affected_cell_count", "delta_thickness", "collision", "action_valid"):
                source = {
                    "actual_joint_state": "joint",
                    "actual_joint_velocity": "velocity",
                    "actual_spray_tcp_position": "tcp",
                    "actual_spray_axis": "axis",
                    "actual_link5_position": "link5_position",
                    "actual_link5_quat_xyzw": "link5_quat",
                    "spray_request": "request",
                    "spray_enabled": "enabled",
                    "spray_effective": "effective",
                    "affected_cell_count": "affected",
                    "delta_thickness": "delta",
                }.get(name, name)
                arrays[name][step] = captured[source]
            if step % 100 == 0 or step + 1 == count:
                print(f"[M6.3B-STEP] step={step}/{count - 1} phase={plan.baseline_phase[step]} lane={int(plan.lane_index[step])} request={arrays['spray_request'][step]} enabled={arrays['spray_enabled'][step]} effective={arrays['spray_effective'][step]} delta_sum={float(np.sum(arrays['delta_thickness'][step])):.9e}", flush=True)

        online = env.autonomous_paint_grid[0].detach().cpu().numpy().astype(np.float32)
        masks = region_flat_masks(task)
        positions64 = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64)
        positions = positions64.astype(np.float32); normals = np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float32)
        global_ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
        exact_result = recompute_thickness_exact(surface_positions=positions, surface_normals=normals, valid_cell_mask=masks["allowed"], actual_spray_tcp_position=arrays["actual_spray_tcp_position"], actual_spray_axis=arrays["actual_spray_axis"], spray_enabled=arrays["spray_enabled"], initial_thickness=np.zeros(1600, np.float32), step_dt=plan.step_dt, deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(), device=env.device)
        offline = exact_result.final_thickness[0].detach().cpu().numpy().reshape(task.grid_shape)
        exact_difference = offline - online
        exact_metrics = {
            "rmse": float(np.sqrt(np.mean(exact_difference.astype(np.float64)**2))), "max_abs_error": float(np.max(np.abs(exact_difference))),
            "affected_set_equal": bool(np.array_equal(offline > 0.0, online > 0.0)),
            "spray_effective_equal": bool(np.array_equal(arrays["spray_effective"], exact_result.spray_effective.detach().cpu().numpy())),
            "final_cellwise_equal": bool(np.array_equal(offline, online)),
            "delta_stepwise_equal": bool(np.array_equal(arrays["delta_thickness"], exact_result.delta_per_step.detach().cpu().numpy())),
        }
        rollout = {
            "absolute_joint_target": plan.absolute_joint_targets, "expected_tcp_position": plan.expected_tcp_positions,
            "expected_spray_axis": plan.expected_spray_axes, "plan_spray_request": planned_request,
            "step_dt": plan.step_dt, "timestamps": plan.timestamps, "baseline_phase": plan.baseline_phase, "lane_index": plan.lane_index,
            **arrays,
        }
        # Persist the completed physical rollout before secondary comparison
        # diagnostics so an analysis error cannot discard authoritative data.
        np.savez_compressed(output / "spray_run_rollout.npz", **rollout)
        np.save(output / "thickness_online.npy", online)
        np.save(output / "thickness_offline_exact.npy", offline)
        same, lag = same_and_lag_tracking(plan, arrays["actual_joint_state"], arrays["actual_spray_tcp_position"])
        lanes = lane_tracking_rows(plan, arrays["actual_joint_state"], arrays["actual_spray_tcp_position"], arrays["actual_spray_axis"], task)
        settles = settle_tracking_rows(plan, arrays["actual_joint_state"], arrays["actual_joint_velocity"], arrays["actual_spray_tcp_position"])
        lower = task.joint_lower.cpu().numpy(); upper = task.joint_upper.cpu().numpy()
        turns = turn_tracking_rows(plan, arrays["actual_joint_state"], arrays["actual_joint_velocity"], arrays["actual_spray_tcp_position"], lower, upper, settles)
        tracking_ok = _tracking_pass(same, lag, lanes, turns, settles)
        motion = dry_spray_motion_comparison(dry_rollout, arrays)
        spray_metrics = spray_state_metrics(plan, arrays["spray_request"], arrays["spray_enabled"], arrays["spray_effective"], arrays["delta_thickness"])
        no_effective_rows = _request_without_effective_rows({**arrays, "baseline_phase":plan.baseline_phase, "lane_index":plan.lane_index}, masks, positions, normals, global_ids)
        quality = target_statistics(online, masks)
        static_compare = compare_thickness_maps(static_map, online, task, positions)
        oracle_compare = compare_thickness_maps(oracle_map, online, task, positions)
        edge = _edge_compare(task, positions64, normals, masks, oracle_rollout, {**arrays, "step_dt":plan.step_dt}, oracle_map, offline)
        finite = bool(all(np.isfinite(value).all() for name, value in arrays.items() if np.issubdtype(value.dtype, np.number)) and np.isfinite(online).all())
        limit_violation = bool(np.any(arrays["actual_joint_state"] < lower - 1.0e-7) or np.any(arrays["actual_joint_state"] > upper + 1.0e-7) or not np.all(arrays["action_valid"]))
        validation = validate_m63b(input_ok=True, reset_ok=reset_ok, completed_steps=count, deposition_updates=counter.total, terminated=bool(terminated_steps), collision=bool(np.any(arrays["collision"])), limit_violation=limit_violation, finite=finite, motion=motion, tracking_ok=tracking_ok, spray=spray_metrics, quality=quality, exact=exact_metrics, oracle_comparison=oracle_compare, edge=edge)
        failure = {"categories": classify_failure(validation, motion), "failed_checks": validation["failed_checks"], "plan_modified": False, "actuator_tuning_performed": False}
        ids = global_ids
        np.savez_compressed(output / "boundary_deposition_signature.npz", target_boundary_global_cell_ids=ids[masks["boundary"]], target_boundary_thickness=online.reshape(-1)[masks["boundary"]], artificial_seam_global_cell_ids=ids[masks["seam"]], artificial_seam_thickness=online.reshape(-1)[masks["seam"]], permitted_neighbor_global_cell_ids=ids[masks["neighbor"]], permitted_neighbor_thickness=online.reshape(-1)[masks["neighbor"]])
        _write_json(output / "dry_vs_spray_motion_metrics.json", motion); _write_json(output / "same_step_tracking_metrics.json", same); _write_json(output / "one_step_lag_tracking_metrics.json", lag)
        _write_csv(output / "lane_metrics.csv", lanes); _write_csv(output / "turn_metrics.csv", turns); _write_csv(output / "settle_metrics.csv", settles)
        _write_json(output / "spray_state_metrics.json", spray_metrics); _write_csv(output / "request_without_effective.csv", no_effective_rows)
        _write_json(output / "quality_metrics.json", quality); _write_json(output / "online_offline_exact_metrics.json", exact_metrics)
        _write_json(output / "static_oracle_actuated_comparison.json", {"static_vs_actuated": static_compare, "oracle_vs_actuated": oracle_compare})
        _write_json(output / "edge_aware_comparison.json", edge)
        validation.update({"completed_steps":count, "deposition_update_count":counter.total, "terminated_steps":terminated_steps, "collision_step_count":int(np.count_nonzero(arrays["collision"])), "joint_runtime_min":np.min(arrays["actual_joint_state"],axis=0).tolist(), "joint_runtime_max":np.max(arrays["actual_joint_state"],axis=0).tolist(), "joint_minimum_margin":float(np.min(np.minimum(arrays["actual_joint_state"]-lower, upper-arrays["actual_joint_state"]))), "link5_body_index":updater.link5_body_index, "tcp_contract_hash":TCP_FRAME_CONTRACT_HASH, "deposition_contract_hash":DEPOSITION_MODEL_CONTRACT_HASH})
        _write_json(output / "m63b_validation.json", validation); _write_json(output / "failure_classification.json", failure); _write_json(output / "error_scan.json", {"status":"PENDING_POST_CLOSE"})
        integrity["m63b_rollout_array_metadata"] = array_metadata(rollout); integrity["m63b_output_generation_performed"] = True
        _write_json(output / "input_integrity.json", integrity)
        print(f"[M6.3B] validation={validation['status']} recommendation={validation['recommendation']} failed={validation['failed_checks']} request={spray_metrics['actual_request_count']} enabled={spray_metrics['enabled_count']} effective={spray_metrics['effective_count']} target_coverage={quality['target']['coverage']:.9f} exact_rmse={exact_metrics['rmse']:.9e} output={output}", flush=True)
        if validation["status"] != "PASS": raise RuntimeError(f"M6.3B failed: {failure['categories']}")
    finally:
        env.close()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException as exc:
        code = 1; print(f"[M6.3B-ERROR] type={type(exc).__name__} message={exc!r}", file=sys.stderr, flush=True); traceback.print_exc(file=sys.stderr)
    finally:
        simulation_app.close()
    if code: raise SystemExit(code)
