from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M6.2 frozen full-region direct-state oracle.")
parser.add_argument("--plan-root", required=True)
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
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.isaac_env import RegionAutonomousIsaacEnv, RegionAutonomousIsaacEnvCfg
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, link5_spray_tcp_pose_torch, quat_rotate_wxyz_torch, SPRAY_AXIS_TCP
from planning.archive_schema import file_hash
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG, DEPOSITION_MODEL_CONTRACT_HASH
from planning.deposition_kernel import recompute_thickness_exact
from planning.full_region_kinematic_oracle import (
    FROZEN_LANE_COUNT,
    angle_error_deg,
    compare_thickness_maps,
    load_frozen_full_region_input,
    quality_metrics,
    region_flat_masks,
    runtime_joint_margin,
)


def _runtime_tcp(robot, env) -> tuple[torch.Tensor, torch.Tensor]:
    body_index = robot.body_names.index("Link_5")
    position = torch_view(robot.data.body_pos_w, name="robot.data.body_pos_w")[:, body_index] - env.scene.env_origins
    quat_xyzw = torch_view(robot.data.body_quat_w, name="robot.data.body_quat_w")[:, body_index]
    tcp, quat_wxyz = link5_spray_tcp_pose_torch(position, quat_xyzw)
    axis = quat_rotate_wxyz_torch(quat_wxyz, torch.as_tensor(SPRAY_AXIS_TCP, dtype=torch.float32, device=env.device))
    axis = torch.nn.functional.normalize(axis, dim=1)
    return tcp, axis


def _phase_lane_rows(plan, actual_joint, actual_tcp, actual_axis, request, enabled, effective, delta) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    phases = np.asarray(plan.baseline_phase)
    lane_index = np.asarray(plan.lane_index)
    groups: list[tuple[str, int, np.ndarray]] = []
    for phase in dict.fromkeys(phases.tolist()):
        groups.append((str(phase), -1, phases == phase))
    for lane in range(FROZEN_LANE_COUNT):
        groups.append(("spray_lane", lane, (phases == "spray_lane") & (lane_index == lane)))
    for phase, lane, mask in groups:
        if not np.any(mask):
            continue
        tcp_error = np.linalg.norm(actual_tcp[mask] - plan.expected_tcp_positions[mask], axis=1)
        axis_error = angle_error_deg(actual_axis[mask], plan.expected_spray_axes[mask])
        joint_error = actual_joint[mask] - plan.absolute_joint_targets[mask]
        rows.append({
            "phase": phase,
            "lane_index": lane,
            "step_count": int(np.count_nonzero(mask)),
            "first_step": int(np.flatnonzero(mask)[0]),
            "last_step": int(np.flatnonzero(mask)[-1]),
            "request_count": int(np.count_nonzero(request[mask])),
            "enabled_count": int(np.count_nonzero(enabled[mask])),
            "effective_count": int(np.count_nonzero(effective[mask])),
            "deposition_sum": float(np.sum(delta[mask], dtype=np.float64)),
            "deposition_max_step_cell": float(np.max(delta[mask])),
            "joint_error_rmse": float(np.sqrt(np.mean(joint_error.astype(np.float64) ** 2))),
            "joint_error_max": float(np.max(np.abs(joint_error))),
            "tcp_error_rmse_m": float(np.sqrt(np.mean(tcp_error**2))),
            "tcp_error_max_m": float(np.max(tcp_error)),
            "axis_error_rmse_deg": float(np.sqrt(np.mean(axis_error**2))),
            "axis_error_max_deg": float(np.max(axis_error)),
        })
    return rows


def _write_lane_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output_dir).resolve()
    if PROJECT_ROOT.resolve() not in output.parents or not output.is_dir():
        raise ValueError("M6.2 output must be the preflight-created directory inside the migration project")
    frozen = load_frozen_full_region_input(args.plan_root)
    existing_integrity = json.loads((output / "input_integrity.json").read_text(encoding="utf-8"))
    if existing_integrity != frozen.integrity:
        raise ValueError("preflight and runtime frozen input integrity differ")
    plan = frozen.plan
    task = RectangularRegionTaskSpec(archive_root=REGION_ARCHIVE_ROOT, part_id="plane_fixture_001", region_id="region_m6_reachable_001")
    if task.region_archive_hash != plan.metadata["region_archive_hash"]:
        raise ValueError("frozen plan RegionTask hash mismatch")
    if plan.metadata["tcp_frame_contract_hash"] != TCP_FRAME_CONTRACT_HASH or plan.metadata["deposition_model_contract_hash"] != DEPOSITION_MODEL_CONTRACT_HASH:
        raise ValueError("frozen plan physical contract mismatch")
    conditions = task.task_conditions
    paint_config = AutonomousIsaacPaintConfig(
        grid_resolution=task.grid_shape[0],
        target=float(conditions["target_thickness"]),
        h_min=float(conditions["h_min"]),
        h_max=float(conditions["h_max"]),
        forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]),
        target_standoff=task.standoff_m,
    )
    cfg = RegionAutonomousIsaacEnvCfg()
    cfg.seed = int(args.seed)
    cfg.sim.device = args.device
    cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve())
    cfg.part_id = task.part_id
    cfg.region_id = task.region_id
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 5.0
    cfg.episode_length_s = max(1.0, len(plan.timestamps) * float(plan.step_dt[0]))
    env = RegionAutonomousIsaacEnv(cfg=cfg)
    try:
        updater = IsaacPaintStateUpdater(env, mesh_hash=task.part.manifest["mesh_hash"], config=paint_config, region_task=task)
        if updater.link5_body_index != 5:
            raise RuntimeError(f"Link_5 body index mismatch: {updater.link5_body_index}")
        masks = region_flat_masks(task)
        runtime_allowed = env.autonomous_deposition_allowed_mask.reshape(-1).detach().cpu().numpy().astype(bool)
        if not np.array_equal(runtime_allowed, masks["allowed"]):
            raise RuntimeError("runtime deposition allowed mask differs from RegionTask semantics")
        print(
            "[M6.2-SOURCE] "
            f"project_root={PROJECT_ROOT} robot_usd_path={ROBOT_USD_PATH} plan_root={frozen.source_root} "
            f"region_id={task.region_id} region_hash={task.region_archive_hash} seed={args.seed} device={env.device} "
            f"plan_hash={plan.plan_hash} search_hash={frozen.integrity['search_hash']} "
            f"tcp_contract={TCP_FRAME_CONTRACT_HASH} deposition_contract={DEPOSITION_MODEL_CONTRACT_HASH} "
            "joint_write_mode=direct_position_zero_velocity deposition_tcp_source=actual_runtime_link5_plus_canonical_contract "
            "legacy_sensor_used_for_spray_tcp=False",
            flush=True,
        )
        env.reset()
        robot = env.scene["robot"]
        reset_target = torch.as_tensor(plan.absolute_joint_targets[0:1], dtype=torch.float32, device=env.device)
        robot.write_joint_position_to_sim_index(position=reset_target)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(reset_target))
        env.sim.forward()
        env.scene.update(dt=0.0)
        reset_joint = torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy()
        reset_velocity = torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy()
        reset_tcp_t, _ = _runtime_tcp(robot, env)
        reset_tcp = reset_tcp_t[0].detach().cpu().numpy()
        reset_metrics = {
            "joint_position_max_difference": float(np.max(np.abs(reset_joint - plan.absolute_joint_targets[0]))),
            "joint_velocity_max": float(np.max(np.abs(reset_velocity))),
            "initial_tcp_difference_m": float(np.linalg.norm(reset_tcp - plan.expected_tcp_positions[0])),
        }
        if reset_metrics["joint_position_max_difference"] > 1.0e-6 or reset_metrics["joint_velocity_max"] > 1.0e-6 or reset_metrics["initial_tcp_difference_m"] > 1.0e-4:
            raise RuntimeError(f"M6.2 reset mismatch: {reset_metrics}")

        count = len(plan.timestamps)
        actual_joint = np.empty((count, 5), dtype=np.float32)
        actual_velocity = np.empty((count, 5), dtype=np.float32)
        actual_tcp = np.empty((count, 3), dtype=np.float32)
        actual_axis = np.empty((count, 3), dtype=np.float32)
        request = np.empty(count, dtype=bool)
        enabled = np.empty(count, dtype=bool)
        effective = np.empty(count, dtype=bool)
        affected_count = np.empty(count, dtype=np.int64)
        online_delta = np.empty((count, task.grid_shape[0] * task.grid_shape[1]), dtype=np.float32)
        deposition_updates = 0
        for step in range(count):
            target = torch.as_tensor(plan.absolute_joint_targets[step : step + 1], dtype=torch.float32, device=env.device)
            robot.write_joint_position_to_sim_index(position=target)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(target))
            env.sim.forward()
            env.scene.update(dt=0.0)
            env.spray_request[:] = bool(plan.spray_request[step])
            env.spray_command[:] = bool(plan.spray_request[step])
            updater.update(env, dt=float(plan.step_dt[step]))
            deposition_updates += 1
            actual_joint[step] = torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy()
            actual_velocity[step] = torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy()
            actual_tcp[step] = env.autonomous_actual_spray_tcp_position[0].detach().cpu().numpy()
            actual_axis[step] = env.autonomous_actual_spray_axis[0].detach().cpu().numpy()
            request[step] = bool(env.spray_request[0].item())
            enabled[step] = bool(env.spray_enabled[0].item())
            effective[step] = bool(env.spray_effective[0].item())
            affected_count[step] = int(env.autonomous_affected_cell_count[0].item())
            online_delta[step] = env.autonomous_last_deposit[0].reshape(-1).detach().cpu().numpy()
            if step % 100 == 0 or step + 1 == count:
                print(f"[M6.2-STEP] step={step}/{count - 1} phase={plan.baseline_phase[step]} lane={int(plan.lane_index[step])} request={request[step]} enabled={enabled[step]} effective={effective[step]} delta_sum={float(np.sum(online_delta[step])):.9e}", flush=True)

        online = env.autonomous_paint_grid[0].detach().cpu().numpy().astype(np.float32)
        surface_positions = updater.cell_positions.detach().cpu().numpy().astype(np.float32)
        surface_normals = updater.cell_normals.detach().cpu().numpy().astype(np.float32)
        initial = updater.initial_thickness.reshape(-1).detach().cpu().numpy().astype(np.float32)
        offline_result = recompute_thickness_exact(
            surface_positions=surface_positions,
            surface_normals=surface_normals,
            valid_cell_mask=masks["allowed"],
            actual_spray_tcp_position=actual_tcp,
            actual_spray_axis=actual_axis,
            spray_enabled=enabled,
            initial_thickness=initial,
            step_dt=plan.step_dt,
            deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(),
            device=env.device,
        )
        offline = offline_result.final_thickness[0].detach().cpu().numpy().reshape(task.grid_shape)
        expected_result = recompute_thickness_exact(
            surface_positions=surface_positions,
            surface_normals=surface_normals,
            valid_cell_mask=masks["allowed"],
            actual_spray_tcp_position=plan.expected_tcp_positions,
            actual_spray_axis=plan.expected_spray_axes,
            spray_enabled=plan.spray_request,
            initial_thickness=initial,
            step_dt=plan.step_dt,
            deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(),
            device=env.device,
        )
        expected = expected_result.final_thickness[0].detach().cpu().numpy().reshape(task.grid_shape)
        position_error = np.linalg.norm(actual_tcp - plan.expected_tcp_positions, axis=1)
        axis_error = angle_error_deg(actual_axis, plan.expected_spray_axes)
        joint_error = actual_joint - plan.absolute_joint_targets
        spray_mask = np.asarray(plan.baseline_phase) == "spray_lane"
        standoff = np.sum((plan.surface_reference_points[spray_mask] - actual_tcp[spray_mask]) * plan.expected_spray_axes[spray_mask], axis=1)
        standoff_error = np.abs(standoff - CANONICAL_DEPOSITION_MODEL_CONFIG.standard_standoff_m)
        world_error = actual_tcp - plan.expected_tcp_positions
        along_error = world_error @ np.asarray(task.surface_u)
        cross_error = world_error @ np.asarray(task.surface_v)
        exact_difference = offline - online
        offline_effective = offline_result.spray_effective.detach().cpu().numpy().reshape(-1)
        online_affected = online.reshape(-1) > 0.0
        offline_affected = offline.reshape(-1) > 0.0
        expected_compare = compare_thickness_maps(expected, online, task, surface_positions)
        quality = quality_metrics(online, task)
        phase_rows = _phase_lane_rows(plan, actual_joint, actual_tcp, actual_axis, request, enabled, effective, online_delta)
        no_effective_indices = np.flatnonzero(request & ~effective)
        off_mask = ~request
        off_first_after = np.flatnonzero((~request) & np.concatenate(([False], request[:-1])))
        runtime_metrics = {
            "reset": reset_metrics,
            "total_steps": count,
            "deposition_update_count": deposition_updates,
            "joint_expected_runtime_rmse": float(np.sqrt(np.mean(joint_error.astype(np.float64) ** 2))),
            "joint_expected_runtime_max": float(np.max(np.abs(joint_error))),
            "joint_runtime_min": np.min(actual_joint, axis=0).tolist(),
            "joint_runtime_max": np.max(actual_joint, axis=0).tolist(),
            "minimum_normalized_joint_margin": runtime_joint_margin(actual_joint),
            "tcp_position_rmse_m": float(np.sqrt(np.mean(position_error**2))),
            "tcp_position_max_error_m": float(np.max(position_error)),
            "spray_axis_rmse_deg": float(np.sqrt(np.mean(axis_error**2))),
            "spray_axis_max_error_deg": float(np.max(axis_error)),
            "standoff_min_m": float(np.min(standoff)),
            "standoff_max_m": float(np.max(standoff)),
            "standoff_max_error_m": float(np.max(standoff_error)),
            "along_track_error_rmse_m": float(np.sqrt(np.mean(along_error**2))),
            "along_track_error_max_m": float(np.max(np.abs(along_error))),
            "cross_track_error_rmse_m": float(np.sqrt(np.mean(cross_error**2))),
            "cross_track_error_max_m": float(np.max(np.abs(cross_error))),
            "minimum_tcp_clearance_m": float(np.min((np.asarray(task.surface_center) - actual_tcp) @ np.asarray(task.surface_normal))),
            "spray_request_count": int(np.count_nonzero(request)),
            "spray_enabled_count": int(np.count_nonzero(enabled)),
            "spray_effective_count": int(np.count_nonzero(effective)),
            "request_without_effective_count": int(len(no_effective_indices)),
            "request_without_effective_steps": no_effective_indices.tolist(),
            "off_phase_deposition_sum": float(np.sum(online_delta[off_mask], dtype=np.float64)),
            "off_phase_deposition_max": float(np.max(online_delta[off_mask])),
            "post_spray_off_first_step_deposition_max": float(np.max(online_delta[off_first_after])) if len(off_first_after) else 0.0,
            "phase_and_lane": phase_rows,
        }
        exact_metrics = {
            "rmse": float(np.sqrt(np.mean(exact_difference.astype(np.float64) ** 2))),
            "max_abs_error": float(np.max(np.abs(exact_difference))),
            "affected_set_equal": bool(np.array_equal(online_affected, offline_affected)),
            "spray_effective_equal": bool(np.array_equal(effective, offline_effective)),
            "final_cellwise_equal": bool(np.array_equal(online, offline)),
        }
        checks = {
            "frozen_input_integrity": True,
            "region_is_reachable_subregion": task.region.manifest.get("task_scope") == "reachable_subregion_baseline" and task.region.manifest.get("full_part_coverage") is False,
            "all_steps_executed": count == 1623,
            "one_deposition_update_per_step": deposition_updates == count,
            "finite_runtime": bool(np.isfinite(actual_joint).all() and np.isfinite(actual_tcp).all() and np.isfinite(actual_axis).all() and np.isfinite(online).all()),
            "joint_state_match": runtime_metrics["joint_expected_runtime_max"] <= 1.0e-6,
            "tcp_position": runtime_metrics["tcp_position_max_error_m"] <= 0.001,
            "spray_axis": runtime_metrics["spray_axis_max_error_deg"] <= 0.5,
            "standoff": runtime_metrics["standoff_max_error_m"] <= 0.001,
            "request_count": runtime_metrics["spray_request_count"] == 1360,
            "enabled_count": runtime_metrics["spray_enabled_count"] == 1360,
            "off_phases_zero": runtime_metrics["off_phase_deposition_max"] == 0.0,
            "no_tail_spray": runtime_metrics["post_spray_off_first_step_deposition_max"] == 0.0,
            "target_coverage": quality["target"]["coverage"] >= 0.95,
            "target_underpaint": quality["target"]["underpaint_ratio"] <= 0.05,
            "target_overpaint": quality["target"]["overpaint_ratio"] <= 0.05,
            "saturation_zero": quality["target"]["saturation_ratio"] == 0.0,
            "hard_forbidden_zero": quality["forbidden"]["sum"] == 0.0,
            "invalid_zero": quality["invalid"]["sum"] == 0.0,
            "outside_allowed_zero": quality["outside_allowed"]["sum"] == 0.0,
            "expected_runtime_rmse": expected_compare["target_map_rmse"] <= 0.005,
            "expected_runtime_max": expected_compare["target_map_max_abs_difference"] <= 0.05,
            "expected_runtime_total": expected_compare["target_total_deposition_relative_difference"] <= 0.01,
            "expected_runtime_mean": expected_compare["target_mean_relative_difference"] <= 0.01,
            "expected_runtime_affected": expected_compare["affected_cell_jaccard"] >= 0.99,
            "offline_exact_rmse": exact_metrics["rmse"] <= 1.0e-7,
            "offline_exact_max": exact_metrics["max_abs_error"] <= 1.0e-6,
            "offline_affected_set": exact_metrics["affected_set_equal"],
            "offline_effective_sequence": exact_metrics["spray_effective_equal"],
            "offline_final_cellwise": exact_metrics["final_cellwise_equal"],
        }
        failed = [name for name, passed in checks.items() if not passed]
        validation = {"status": "PASS" if not failed else "FAIL", "checks": checks, "failed_checks": failed, "isaac_closed_normally_requested": True, "collision_or_safety_termination_observed": False}
        np.savez_compressed(
            output / "oracle_rollout.npz",
            absolute_joint_target=plan.absolute_joint_targets,
            actual_joint_state=actual_joint,
            actual_joint_velocity=actual_velocity,
            expected_tcp_position=plan.expected_tcp_positions,
            actual_spray_tcp_position=actual_tcp,
            expected_spray_axis=plan.expected_spray_axes,
            actual_spray_axis=actual_axis,
            spray_request=request,
            spray_enabled=enabled,
            spray_effective=effective,
            affected_cell_count=affected_count,
            step_dt=plan.step_dt,
            timestamps=plan.timestamps,
            baseline_phase=plan.baseline_phase,
            lane_index=plan.lane_index,
            delta_thickness=online_delta,
        )
        np.save(output / "oracle_thickness_online.npy", online)
        np.save(output / "oracle_thickness_offline_exact.npy", offline)
        np.save(output / "expected_thickness_static.npy", expected)
        (output / "expected_vs_runtime_metrics.json").write_text(json.dumps(expected_compare, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        (output / "joint_tcp_phase_metrics.json").write_text(json.dumps(runtime_metrics, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        _write_lane_csv(output / "lane_metrics.csv", phase_rows)
        (output / "quality_metrics.json").write_text(json.dumps({"runtime": quality, "offline_exact": quality_metrics(offline, task), "static_expected": quality_metrics(expected, task), "online_offline_exact": exact_metrics}, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
        np.savez_compressed(output / "boundary_deposition_signature.npz", target_boundary_global_cell_ids=ids[masks["boundary"]], target_boundary_thickness=online.reshape(-1)[masks["boundary"]], artificial_seam_global_cell_ids=ids[masks["seam"]], artificial_seam_thickness=online.reshape(-1)[masks["seam"]], permitted_neighbor_global_cell_ids=ids[masks["neighbor"]], permitted_neighbor_thickness=online.reshape(-1)[masks["neighbor"]])
        (output / "oracle_validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (output / "oracle_error_scan.json").write_text(json.dumps({"status": "PENDING_POST_CLOSE_LOG_SCAN", "numeric_nan_or_inf": not checks["finite_runtime"]}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[M6.2-METRICS] tcp_max={runtime_metrics['tcp_position_max_error_m']:.9e} axis_max={runtime_metrics['spray_axis_max_error_deg']:.9e} standoff_max_error={runtime_metrics['standoff_max_error_m']:.9e} request={runtime_metrics['spray_request_count']} enabled={runtime_metrics['spray_enabled_count']} effective={runtime_metrics['spray_effective_count']} coverage={quality['target']['coverage']:.9f} offline_rmse={exact_metrics['rmse']:.9e} expected_rmse={expected_compare['target_map_rmse']:.9e}", flush=True)
        print(f"[M6.2] validation={validation['status']} failed={failed} output={output} app_close_requested=True", flush=True)
        if failed:
            raise RuntimeError(f"M6.2 validation failed: {failed}")
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(f"[M6.2-ERROR] type={type(exc).__name__} message={exc!r}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
    finally:
        simulation_app.close()
    if exit_code:
        raise SystemExit(exit_code)
