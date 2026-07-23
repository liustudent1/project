from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M5.2 direct-state kinematic spray oracle.")
parser.add_argument("--plan-dir", required=True)
parser.add_argument("--seed", type=int, default=20260723)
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
from envs.region_autonomous.isaac_paint_state import (
    AutonomousIsaacPaintConfig,
    IsaacPaintStateUpdater,
)
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
)
from planning.deposition_kernel import recompute_thickness_exact
from planning.diagnostic_spray_path import load_diagnostic_spray_path


def _angle_deg(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_unit = left / np.linalg.norm(left, axis=1, keepdims=True)
    right_unit = right / np.linalg.norm(right, axis=1, keepdims=True)
    return np.degrees(
        np.arccos(np.clip(np.sum(left_unit * right_unit, axis=1), -1.0, 1.0))
    )


def _connected_components(mask: np.ndarray) -> int:
    remaining = np.asarray(mask, dtype=bool).copy()
    count = 0
    rows, columns = remaining.shape
    while np.any(remaining):
        start = tuple(np.argwhere(remaining)[0])
        stack = [start]
        remaining[start] = False
        count += 1
        while stack:
            row, column = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = row + dr, column + dc
                if 0 <= nr < rows and 0 <= nc < columns and remaining[nr, nc]:
                    remaining[nr, nc] = False
                    stack.append((nr, nc))
    return count


def _phase_ranges(phases: np.ndarray) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for phase in dict.fromkeys(phases.tolist()):
        indices = np.flatnonzero(phases == phase)
        result[str(phase)] = [int(indices[0]), int(indices[-1])]
    return result


def _geometry_metrics(
    *,
    plan,
    actual_tcp: np.ndarray,
    final_thickness: np.ndarray,
    cell_positions: np.ndarray,
    valid: np.ndarray,
    target: np.ndarray,
    forbidden: np.ndarray,
    grid_shape: tuple[int, int],
) -> tuple[dict[str, object], dict[str, bool]]:
    spray_indices = np.flatnonzero(plan.diagnostic_phase == "spray_line")
    normal = np.asarray(plan.centerline_surface_normals[0], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    actual_surface = actual_tcp[spray_indices] + plan.expected_standoff * normal
    origin = actual_surface[0]
    line_vector = actual_surface[-1] - origin
    line_length = float(np.linalg.norm(line_vector))
    line_direction = line_vector / line_length
    cross_direction = np.cross(normal, line_direction)
    cross_direction /= np.linalg.norm(cross_direction)
    relative = cell_positions - origin
    along = relative @ line_direction
    cross = relative @ cross_direction
    normal_offset = relative @ normal
    radius = float(plan.metadata["footprint_radius_m"])
    half_diagonal = float(plan.metadata["half_cell_diagonal_m"])
    affected = final_thickness > 0.0
    affected_ids = np.asarray(
        plan.metadata.get("surface_global_cell_ids", []), dtype=np.int64
    )
    del affected_ids
    affected_indices = np.flatnonzero(affected)
    if not len(affected_indices):
        raise RuntimeError("spray_line produced no affected surface cells")
    weights = final_thickness[affected]
    centroid = np.average(cell_positions[affected], axis=0, weights=weights)
    centroid_cross_error = abs(float((centroid - origin) @ cross_direction))
    observed_width = float(np.ptp(cross[affected]))
    expected_width = 2.0 * radius
    corridor_distance = np.sqrt(
        cross[affected] ** 2
        + normal_offset[affected] ** 2
        + np.maximum(-along[affected], 0.0) ** 2
        + np.maximum(along[affected] - line_length, 0.0) ** 2
    )
    isolated_components = _connected_components(affected.reshape(grid_shape))
    cross_spacing = (
        float(plan.metadata["grid_spacing_v_m"])
        if int(plan.metadata["scan_grid_axis"]) == 0
        else float(plan.metadata["grid_spacing_u_m"])
    )
    interior = (
        valid
        & target
        & (np.abs(cross) <= 0.5 * cross_spacing + 1.0e-9)
        & (along >= radius)
        & (along <= line_length - radius)
    )
    interior_values = final_thickness[interior]
    if not len(interior_values):
        raise RuntimeError("no cells remain in the interior centerline evaluation segment")
    config = CANONICAL_DEPOSITION_MODEL_CONFIG
    metrics: dict[str, object] = {
        "affected_cell_count": int(np.count_nonzero(affected)),
        "affected_flat_indices": affected_indices.tolist(),
        "deposition_centroid_world": centroid.tolist(),
        "cross_track_centroid_error_m": centroid_cross_error,
        "observed_band_width_m": observed_width,
        "expected_band_width_m": expected_width,
        "band_width_error_m": abs(observed_width - expected_width),
        "along_track_extent_m": float(np.ptp(along[affected])),
        "corridor_max_distance_m": float(np.max(corridor_distance)),
        "corridor_tolerance_m": radius + half_diagonal,
        "connected_affected_components": isolated_components,
        "hard_forbidden_deposition": float(np.sum(final_thickness[forbidden])),
        "invalid_cell_deposition": float(np.sum(final_thickness[~valid])),
        "non_target_deposition": float(np.sum(final_thickness[~target])),
        "interior_cell_count": int(len(interior_values)),
        "interior_centerline_thickness_mean": float(np.mean(interior_values)),
        "interior_centerline_thickness_median": float(np.median(interior_values)),
        "interior_centerline_thickness_min": float(np.min(interior_values)),
        "interior_centerline_thickness_max": float(np.max(interior_values)),
        "interior_h_ge_h_min_ratio": float(np.mean(interior_values >= config.h_min)),
        "interior_h_gt_h_max_ratio": float(np.mean(interior_values > config.h_max)),
        "along_line_thickness_std": float(np.std(interior_values)),
        "saturation_ratio": float(
            np.mean(final_thickness >= config.max_accumulated_thickness)
        ),
        "total_deposition": float(np.sum(final_thickness)),
    }
    checks = {
        "affected_cells_valid_target": bool(np.all(valid[affected] & target[affected])),
        "hard_forbidden_zero": metrics["hard_forbidden_deposition"] == 0.0,
        "invalid_zero": metrics["invalid_cell_deposition"] == 0.0,
        "within_theoretical_corridor": bool(
            metrics["corridor_max_distance_m"] <= metrics["corridor_tolerance_m"] + 1.0e-7
        ),
        "centroid_cross_track": bool(centroid_cross_error < 0.5 * cross_spacing),
        "band_width": bool(metrics["band_width_error_m"] <= cross_spacing + 1.0e-7),
        "single_connected_band": isolated_components == 1,
        "finite_and_clamped": bool(
            np.isfinite(final_thickness).all()
            and np.max(final_thickness) <= config.max_accumulated_thickness
        ),
    }
    return metrics, checks


def main() -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    plan_dir = Path(args.plan_dir).resolve()
    if PROJECT_ROOT.resolve() not in plan_dir.parents:
        raise ValueError("M5.2 plan must reside inside the migration project")
    plan = load_diagnostic_spray_path(plan_dir)
    if plan.metadata["tcp_frame_contract_hash"] != TCP_FRAME_CONTRACT_HASH:
        raise ValueError("TCP contract mismatch before Oracle launch")
    if plan.metadata["deposition_model_contract_hash"] != DEPOSITION_MODEL_CONTRACT_HASH:
        raise ValueError("deposition contract mismatch before Oracle launch")
    task = RectangularRegionTaskSpec()
    if task.region_archive_hash != plan.metadata["region_archive_hash"]:
        raise ValueError("RegionTask archive hash changed after M5.1 planning")
    conditions = task.task_conditions
    paint_config = AutonomousIsaacPaintConfig(
        grid_resolution=task.grid_shape[0],
        target=float(conditions["target_thickness"]),
        h_min=float(conditions["h_min"]),
        h_max=float(conditions["h_max"]),
        forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]),
        target_standoff=task.standoff_m,
    )
    env_cfg = RegionAutonomousIsaacEnvCfg()
    env_cfg.seed = int(args.seed)
    env_cfg.sim.device = args.device
    env_cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve())
    env_cfg.part_id = task.part_id
    env_cfg.region_id = task.region_id
    env_cfg.scene.num_envs = 1
    env_cfg.scene.env_spacing = 5.0
    env_cfg.episode_length_s = max(1.0, len(plan.timestamps) * float(plan.step_dt[0]))
    env = RegionAutonomousIsaacEnv(cfg=env_cfg)
    try:
        updater = IsaacPaintStateUpdater(
            env,
            mesh_hash=task.part.manifest["mesh_hash"],
            config=paint_config,
            region_task=task,
        )
        if updater.link5_body_index != 5:
            raise RuntimeError(
                f"Link_5 body index drifted from M4/M5P: {updater.link5_body_index}"
            )
        print(
            "[M5.2-SOURCE] "
            f"project_root={PROJECT_ROOT} robot_usd_path={ROBOT_USD_PATH} "
            f"plan={plan_dir} physics_device={env.device} seed={args.seed} "
            f"tcp_contract_hash={TCP_FRAME_CONTRACT_HASH} "
            f"deposition_contract_hash={DEPOSITION_MODEL_CONTRACT_HASH} "
            "joint_write_mode=direct_position_zero_velocity "
            "deposition_tcp_source=actual_runtime_link5_plus_canonical_contract "
            "legacy_sensor_used_for_spray_tcp=False"
        )
        env.reset()
        robot = env.scene["robot"]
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
        for step in range(count):
            target = torch.as_tensor(
                plan.absolute_joint_targets[step : step + 1],
                dtype=torch.float32,
                device=env.device,
            )
            robot.write_joint_position_to_sim_index(position=target)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(target))
            env.sim.forward()
            env.scene.update(dt=0.0)
            env.spray_request[:] = bool(plan.spray_request[step])
            env.spray_command[:] = bool(plan.spray_request[step])
            updater.update(env, dt=float(plan.step_dt[step]))
            actual_joint[step] = torch_snapshot(
                robot.data.joint_pos, name="robot.data.joint_pos"
            )[0, :5].cpu().numpy()
            actual_velocity[step] = torch_snapshot(
                robot.data.joint_vel, name="robot.data.joint_vel"
            )[0, :5].cpu().numpy()
            actual_tcp[step] = env.autonomous_actual_spray_tcp_position[0].detach().cpu().numpy()
            actual_axis[step] = env.autonomous_actual_spray_axis[0].detach().cpu().numpy()
            request[step] = bool(env.spray_request[0].item())
            enabled[step] = bool(env.spray_enabled[0].item())
            effective[step] = bool(env.spray_effective[0].item())
            affected_count[step] = int(env.autonomous_affected_cell_count[0].item())
            online_delta[step] = env.autonomous_last_deposit[0].reshape(-1).detach().cpu().numpy()
            if step % 50 == 0 or step + 1 == count:
                print(
                    f"[M5.2-STEP] step={step}/{count - 1} "
                    f"phase={plan.diagnostic_phase[step]} request={request[step]} "
                    f"enabled={enabled[step]} effective={effective[step]} "
                    f"deposit_sum={float(np.sum(online_delta[step])):.9e}",
                    flush=True,
                )

        online = env.autonomous_paint_grid[0].detach().cpu().numpy().astype(np.float32)
        surface_positions = updater.cell_positions.detach().cpu().numpy().astype(np.float32)
        surface_normals = updater.cell_normals.detach().cpu().numpy().astype(np.float32)
        valid = env.autonomous_valid_mask.reshape(-1).detach().cpu().numpy().astype(bool)
        target_mask = env.autonomous_target_mask.reshape(-1).detach().cpu().numpy().astype(bool)
        forbidden = env.autonomous_forbidden_mask.reshape(-1).detach().cpu().numpy().astype(bool)
        offline_result = recompute_thickness_exact(
            surface_positions=surface_positions,
            surface_normals=surface_normals,
            valid_cell_mask=valid,
            actual_spray_tcp_position=actual_tcp,
            actual_spray_axis=actual_axis,
            spray_enabled=enabled,
            initial_thickness=updater.initial_thickness.reshape(-1).detach().cpu().numpy(),
            step_dt=plan.step_dt,
            deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(),
            device=env.device,
        )
        offline = offline_result.final_thickness[0].detach().cpu().numpy().reshape(task.grid_shape)
        offline_delta = offline_result.delta_per_step.detach().cpu().numpy()
        exact_difference = offline - online
        exact_rmse = float(np.sqrt(np.mean(exact_difference.astype(np.float64) ** 2)))
        exact_max = float(np.max(np.abs(exact_difference)))
        online_affected = online.reshape(-1) > 0.0
        offline_affected = offline.reshape(-1) > 0.0
        position_error = np.linalg.norm(actual_tcp - plan.expected_tcp_positions, axis=1)
        axis_error = _angle_deg(actual_axis, plan.expected_spray_axes)
        spray_indices = np.flatnonzero(plan.diagnostic_phase == "spray_line")
        spray_normal = plan.centerline_surface_normals
        standoff = np.sum(
            (plan.surface_reference_points[spray_indices] - actual_tcp[spray_indices])
            * spray_normal,
            axis=1,
        )
        alignment_angle = _angle_deg(actual_axis[spray_indices], spray_normal)
        phase_delta: dict[str, dict[str, float]] = {}
        for phase in dict.fromkeys(plan.diagnostic_phase.tolist()):
            mask = plan.diagnostic_phase == phase
            phase_delta[str(phase)] = {
                "sum": float(np.sum(online_delta[mask])),
                "max_step_cell": float(np.max(online_delta[mask])),
                "request_steps": int(np.count_nonzero(request[mask])),
                "enabled_steps": int(np.count_nonzero(enabled[mask])),
                "effective_steps": int(np.count_nonzero(effective[mask])),
            }
        geometry_metrics, geometry_checks = _geometry_metrics(
            plan=plan,
            actual_tcp=actual_tcp,
            final_thickness=online.reshape(-1),
            cell_positions=surface_positions,
            valid=valid,
            target=target_mask,
            forbidden=forbidden,
            grid_shape=task.grid_shape,
        )
        id_table = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
        geometry_metrics["affected_global_cell_ids"] = id_table[online_affected].tolist()
        off_phases = plan.diagnostic_phase != "spray_line"
        metrics: dict[str, object] = {
            "total_steps": count,
            "phase_ranges_inclusive": _phase_ranges(plan.diagnostic_phase),
            "link5_body_index": updater.link5_body_index,
            "tcp_position_rmse_m": float(np.sqrt(np.mean(position_error**2))),
            "tcp_position_max_error_m": float(np.max(position_error)),
            "spray_axis_rmse_deg": float(np.sqrt(np.mean(axis_error**2))),
            "spray_axis_max_error_deg": float(np.max(axis_error)),
            "spray_standoff_min_m": float(np.min(standoff)),
            "spray_standoff_max_m": float(np.max(standoff)),
            "spray_alignment_error_min_deg": float(np.min(alignment_angle)),
            "spray_alignment_error_max_deg": float(np.max(alignment_angle)),
            "spray_request_steps": int(np.count_nonzero(request)),
            "spray_enabled_steps": int(np.count_nonzero(enabled)),
            "spray_effective_steps": int(np.count_nonzero(effective)),
            "phase_deposition": phase_delta,
            "off_phase_deposition_max": float(np.max(online_delta[off_phases])),
            "online_thickness_sum": float(np.sum(online)),
            "online_thickness_max": float(np.max(online)),
            "offline_thickness_sum": float(np.sum(offline)),
            "offline_exact_rmse": exact_rmse,
            "offline_exact_max_abs_error": exact_max,
            "offline_affected_set_equal": bool(np.array_equal(online_affected, offline_affected)),
            "offline_spray_effective_equal": bool(
                np.array_equal(effective, offline_result.spray_effective.detach().cpu().numpy())
            ),
            "online_offline_delta_equal": bool(np.array_equal(online_delta, offline_delta)),
            "geometry": geometry_metrics,
        }
        off_phase_names = [phase for phase in phase_delta if phase != "spray_line"]
        validation: dict[str, object] = {
            "status": "PASS",
            "checks": {
                "m51_artifact_is_diagnostic_only": bool(
                    plan.metadata["full_region_candidate"] is False
                    and plan.metadata["eligible_for_global_planning"] is False
                    and plan.metadata["eligible_for_physical_replay"] is False
                ),
                "direct_joint_state_write": True,
                "link5_body_index_is_5": updater.link5_body_index == 5,
                "runtime_tcp_finite": bool(np.isfinite(actual_tcp).all()),
                "runtime_axis_finite_normalized": bool(
                    np.isfinite(actual_axis).all()
                    and np.max(np.abs(np.linalg.norm(actual_axis, axis=1) - 1.0)) < 1.0e-5
                ),
                "runtime_tcp_position": float(np.max(position_error)) < 0.001,
                "runtime_tcp_axis": float(np.max(axis_error)) < 0.5,
                "standoff_allowed": bool(
                    np.min(standoff) >= CANONICAL_DEPOSITION_MODEL_CONFIG.allowed_standoff_min_m
                    and np.max(standoff) <= CANONICAL_DEPOSITION_MODEL_CONFIG.allowed_standoff_max_m
                ),
                "alignment_allowed": bool(
                    np.max(alignment_angle)
                    <= math.degrees(math.acos(CANONICAL_DEPOSITION_MODEL_CONFIG.alignment_threshold))
                ),
                "request_enabled_no_delay": bool(np.array_equal(request, enabled)),
                "spray_line_deposits": bool(
                    phase_delta["spray_line"]["effective_steps"] > 0
                    and phase_delta["spray_line"]["sum"] > 0.0
                ),
                "off_phases_zero": all(
                    phase_delta[phase]["sum"] == 0.0 for phase in off_phase_names
                ),
                "no_tail_spray": bool(np.max(online_delta[~request]) == 0.0),
                "offline_exact_rmse": exact_rmse <= 1.0e-7,
                "offline_exact_max": exact_max <= 1.0e-6,
                "offline_affected_set": bool(np.array_equal(online_affected, offline_affected)),
                "offline_effective_sequence": bool(
                    np.array_equal(effective, offline_result.spray_effective.detach().cpu().numpy())
                ),
                "offline_final_cellwise": bool(np.array_equal(online, offline)),
                **geometry_checks,
            },
        }
        failed = [name for name, passed in validation["checks"].items() if not passed]
        if failed:
            validation["status"] = "FAIL"
            validation["failed_checks"] = failed
        np.savez_compressed(
            plan_dir / "oracle_rollout.npz",
            absolute_joint_target=plan.absolute_joint_targets,
            actual_joint_state=actual_joint,
            actual_joint_velocity=actual_velocity,
            expected_tcp_position=plan.expected_tcp_positions,
            actual_spray_tcp_position=actual_tcp,
            expected_spray_axis=plan.expected_spray_axes,
            actual_spray_axis=actual_axis,
            surface_reference_point=plan.surface_reference_points,
            spray_request=request,
            spray_enabled=enabled,
            spray_effective=effective,
            affected_cell_count=affected_count,
            step_dt=plan.step_dt,
            timestamps=plan.timestamps,
            diagnostic_phase=plan.diagnostic_phase,
        )
        np.save(plan_dir / "oracle_thickness_online.npy", online)
        np.save(plan_dir / "oracle_thickness_offline_exact.npy", offline)
        (plan_dir / "oracle_metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (plan_dir / "oracle_validation.json").write_text(
            json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            "[M5.2-METRICS] "
            f"tcp_max_m={metrics['tcp_position_max_error_m']:.9e} "
            f"axis_max_deg={metrics['spray_axis_max_error_deg']:.9e} "
            f"standoff={metrics['spray_standoff_min_m']:.9f}:"
            f"{metrics['spray_standoff_max_m']:.9f} "
            f"thickness_sum={metrics['online_thickness_sum']:.9f} "
            f"thickness_max={metrics['online_thickness_max']:.9f} "
            f"offline_rmse={exact_rmse:.9e} offline_max={exact_max:.9e}"
        )
        print(
            "[M5.2-GEOMETRY] "
            f"affected={geometry_metrics['affected_cell_count']} "
            f"centroid_error_m={geometry_metrics['cross_track_centroid_error_m']:.9e} "
            f"band_width_m={geometry_metrics['observed_band_width_m']:.9f} "
            f"expected_width_m={geometry_metrics['expected_band_width_m']:.9f} "
            f"hard_forbidden={geometry_metrics['hard_forbidden_deposition']:.9e} "
            f"invalid={geometry_metrics['invalid_cell_deposition']:.9e}"
        )
        print(
            f"[M5.2] validation={validation['status']} output={plan_dir} "
            f"failed_checks={failed} app_close_requested=True",
            flush=True,
        )
        if failed:
            raise RuntimeError(f"M5.2 validation failed: {failed}")
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(
            f"[M5.2-ERROR] type={type(exc).__name__} message={exc!r}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc(file=sys.stderr)
    finally:
        simulation_app.close()
    if exit_code:
        raise SystemExit(exit_code)
