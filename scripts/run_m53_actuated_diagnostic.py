from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M5.3 normal-actuator straight-line diagnostic.")
parser.add_argument("--mode", choices=("dry_run", "spray_run"), required=True)
parser.add_argument("--plan-dir", required=True)
parser.add_argument("--output-dir", required=True)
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
from envs.region_autonomous.isaac_env import AbsoluteReplayIsaacEnvCfg, RegionAutonomousIsaacEnv
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.tool_frames import SPRAY_AXIS_TCP, TCP_FRAME_CONTRACT_HASH, link5_spray_tcp_pose_torch, quat_rotate_wxyz_torch
from planning.actuated_diagnostic import (
    DepositionUpdateCounter,
    actuated_artifact_metadata,
    classify_dry_run_failure,
    compare_oracle_actuated,
    deposition_geometry_metrics,
    dry_run_validation,
    execute_actuated_control_step,
    requested_spray_sequences,
    tracking_report,
    validate_m53_plan,
)
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG, DEPOSITION_MODEL_CONTRACT_HASH
from planning.deposition_kernel import recompute_thickness_exact
from planning.diagnostic_spray_path import load_diagnostic_spray_path


def _runtime_tcp(env, link5_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene["robot"]
    link_position = torch_view(robot.data.body_pos_w, name="robot.data.body_pos_w")[:, link5_index] - env.scene.env_origins
    link_quat_xyzw = torch_view(robot.data.body_quat_w, name="robot.data.body_quat_w")[:, link5_index]
    tcp, quat_wxyz = link5_spray_tcp_pose_torch(link_position, link_quat_xyzw)
    axis = quat_rotate_wxyz_torch(quat_wxyz, torch.as_tensor(SPRAY_AXIS_TCP, device=env.device))
    axis = torch.nn.functional.normalize(axis, dim=1)
    return tcp, axis


def _capture_post_step(env) -> dict[str, np.ndarray | bool | int]:
    robot = env.scene["robot"]
    return {
        "joint": torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy(),
        "velocity": torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy(),
        "tcp": env.autonomous_actual_spray_tcp_position[0].detach().cpu().numpy().copy(),
        "axis": env.autonomous_actual_spray_axis[0].detach().cpu().numpy().copy(),
        "request": bool(env.spray_request[0].item()),
        "enabled": bool(env.spray_enabled[0].item()),
        "effective": bool(env.spray_effective[0].item()),
        "affected_count": int(env.autonomous_affected_cell_count[0].item()),
        "delta": env.autonomous_last_deposit[0].reshape(-1).detach().cpu().numpy().copy(),
    }


def _phase_deposition(phases: np.ndarray, delta: np.ndarray, request: np.ndarray, enabled: np.ndarray, effective: np.ndarray) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for phase in dict.fromkeys(phases.tolist()):
        mask = phases == phase
        result[str(phase)] = {
            "deposition_sum": float(np.sum(delta[mask])),
            "max_step_cell": float(np.max(delta[mask])),
            "request_steps": int(np.count_nonzero(request[mask])),
            "enabled_steps": int(np.count_nonzero(enabled[mask])),
            "effective_steps": int(np.count_nonzero(effective[mask])),
        }
    return result


def _write_phase_csv(path: Path, report: dict[str, object], joint_names: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["phase", "joint", "rmse", "max_abs_error", "mean_error", "final_error", "velocity_abs_max", "limit_violation", "oscillation", "direction_reversals", "tcp_rmse_m", "tcp_max_m"])
        for phase, phase_data in report["phase"].items():
            for name, joint in zip(joint_names, phase_data["joint"]):
                writer.writerow([
                    phase, name, joint["rmse"], joint["max_abs_error"], joint["mean_error"], joint["final_error"], joint["velocity_abs_max"], joint["limit_violation"], joint["oscillation_detected"], joint["direction_reversal_count"], phase_data["tcp"]["rmse_m"], phase_data["tcp"]["max_m"],
                ])


def _save_rollout(path: Path, *, plan, actual_joint: np.ndarray, actual_velocity: np.ndarray, actual_tcp: np.ndarray, actual_axis: np.ndarray, planned_request: np.ndarray, actual_request: np.ndarray, enabled: np.ndarray, effective: np.ndarray, affected_count: np.ndarray | None = None) -> None:
    arrays = {
        "absolute_joint_target": plan.absolute_joint_targets,
        "actual_joint_state": actual_joint,
        "actual_joint_velocity": actual_velocity,
        "expected_tcp_position": plan.expected_tcp_positions,
        "actual_spray_tcp_position": actual_tcp,
        "expected_spray_axis": plan.expected_spray_axes,
        "actual_spray_axis": actual_axis,
        "planned_spray_request": planned_request,
        "spray_request": actual_request,
        "actual_spray_request": actual_request,
        "spray_enabled": enabled,
        "spray_effective": effective,
        "step_dt": plan.step_dt,
        "timestamps": plan.timestamps,
        "diagnostic_phase": plan.diagnostic_phase,
    }
    if affected_count is not None:
        arrays["affected_cell_count"] = affected_count
    np.savez_compressed(path, **arrays)


def _load_expected_hashes(output: Path, mode: str) -> dict[str, str] | None:
    contract_path = output / "m53_plan_contract.json"
    if mode == "dry_run":
        return None
    if not contract_path.is_file():
        raise ValueError("spray_run requires the successful dry_run plan contract")
    data = json.loads(contract_path.read_text(encoding="utf-8"))
    if data.get("dry_run_validation") != "PASS":
        raise ValueError("spray_run is forbidden because dry_run did not pass")
    return dict(data["plan_array_hashes"])


def main() -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    plan_dir = Path(args.plan_dir).resolve()
    output = Path(args.output_dir).resolve()
    if PROJECT_ROOT.resolve() not in plan_dir.parents or PROJECT_ROOT.resolve() not in output.parents:
        raise ValueError("M5.3 plan and output must be inside the migration project")
    output.mkdir(parents=True, exist_ok=True)
    plan = load_diagnostic_spray_path(plan_dir)
    task = RectangularRegionTaskSpec()
    expected_hashes = _load_expected_hashes(output, args.mode)
    hashes = validate_m53_plan(plan, task, expected_hashes=expected_hashes)
    planned_request, actual_request_plan = requested_spray_sequences(plan, args.mode)
    if args.mode == "spray_run":
        with np.load(output / "dry_run_rollout.npz", allow_pickle=False) as dry:
            for name, expected in (
                ("absolute_joint_target", plan.absolute_joint_targets),
                ("timestamps", plan.timestamps),
                ("step_dt", plan.step_dt),
                ("diagnostic_phase", plan.diagnostic_phase),
            ):
                if not np.array_equal(dry[name], expected):
                    raise ValueError(f"M5.3A/B input array mismatch: {name}")

    conditions = task.task_conditions
    paint_config = AutonomousIsaacPaintConfig(
        grid_resolution=task.grid_shape[0],
        target=float(conditions["target_thickness"]),
        h_min=float(conditions["h_min"]),
        h_max=float(conditions["h_max"]),
        forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]),
        target_standoff=task.standoff_m,
    )
    env_cfg = AbsoluteReplayIsaacEnvCfg()
    env_cfg.seed = int(args.seed)
    env_cfg.sim.device = args.device
    env_cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve())
    env_cfg.part_id = task.part_id
    env_cfg.region_id = task.region_id
    env_cfg.scene.num_envs = 1
    env_cfg.scene.env_spacing = 5.0
    env_cfg.episode_length_s = (len(plan.timestamps) + 20) * float(plan.step_dt[0])
    env = RegionAutonomousIsaacEnv(cfg=env_cfg)
    try:
        updater = IsaacPaintStateUpdater(env, mesh_hash=task.part.manifest["mesh_hash"], config=paint_config, region_task=task)
        if updater.link5_body_index != 5:
            raise RuntimeError(f"Link_5 body index mismatch: {updater.link5_body_index}")
        env.reset()
        robot = env.scene["robot"]
        reset_target = torch.as_tensor(plan.absolute_joint_targets[0:1], dtype=torch.float32, device=env.device)
        robot.write_joint_position_to_sim_index(position=reset_target)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(reset_target))
        env.sim.forward()
        env.scene.update(dt=0.0)
        reset_joint = torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy()
        reset_velocity = torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy()
        reset_tcp_t, reset_axis_t = _runtime_tcp(env, updater.link5_body_index)
        reset_tcp = reset_tcp_t[0].detach().cpu().numpy()
        reset_axis = reset_axis_t[0].detach().cpu().numpy()
        lower = task.joint_lower.numpy()
        upper = task.joint_upper.numpy()
        reset_metrics = {
            "joint_error_max": float(np.max(np.abs(reset_joint - plan.absolute_joint_targets[0]))),
            "joint_velocity_abs_max": float(np.max(np.abs(reset_velocity))),
            "tcp_position_error_m": float(np.linalg.norm(reset_tcp - plan.expected_tcp_positions[0])),
            "axis_error_deg": float(np.degrees(np.arccos(np.clip(np.dot(reset_axis, plan.expected_spray_axes[0]), -1.0, 1.0)))),
            "joint_finite": bool(np.isfinite(reset_joint).all()),
            "velocity_finite": bool(np.isfinite(reset_velocity).all()),
            "within_limits": bool(np.all(reset_joint >= lower) and np.all(reset_joint <= upper)),
        }
        reset_pass = bool(reset_metrics["joint_error_max"] <= 1.0e-6 and reset_metrics["joint_velocity_abs_max"] <= 1.0e-6 and reset_metrics["joint_finite"] and reset_metrics["velocity_finite"] and reset_metrics["within_limits"])
        print(
            f"[M5.3-RESET] mode={args.mode} validation={'PASS' if reset_pass else 'FAIL'} "
            f"joint_error_max={reset_metrics['joint_error_max']:.9e} velocity_max={reset_metrics['joint_velocity_abs_max']:.9e} "
            f"tcp_error_m={reset_metrics['tcp_position_error_m']:.9e}", flush=True,
        )
        if not reset_pass:
            raise RuntimeError(f"M5.3 reset validation failed: {reset_metrics}")

        counter = DepositionUpdateCounter()
        original_update = updater.update

        def counted_update(env_value, *, dt: float) -> None:
            counter.record_update()
            original_update(env_value, dt=dt)

        updater.update = counted_update
        count = len(plan.timestamps)
        actual_joint = np.empty((count, 5), dtype=np.float32)
        actual_velocity = np.empty((count, 5), dtype=np.float32)
        actual_tcp = np.empty((count, 3), dtype=np.float32)
        actual_axis = np.empty((count, 3), dtype=np.float32)
        request = np.empty(count, dtype=bool)
        enabled = np.empty(count, dtype=bool)
        effective = np.empty(count, dtype=bool)
        affected_count = np.empty(count, dtype=np.int64)
        delta = np.empty((count, task.grid_shape[0] * task.grid_shape[1]), dtype=np.float32)
        terminated_any = False
        for step in range(count):
            spray_value = 1.0 if actual_request_plan[step] else -1.0
            action = torch.as_tensor(
                np.concatenate((plan.absolute_joint_targets[step], np.asarray([spray_value], dtype=np.float32)))[None],
                dtype=torch.float32,
                device=env.device,
            )
            counter.begin_control_step()
            step_result, captured = execute_actuated_control_step(env, action, _capture_post_step)
            counter.end_control_step()
            terminated = bool(step_result[2][0].item()) or bool(step_result[3][0].item())
            terminated_any = terminated_any or terminated
            actual_joint[step] = captured["joint"]
            actual_velocity[step] = captured["velocity"]
            actual_tcp[step] = captured["tcp"]
            actual_axis[step] = captured["axis"]
            request[step] = captured["request"]
            enabled[step] = captured["enabled"]
            effective[step] = captured["effective"]
            affected_count[step] = captured["affected_count"]
            delta[step] = captured["delta"]
            if step % 50 == 0 or step + 1 == count:
                error = float(np.max(np.abs(actual_joint[step] - plan.absolute_joint_targets[step])))
                print(
                    f"[M5.3-STEP] mode={args.mode} step={step}/{count - 1} phase={plan.diagnostic_phase[step]} "
                    f"joint_error_max={error:.9e} request={request[step]} enabled={enabled[step]} "
                    f"effective={effective[step]} deposition_updates={counter.updates_per_step[-1]}", flush=True,
                )

        thickness = env.autonomous_paint_grid[0].detach().cpu().numpy().astype(np.float32)
        report = tracking_report(
            plan=plan,
            actual_joint=actual_joint,
            actual_velocity=actual_velocity,
            actual_tcp=actual_tcp,
            actual_axis=actual_axis,
            joint_lower=lower,
            joint_upper=upper,
        )
        common = {
            "artifact": actuated_artifact_metadata(hashes, mode=args.mode),
            "source_plan_directory": str(plan_dir),
            "plan_array_hashes": hashes,
            "seed": args.seed,
            "physics_device": str(env.device),
            "control_dt_s": float(plan.step_dt[0]),
            "physics_dt_s": float(env.physics_dt),
            "control_decimation": int(env.cfg.decimation),
            "link5_body_index": updater.link5_body_index,
            "reset": reset_metrics,
            "tracking": report,
            "deposition_update_total": counter.total_updates,
            "deposition_updates_per_step_unique": sorted(set(counter.updates_per_step)),
            "terminated_or_timeout": terminated_any,
            "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
            "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
            "legacy_sensor_used_for_spray_tcp": False,
        }
        if args.mode == "dry_run":
            validation = dry_run_validation(
                report=report,
                actual_request=request,
                enabled=enabled,
                effective=effective,
                thickness=thickness,
                completed_steps=count,
                finite=bool(np.isfinite(actual_joint).all() and np.isfinite(actual_velocity).all() and np.isfinite(actual_tcp).all() and np.isfinite(actual_axis).all()),
                terminated=terminated_any,
            )
            validation["checks"]["reset_state"] = reset_pass
            validation["checks"]["single_deposition_update_per_step"] = counter.total_updates == count and set(counter.updates_per_step) == {1}
            validation["failed_checks"] = [name for name, passed in validation["checks"].items() if not passed]
            validation["status"] = "PASS" if not validation["failed_checks"] else "FAIL"
            validation["failure_classification"] = classify_dry_run_failure(validation, report)
            metrics = dict(common)
            metrics.update({
                "planned_spray_request_count": int(np.count_nonzero(planned_request)),
                "actual_spray_request_count": int(np.count_nonzero(request)),
                "spray_enabled_count": int(np.count_nonzero(enabled)),
                "spray_effective_count": int(np.count_nonzero(effective)),
                "thickness_sum": float(np.sum(thickness)),
                "thickness_max": float(np.max(thickness)),
            })
            _save_rollout(output / "dry_run_rollout.npz", plan=plan, actual_joint=actual_joint, actual_velocity=actual_velocity, actual_tcp=actual_tcp, actual_axis=actual_axis, planned_request=planned_request, actual_request=request, enabled=enabled, effective=effective)
            (output / "dry_run_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (output / "dry_run_validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _write_phase_csv(output / "dry_run_phase_metrics.csv", report, tuple(task.joint_lower.new_tensor([])) if False else ("move1", "move2", "move3", "rotate1", "rotate2"))
            plan_contract = {
                "source_plan_directory": str(plan_dir),
                "plan_array_hashes": hashes,
                "dry_run_validation": validation["status"],
                "seed": args.seed,
                "reset_joint_state": reset_joint.tolist(),
            }
            (output / "m53_plan_contract.json").write_text(json.dumps(plan_contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(
                f"[M5.3A] validation={validation['status']} output={output} failed={validation['failed_checks']} "
                f"tcp_full_max={report['full_tcp']['max_m']:.9e} tcp_spray_max={report['spray_line_tcp']['max_m']:.9e} "
                f"speed_median={report['spray_geometry']['actual_speed_median_m_per_s']:.9f} "
                f"thickness_sum={float(np.sum(thickness)):.9e}", flush=True,
            )
            if validation["status"] != "PASS":
                raise RuntimeError(f"M5.3A failed: {validation['failure_classification']}")
        else:
            phase_deposition = _phase_deposition(plan.diagnostic_phase, delta, request, enabled, effective)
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
            difference = offline - thickness
            exact = {
                "rmse": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
                "max_abs_error": float(np.max(np.abs(difference))),
                "affected_set_equal": bool(np.array_equal(offline > 0.0, thickness > 0.0)),
                "spray_effective_equal": bool(np.array_equal(effective, offline_result.spray_effective.detach().cpu().numpy())),
                "final_cellwise_equal": bool(np.array_equal(offline, thickness)),
                "delta_stepwise_equal": bool(np.array_equal(delta, offline_result.delta_per_step.detach().cpu().numpy())),
            }
            geometry, geometry_checks = deposition_geometry_metrics(
                plan=plan,
                actual_tcp=actual_tcp,
                final_thickness=thickness.reshape(-1),
                cell_positions=surface_positions,
                valid=valid,
                target=target_mask,
                forbidden=forbidden,
                grid_shape=task.grid_shape,
            )
            oracle_thickness = np.load(plan_dir / "oracle_thickness_online.npy", allow_pickle=False)
            oracle_metrics_file = json.loads((plan_dir / "oracle_metrics.json").read_text(encoding="utf-8"))
            oracle_geometry = {
                "interior_mean": oracle_metrics_file["geometry"]["interior_centerline_thickness_mean"],
                "deposition_centroid_world": oracle_metrics_file["geometry"]["deposition_centroid_world"],
            }
            oracle_compare, oracle_checks = compare_oracle_actuated(oracle_thickness, thickness, oracle_geometry, geometry)
            off = plan.diagnostic_phase != "spray_line"
            checks = {
                "completed_444_steps": count == 444,
                "all_values_finite": bool(np.isfinite(actual_joint).all() and np.isfinite(actual_tcp).all() and np.isfinite(thickness).all()),
                "no_termination": not terminated_any,
                "single_deposition_update_per_step": counter.total_updates == count and set(counter.updates_per_step) == {1},
                "request_count_260": int(np.count_nonzero(request)) == 260,
                "enabled_count_260": int(np.count_nonzero(enabled)) == 260,
                "effective_count_260": int(np.count_nonzero(effective)) == 260,
                "off_phase_zero": float(np.max(delta[off])) == 0.0,
                "no_tail_spray": float(np.max(delta[~request])) == 0.0,
                "offline_rmse": exact["rmse"] <= 1.0e-7,
                "offline_max": exact["max_abs_error"] <= 1.0e-6,
                "offline_affected": exact["affected_set_equal"],
                "offline_effective": exact["spray_effective_equal"],
                "offline_final": exact["final_cellwise_equal"],
                **geometry_checks,
                **{f"oracle_{name}": value for name, value in oracle_checks.items()},
            }
            failed = [name for name, passed in checks.items() if not passed]
            validation = {"status": "PASS" if not failed else "FAIL", "checks": checks, "failed_checks": failed}
            metrics = dict(common)
            metrics.update({
                "planned_spray_request_count": int(np.count_nonzero(planned_request)),
                "actual_spray_request_count": int(np.count_nonzero(request)),
                "spray_enabled_count": int(np.count_nonzero(enabled)),
                "spray_effective_count": int(np.count_nonzero(effective)),
                "phase_deposition": phase_deposition,
                "thickness_sum": float(np.sum(thickness)),
                "thickness_max": float(np.max(thickness)),
                "geometry": geometry,
                "offline_exact": exact,
            })
            _save_rollout(output / "spray_run_rollout.npz", plan=plan, actual_joint=actual_joint, actual_velocity=actual_velocity, actual_tcp=actual_tcp, actual_axis=actual_axis, planned_request=planned_request, actual_request=request, enabled=enabled, effective=effective, affected_count=affected_count)
            np.save(output / "spray_run_thickness_online.npy", thickness)
            np.save(output / "spray_run_thickness_offline_exact.npy", offline)
            (output / "spray_run_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (output / "spray_run_validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (output / "oracle_vs_actuated_metrics.json").write_text(json.dumps({"metrics": oracle_compare, "checks": oracle_checks}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(
                f"[M5.3B] validation={validation['status']} output={output} failed={failed} "
                f"request={int(np.count_nonzero(request))} enabled={int(np.count_nonzero(enabled))} effective={int(np.count_nonzero(effective))} "
                f"thickness_sum={float(np.sum(thickness)):.9f} offline_rmse={exact['rmse']:.9e}", flush=True,
            )
            if validation["status"] != "PASS":
                raise RuntimeError(f"M5.3B failed: {failed}")
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(f"[M5.3-ERROR] mode={args.mode} type={type(exc).__name__} message={exc!r}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
    finally:
        simulation_app.close()
    if exit_code:
        raise SystemExit(exit_code)
