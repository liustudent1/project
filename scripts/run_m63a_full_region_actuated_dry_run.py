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


parser = argparse.ArgumentParser(description="Gate M6.3A actuated full-region dry-run.")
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
from envs.region_autonomous import isaac_terms
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.isaac_env import AbsoluteReplayIsaacEnvCfg, RegionAutonomousIsaacEnv
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.tool_frames import SPRAY_AXIS_TCP, TCP_FRAME_CONTRACT_HASH, link5_spray_tcp_pose_torch, quat_rotate_wxyz_torch
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH
from planning.full_region_actuated_diagnostic import (
    DepositionUpdateCounter,
    JOINT_NAMES,
    classify_failure,
    dry_run_spray_sequences,
    identify_phase_runs,
    lane_tracking_rows,
    same_and_lag_tracking,
    settle_tracking_rows,
    turn_tracking_rows,
    validate_m63a_plan_contract,
    validate_m63a,
)
from planning.full_region_kinematic_oracle import load_frozen_full_region_input


def _runtime_tcp(env, link5_index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    robot = env.scene["robot"]
    link_position = torch_view(robot.data.body_pos_w, name="robot.data.body_pos_w")[:, link5_index] - env.scene.env_origins
    link_quat_xyzw = torch_view(robot.data.body_quat_w, name="robot.data.body_quat_w")[:, link5_index]
    tcp, quat_wxyz = link5_spray_tcp_pose_torch(link_position, link_quat_xyzw)
    axis = quat_rotate_wxyz_torch(quat_wxyz, torch.as_tensor(SPRAY_AXIS_TCP, dtype=torch.float32, device=env.device))
    axis = torch.nn.functional.normalize(axis, dim=1)
    return tcp, axis, link_position, link_quat_xyzw


def _capture(env, link5_index: int) -> dict[str, object]:
    robot = env.scene["robot"]
    tcp, axis, link_position, link_quat = _runtime_tcp(env, link5_index)
    return {
        "joint": torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy(),
        "velocity": torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy(),
        "tcp": tcp[0].detach().cpu().numpy(),
        "axis": axis[0].detach().cpu().numpy(),
        "link5_position": link_position[0].detach().cpu().numpy(),
        "link5_quat_xyzw": link_quat[0].detach().cpu().numpy(),
        "request": bool(env.spray_request[0].item()),
        "enabled": bool(env.spray_enabled[0].item()),
        "effective": bool(env.spray_effective[0].item()),
        "affected_count": int(env.autonomous_affected_cell_count[0].item()),
        "delta": env.autonomous_last_deposit[0].reshape(-1).detach().cpu().numpy().copy(),
        "action_valid": bool(env.autonomous_action_valid[0].item()),
        "collision": bool(isaac_terms.autonomous_collision(env)[0].item()),
    }


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            flattened = {
                name: json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value
                for name, value in row.items()
            }
            writer.writerow(flattened)


def _phase_metrics(plan, actual_joint: np.ndarray, actual_tcp: np.ndarray, delta: np.ndarray) -> dict[str, object]:
    result: dict[str, object] = {}
    for phase, runs in identify_phase_runs(plan.baseline_phase).items():
        mask = np.asarray(plan.baseline_phase) == phase
        joint_error = actual_joint[mask].astype(np.float64) - plan.absolute_joint_targets[mask].astype(np.float64)
        tcp_error = np.linalg.norm(actual_tcp[mask].astype(np.float64) - plan.expected_tcp_positions[mask].astype(np.float64), axis=1)
        result[phase] = {
            "runs": [list(run) for run in runs],
            "step_count": int(np.count_nonzero(mask)),
            "joint_rmse": np.sqrt(np.mean(joint_error**2, axis=0)).tolist(),
            "joint_max_abs_error": np.max(np.abs(joint_error), axis=0).tolist(),
            "tcp_rmse_m": float(np.sqrt(np.mean(tcp_error**2))),
            "tcp_max_m": float(np.max(tcp_error)),
            "deposition_sum": float(np.sum(delta[mask], dtype=np.float64)),
            "deposition_max": float(np.max(delta[mask])),
        }
    return result


def main() -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output_dir).resolve()
    if PROJECT_ROOT.resolve() not in output.parents or not output.is_dir():
        raise ValueError("M6.3A requires a preflight-created output directory inside the migration project")
    frozen = load_frozen_full_region_input(args.plan_root)
    integrity = json.loads((output / "input_integrity.json").read_text(encoding="utf-8"))
    if integrity.get("plan_hash") != frozen.plan.plan_hash or integrity.get("arrays") != frozen.integrity["arrays"]:
        raise ValueError("M6.3A preflight/runtime frozen input mismatch")
    plan = frozen.plan
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id="plane_fixture_001",
        region_id="region_m6_reachable_001",
    )
    if plan.metadata["region_archive_hash"] != task.region_archive_hash:
        raise ValueError("M6.3A RegionTask hash mismatch")
    validate_m63a_plan_contract(plan, task)
    if plan.metadata["tcp_frame_contract_hash"] != TCP_FRAME_CONTRACT_HASH or plan.metadata["deposition_model_contract_hash"] != DEPOSITION_MODEL_CONTRACT_HASH:
        raise ValueError("M6.3A physical contract mismatch")
    planned_request, actual_request_plan = dry_run_spray_sequences(plan.spray_request)
    conditions = task.task_conditions
    paint_config = AutonomousIsaacPaintConfig(
        grid_resolution=task.grid_shape[0], target=float(conditions["target_thickness"]),
        h_min=float(conditions["h_min"]), h_max=float(conditions["h_max"]),
        forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]), target_standoff=task.standoff_m,
    )
    cfg = AbsoluteReplayIsaacEnvCfg()
    cfg.seed = int(args.seed)
    cfg.sim.device = args.device
    cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve())
    cfg.part_id = task.part_id
    cfg.region_id = task.region_id
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 5.0
    cfg.episode_length_s = (len(plan.timestamps) + 20) * float(plan.step_dt[0])
    env = RegionAutonomousIsaacEnv(cfg=cfg)
    try:
        updater = IsaacPaintStateUpdater(env, mesh_hash=task.part.manifest["mesh_hash"], config=paint_config, region_task=task)
        if updater.link5_body_index != 5:
            raise RuntimeError("M6.3A Link_5 body index mismatch")
        if not np.isclose(float(env.physics_dt), 0.01) or int(env.cfg.decimation) != 2 or not np.isclose(float(env.step_dt), 0.02):
            raise RuntimeError("M6.3A runtime timing contract mismatch")
        print(
            f"[M6.3A-SOURCE] project_root={PROJECT_ROOT} robot_usd_path={ROBOT_USD_PATH} plan_root={frozen.source_root} "
            f"plan_hash={plan.plan_hash} region_id={task.region_id} region_hash={task.region_archive_hash} seed={args.seed} "
            f"device={env.device} physics_dt={env.physics_dt} decimation={env.cfg.decimation} control_dt={env.step_dt} "
            f"tcp_contract={TCP_FRAME_CONTRACT_HASH} deposition_contract={DEPOSITION_MODEL_CONTRACT_HASH} "
            "mode=absolute_joint_position_target actual_spray_forced_off=True legacy_sensor_used_for_spray_tcp=False",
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
        reset_tcp_t, reset_axis_t, reset_link_t, reset_link_q = _runtime_tcp(env, updater.link5_body_index)
        reset_tcp = reset_tcp_t[0].detach().cpu().numpy()
        reset_metrics = {
            "joint_position": reset_joint.tolist(), "joint_velocity": reset_velocity.tolist(),
            "link5_position": reset_link_t[0].detach().cpu().numpy().tolist(),
            "link5_quat_xyzw": reset_link_q[0].detach().cpu().numpy().tolist(),
            "canonical_tcp_position": reset_tcp.tolist(),
            "canonical_spray_axis": reset_axis_t[0].detach().cpu().numpy().tolist(),
            "joint_position_max_difference": float(np.max(np.abs(reset_joint - plan.absolute_joint_targets[0]))),
            "joint_velocity_max": float(np.max(np.abs(reset_velocity))),
            "tcp_position_difference_m": float(np.linalg.norm(reset_tcp - plan.expected_tcp_positions[0])),
            "tcp_contract_hash": TCP_FRAME_CONTRACT_HASH,
        }
        reset_pass = reset_metrics["joint_position_max_difference"] <= 1.0e-6 and reset_metrics["joint_velocity_max"] <= 1.0e-6 and reset_metrics["tcp_position_difference_m"] <= 1.0e-4
        reset_metrics["status"] = "PASS" if reset_pass else "FAIL"
        _json(output / "reset_metrics.json", reset_metrics)
        if not reset_pass:
            raise RuntimeError(f"M6.3A reset mismatch: {reset_metrics}")

        counter = DepositionUpdateCounter()
        original_update = updater.update
        def counted_update(env_value, *, dt: float) -> None:
            counter.record()
            original_update(env_value, dt=dt)
        updater.update = counted_update

        count = len(plan.timestamps)
        actual_joint = np.empty((count, 5), dtype=np.float32)
        actual_velocity = np.empty((count, 5), dtype=np.float32)
        actual_tcp = np.empty((count, 3), dtype=np.float32)
        actual_axis = np.empty((count, 3), dtype=np.float32)
        link5_position = np.empty((count, 3), dtype=np.float32)
        link5_quat = np.empty((count, 4), dtype=np.float32)
        request = np.empty(count, dtype=bool)
        enabled = np.empty(count, dtype=bool)
        effective = np.empty(count, dtype=bool)
        affected = np.empty(count, dtype=np.int64)
        action_valid = np.empty(count, dtype=bool)
        collision = np.empty(count, dtype=bool)
        delta = np.empty((count, 1600), dtype=np.float32)
        terminated_steps: list[int] = []
        for step in range(count):
            action = torch.as_tensor(
                np.concatenate((plan.absolute_joint_targets[step], np.asarray([-1.0], dtype=np.float32)))[None],
                dtype=torch.float32, device=env.device,
            )
            counter.begin()
            step_result = env.step(action)
            counter.end()
            captured = _capture(env, updater.link5_body_index)
            if bool(step_result[2][0].item()) or bool(step_result[3][0].item()):
                terminated_steps.append(step)
            actual_joint[step] = captured["joint"]
            actual_velocity[step] = captured["velocity"]
            actual_tcp[step] = captured["tcp"]
            actual_axis[step] = captured["axis"]
            link5_position[step] = captured["link5_position"]
            link5_quat[step] = captured["link5_quat_xyzw"]
            request[step] = captured["request"]
            enabled[step] = captured["enabled"]
            effective[step] = captured["effective"]
            affected[step] = captured["affected_count"]
            action_valid[step] = captured["action_valid"]
            collision[step] = captured["collision"]
            delta[step] = captured["delta"]
            if step % 100 == 0 or step + 1 == count:
                print(f"[M6.3A-STEP] step={step}/{count - 1} phase={plan.baseline_phase[step]} lane={int(plan.lane_index[step])} joint_error_max={float(np.max(np.abs(actual_joint[step] - plan.absolute_joint_targets[step]))):.9e} request={request[step]} enabled={enabled[step]} effective={effective[step]}", flush=True)

        thickness = env.autonomous_paint_grid[0].detach().cpu().numpy().astype(np.float32)
        lower = task.joint_lower.detach().cpu().numpy()
        upper = task.joint_upper.detach().cpu().numpy()
        same, lag = same_and_lag_tracking(plan, actual_joint, actual_tcp)
        lanes = lane_tracking_rows(plan, actual_joint, actual_tcp, actual_axis, task)
        settles = settle_tracking_rows(plan, actual_joint, actual_velocity, actual_tcp)
        turns = turn_tracking_rows(plan, actual_joint, actual_velocity, actual_tcp, lower, upper, settles)
        phase = _phase_metrics(plan, actual_joint, actual_tcp, delta)
        finite = bool(np.isfinite(actual_joint).all() and np.isfinite(actual_velocity).all() and np.isfinite(actual_tcp).all() and np.isfinite(actual_axis).all() and np.isfinite(thickness).all())
        limit_violation = bool(np.any(actual_joint < lower - 1.0e-7) or np.any(actual_joint > upper + 1.0e-7) or not np.all(action_valid))
        validation = validate_m63a(
            same=same, lag=lag, lanes=lanes, turns=turns, settles=settles,
            completed_steps=count, deposition_updates=counter.total,
            plan_request=planned_request, actual_request=request, enabled=enabled, effective=effective,
            thickness=thickness, finite=finite, terminated=bool(terminated_steps), collision=bool(np.any(collision)),
            limit_violation=limit_violation, reset_pass=reset_pass,
            full_region_not_full_part=bool(plan.metadata["full_region_candidate"] and task.region.manifest.get("full_part_coverage") is False),
        )
        failure = {
            "categories": classify_failure(validation, lag),
            "failed_checks": validation["failed_checks"],
            "actuator_tuning_performed": False,
            "plan_modified": False,
        }
        np.savez_compressed(
            output / "dry_run_rollout.npz",
            absolute_joint_target=plan.absolute_joint_targets, actual_joint_state=actual_joint,
            actual_joint_velocity=actual_velocity, expected_tcp_position=plan.expected_tcp_positions,
            actual_spray_tcp_position=actual_tcp, expected_spray_axis=plan.expected_spray_axes,
            actual_spray_axis=actual_axis, actual_link5_position=link5_position,
            actual_link5_quat_xyzw=link5_quat, plan_spray_request=planned_request,
            actual_spray_request=request, spray_enabled=enabled, spray_effective=effective,
            affected_cell_count=affected, step_dt=plan.step_dt, timestamps=plan.timestamps,
            baseline_phase=plan.baseline_phase, lane_index=plan.lane_index,
            delta_thickness=delta, collision=collision, action_valid=action_valid,
        )
        _json(output / "same_step_tracking_metrics.json", same)
        _json(output / "one_step_lag_tracking_metrics.json", lag)
        _write_rows(output / "lane_metrics.csv", lanes)
        _write_rows(output / "turn_metrics.csv", turns)
        _write_rows(output / "settle_metrics.csv", settles)
        _json(output / "phase_metrics.json", phase)
        validation.update({
            "completed_steps": count, "deposition_update_count": counter.total,
            "plan_request_count": int(np.count_nonzero(planned_request)),
            "actual_request_count": int(np.count_nonzero(request)),
            "enabled_count": int(np.count_nonzero(enabled)), "effective_count": int(np.count_nonzero(effective)),
            "thickness_max": float(np.max(thickness)), "thickness_sum": float(np.sum(thickness)),
            "terminated_steps": terminated_steps, "collision_step_count": int(np.count_nonzero(collision)),
            "joint_runtime_min": np.min(actual_joint, axis=0).tolist(), "joint_runtime_max": np.max(actual_joint, axis=0).tolist(),
            "joint_minimum_margin": float(np.min(np.minimum(actual_joint - lower, upper - actual_joint))),
            "physics_dt_s": float(env.physics_dt), "control_decimation": int(env.cfg.decimation),
            "control_dt_s": float(env.step_dt), "link5_body_index": updater.link5_body_index,
            "tcp_contract_hash": TCP_FRAME_CONTRACT_HASH, "deposition_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
        })
        _json(output / "dry_run_validation.json", validation)
        _json(output / "failure_classification.json", failure)
        _json(output / "error_scan.json", {"status": "PENDING_POST_CLOSE"})
        print(f"[M6.3A] validation={validation['status']} recommendation={validation['recommendation']} failed={validation['failed_checks']} output={output} thickness_sum={validation['thickness_sum']:.9e}", flush=True)
        if validation["status"] != "PASS":
            raise RuntimeError(f"M6.3A failed: {failure['categories']}")
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(f"[M6.3A-ERROR] type={type(exc).__name__} message={exc!r}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
    finally:
        simulation_app.close()
    if exit_code:
        raise SystemExit(exit_code)
