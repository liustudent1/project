from __future__ import annotations

import argparse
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


# Verify the single archive input before starting Kit.  Unknown arguments are
# retained for AppLauncher, but no plan/source-log argument is accepted.
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--archive-dir", required=True)
_pre_args, _ = _pre_parser.parse_known_args()
ARCHIVE_DIRECTORY = Path(_pre_args.archive_dir).resolve()

import numpy as np

from envs.project_paths import PROJECT_ROOT as RESOLVED_PROJECT_ROOT
from envs.project_paths import REGION_ARCHIVE_ROOT, ROBOT_USD_PATH
from planning.archive_schema import file_hash
from planning.full_region_replay_archive import (
    M64_AUTHORITATIVE_SOURCE_DIRECTORY_NAME,
    M64_EXECUTION_REPLAY_CONTRACT_HASH,
    load_full_region_replay_archive,
)


if RESOLVED_PROJECT_ROOT.resolve() != PROJECT_ROOT.resolve():
    raise RuntimeError("project root resolver drifted before M6.4 replay")
if ARCHIVE_DIRECTORY.name != "full_region_baseline_archive":
    raise ValueError("M6.4 replay accepts only a full_region_baseline_archive directory")
if M64_AUTHORITATIVE_SOURCE_DIRECTORY_NAME in str(ARCHIVE_DIRECTORY):
    raise ValueError("M6.4 replay input must be the archive, not the M6.3B source directory")

LOADED_ARCHIVE = load_full_region_replay_archive(ARCHIVE_DIRECTORY, verify_robot_usd=True)
LOADED_ARCHIVE.require_physical_replay()
CONTRACT = LOADED_ARCHIVE.execution_contract
if CONTRACT.contract_hash != M64_EXECUTION_REPLAY_CONTRACT_HASH:
    raise ValueError("M6.4 replay execution contract mismatch before AppLauncher")


def _validate_process_isolation_before_app() -> None:
    forbidden = tuple(
        Path(value).resolve()
        for value in (
            r"D:\arm_project",
            r"D:\IsaacLab",
            r"D:\isaacsim",
            r"D:\miniconda\envs\env_isaaclab",
        )
    )
    polluted: list[str] = []
    for entry in sys.path:
        if not entry:
            continue
        resolved = Path(entry).resolve()
        if any(resolved == root or root in resolved.parents for root in forbidden):
            polluted.append(str(resolved))
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if not entry:
            continue
        resolved = Path(entry).resolve()
        if any(resolved == root or root in resolved.parents for root in forbidden):
            polluted.append(f"PYTHONPATH={resolved}")
    for name in ("PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV"):
        if os.environ.get(name):
            polluted.append(f"{name}={os.environ[name]}")
    isaacsim_path = os.environ.get("ISAACSIM_PATH")
    if isaacsim_path and Path(isaacsim_path).resolve() == Path(r"D:\isaacsim").resolve():
        polluted.append(f"ISAACSIM_PATH={isaacsim_path}")
    if polluted:
        raise RuntimeError(f"old environment path pollution detected: {polluted}")


_validate_process_isolation_before_app()


from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M6.4 isolated full-region physical replay.")
parser.add_argument("--archive-dir", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if Path(args.archive_dir).resolve() != ARCHIVE_DIRECTORY:
    raise ValueError("archive directory changed between preflight and AppLauncher")
if args.device not in (None, CONTRACT.simulation_device):
    raise ValueError("CLI device conflicts with archived execution contract")
args.device = CONTRACT.simulation_device


def _next_replay_directory() -> Path:
    base = ARCHIVE_DIRECTORY.parent / "replay_001"
    if not base.exists():
        return base
    for index in range(2, 1000):
        candidate = ARCHIVE_DIRECTORY.parent / f"replay_{index:03d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError("no unused M6.4 replay output directory remains")


OUTPUT_DIRECTORY = _next_replay_directory()
OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=False)
PROCESS_STARTED_UTC = datetime.now(timezone.utc).isoformat()


class _Tee:
    def __init__(self, primary, path: Path) -> None:
        self.primary = primary
        self.file = path.open("w", encoding="utf-8", buffering=1)

    def write(self, value: str) -> int:
        self.primary.write(value)
        self.file.write(value)
        return len(value)

    def flush(self) -> None:
        self.primary.flush()
        self.file.flush()

    def close(self) -> None:
        self.file.close()

    def __getattr__(self, name: str):
        return getattr(self.primary, name)


_stdout_tee = _Tee(sys.stdout, OUTPUT_DIRECTORY / "replay_stdout.txt")
_stderr_tee = _Tee(sys.stderr, OUTPUT_DIRECTORY / "replay_stderr.txt")
sys.stdout = _stdout_tee
sys.stderr = _stderr_tee
_kit_log_root = Path(r"D:\isaacsim_6_0_1\kit\logs\Kit\IsaacLab\3.0")
_kit_logs_before = set(_kit_log_root.glob("kit_*.log")) if _kit_log_root.is_dir() else set()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
sys.stdout = _stdout_tee
sys.stderr = _stderr_tee


import torch
import warp as wp

from envs.isaaclab3_compat import torch_snapshot, torch_view
from envs.region_autonomous import isaac_terms
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.isaac_env import AbsoluteReplayIsaacEnvCfg, RegionAutonomousIsaacEnv
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.tool_frames import SPRAY_AXIS_TCP, link5_spray_tcp_pose_torch, quat_rotate_wxyz_torch
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG
from planning.deposition_kernel import recompute_thickness_exact
from planning.diagnostic_replay_metrics import exact_recompute_metrics
from planning.full_region_actuated_diagnostic import DepositionUpdateCounter
from planning.full_region_actuated_spray import spray_state_metrics, target_statistics
from planning.full_region_kinematic_oracle import region_flat_masks
from planning.full_region_replay_metrics import (
    exact_array_report,
    full_region_motion_metrics,
    full_region_replay_checks,
    full_region_thickness_metrics,
)


def _write_json(name: str, value: object) -> None:
    (OUTPUT_DIRECTORY / name).write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _runtime_tcp(env, link5_index: int):
    robot = env.scene["robot"]
    link_position = torch_view(robot.data.body_pos_w, name="robot.data.body_pos_w")[:, link5_index] - env.scene.env_origins
    link_quat = torch_view(robot.data.body_quat_w, name="robot.data.body_quat_w")[:, link5_index]
    tcp, quat_wxyz = link5_spray_tcp_pose_torch(link_position, link_quat)
    axis = quat_rotate_wxyz_torch(
        quat_wxyz, torch.as_tensor(SPRAY_AXIS_TCP, dtype=torch.float32, device=env.device)
    )
    return tcp, torch.nn.functional.normalize(axis, dim=1), link_position, link_quat


def _capture(env, link5_index: int) -> dict[str, object]:
    robot = env.scene["robot"]
    tcp, axis, link_position, link_quat = _runtime_tcp(env, link5_index)
    return {
        "actual_joint_positions": torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy(),
        "actual_joint_velocities": torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy(),
        "actual_link5_positions": link_position[0].detach().cpu().numpy(),
        "actual_link5_quat_xyzw": link_quat[0].detach().cpu().numpy(),
        "actual_tcp_positions": tcp[0].detach().cpu().numpy(),
        "actual_spray_axes": axis[0].detach().cpu().numpy(),
        "spray_request": bool(env.spray_request[0].item()),
        "spray_enabled": bool(env.spray_enabled[0].item()),
        "spray_effective": bool(env.spray_effective[0].item()),
        "affected_cell_count": int(env.autonomous_affected_cell_count[0].item()),
        "delta_thickness": env.autonomous_last_deposit[0].reshape(-1).detach().cpu().numpy().copy(),
        "collision": bool(isaac_terms.autonomous_collision(env)[0].item()),
        "action_valid": bool(env.autonomous_action_valid[0].item()),
    }


def _process_info() -> dict[str, object]:
    return {
        "pid": os.getpid(),
        "started_utc": PROCESS_STARTED_UTC,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "sys_executable": sys.executable,
        "sys_version": sys.version,
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "torch_version": torch.__version__,
        "warp_version": getattr(wp, "__version__", "unknown"),
        "warp_path": str(Path(wp.__file__).resolve()),
        "environment": {
            name: os.environ.get(name)
            for name in ("PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV", "ISAACSIM_PATH")
        },
    }


def _boundary_signature(task, thickness: np.ndarray) -> dict[str, np.ndarray]:
    masks = region_flat_masks(task)
    values = np.asarray(thickness, dtype=np.float32).reshape(-1)
    ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    return {
        "target_boundary_global_cell_ids": ids[masks["boundary"]],
        "target_boundary_thickness": values[masks["boundary"]],
        "artificial_seam_global_cell_ids": ids[masks["seam"]],
        "artificial_seam_thickness": values[masks["seam"]],
        "permitted_neighbor_global_cell_ids": ids[masks["neighbor"]],
        "permitted_neighbor_thickness": values[masks["neighbor"]],
    }


def _failure_categories(failed: list[str]) -> list[str]:
    categories: list[str] = []
    if any(name.startswith("archive_") or name.startswith("command_") for name in failed):
        categories.append("A_archive_or_command_integrity")
    if any(name.startswith("reset_") for name in failed):
        categories.append("C_reset_state_inconsistent")
    if any(name.startswith(("prismatic_", "revolute_", "tcp_", "spray_axis_", "source_actual_")) for name in failed):
        categories.append("D_actuator_or_physx_nondeterminism")
    if any("spray" in name or "off_phase" in name or "tail" in name for name in failed):
        categories.append("F_spray_timing_inconsistent")
    if any(name.startswith("offline_") for name in failed):
        categories.append("H_deposition_update_or_recompute_inconsistent")
    return categories or (["J_undetermined"] if failed else [])


def main() -> None:
    command = LOADED_ARCHIVE.command_plan
    source = LOADED_ARCHIVE.source_rollout
    np.random.seed(CONTRACT.random_seed)
    torch.manual_seed(CONTRACT.random_seed)
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id=str(LOADED_ARCHIVE.manifest["part_id"]),
        region_id=str(LOADED_ARCHIVE.manifest["region_id"]),
    )
    if task.region_archive_hash != CONTRACT.region_archive_hash:
        raise ValueError("runtime RegionTask hash differs from archived contract")
    if file_hash(ROBOT_USD_PATH) != CONTRACT.robot_usd_sha256:
        raise ValueError("runtime robot USD differs from archived contract")
    conditions = task.task_conditions
    paint_config = AutonomousIsaacPaintConfig(
        grid_resolution=task.grid_shape[0],
        target=float(conditions["target_thickness"]),
        h_min=float(conditions["h_min"]),
        h_max=float(conditions["h_max"]),
        forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]),
        target_standoff=task.standoff_m,
    )
    count = len(command["timestamps"])
    cfg = AbsoluteReplayIsaacEnvCfg()
    cfg.seed = int(CONTRACT.random_seed)
    cfg.sim.device = CONTRACT.simulation_device
    cfg.sim.dt = float(CONTRACT.physics_dt_s)
    cfg.decimation = int(CONTRACT.control_decimation)
    cfg.sim.render_interval = int(CONTRACT.control_decimation)
    cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve())
    cfg.part_id = task.part_id
    cfg.region_id = task.region_id
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 5.0
    cfg.episode_length_s = (count + 20) * float(CONTRACT.control_dt_s)
    env = RegionAutonomousIsaacEnv(cfg=cfg)
    try:
        updater = IsaacPaintStateUpdater(
            env, mesh_hash=task.part.manifest["mesh_hash"], config=paint_config, region_task=task
        )
        robot = env.scene["robot"]
        runtime_limits = torch_snapshot(robot.data.joint_pos_limits, name="robot.data.joint_pos_limits")[0, :5].cpu().numpy()
        expected_limits = np.column_stack((CONTRACT.runtime_joint_lower, CONTRACT.runtime_joint_upper))
        actuator_readback = {
            "stiffness": torch_snapshot(robot.data.joint_stiffness, name="robot.data.joint_stiffness")[0, :5].cpu().numpy(),
            "damping": torch_snapshot(robot.data.joint_damping, name="robot.data.joint_damping")[0, :5].cpu().numpy(),
            "effort_limit_sim": torch_snapshot(robot.data.joint_effort_limits, name="robot.data.joint_effort_limits")[0, :5].cpu().numpy(),
            "velocity_limit_sim": torch_snapshot(robot.data.joint_velocity_limits, name="robot.data.joint_velocity_limits")[0, :5].cpu().numpy(),
        }
        preflight_checks = {
            "archive_contract": CONTRACT.contract_hash == M64_EXECUTION_REPLAY_CONTRACT_HASH,
            "runtime_physics_dt": bool(np.isclose(float(env.physics_dt), CONTRACT.physics_dt_s, rtol=0.0, atol=1.0e-12)),
            "runtime_control_decimation": int(env.cfg.decimation) == CONTRACT.control_decimation,
            "runtime_joint_order": tuple(robot.joint_names) == tuple(CONTRACT.joint_order),
            "runtime_joint_limits": bool(np.allclose(runtime_limits, expected_limits, rtol=0.0, atol=1.0e-6)),
            "runtime_link5_body_index": updater.link5_body_index == CONTRACT.link5_body_index == 5 and robot.body_names[5] == "Link_5",
            "runtime_actuator": all(
                np.allclose(values, float(CONTRACT.actuator_config[name]), rtol=0.0, atol=1.0e-5)
                for name, values in actuator_readback.items()
            ),
        }
        if not all(preflight_checks.values()):
            raise RuntimeError(f"M6.4 runtime contract preflight failed: {preflight_checks}")
        print(
            f"[M6.4-REPLAY-SOURCE] archive={ARCHIVE_DIRECTORY} archive_hash={LOADED_ARCHIVE.archive_hash} "
            f"execution_hash={CONTRACT.contract_hash} region_hash={task.region_archive_hash} seed={CONTRACT.random_seed} "
            f"source_actual_never_used_as_command=True planner_loaded=False legacy_sensor_used_for_spray_tcp=False",
            flush=True,
        )

        env.reset()
        reset_position = torch.as_tensor(CONTRACT.reset_joint_position, dtype=torch.float32, device=env.device).reshape(1, -1)
        reset_velocity = torch.as_tensor(CONTRACT.reset_joint_velocity, dtype=torch.float32, device=env.device).reshape(1, -1)
        robot.write_joint_position_to_sim_index(position=reset_position)
        robot.write_joint_velocity_to_sim_index(velocity=reset_velocity)
        env.sim.forward()
        env.scene.update(dt=0.0)
        reset_joint = torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy()
        reset_velocity_actual = torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy()
        reset_tcp = _runtime_tcp(env, updater.link5_body_index)[0][0].detach().cpu().numpy()
        reset_metrics = {
            "joint_position_max_difference": float(np.max(np.abs(reset_joint - np.asarray(CONTRACT.reset_joint_position)))),
            "joint_velocity_max_abs": float(np.max(np.abs(reset_velocity_actual))),
            "tcp_position_difference_m": float(np.linalg.norm(reset_tcp - np.asarray(CONTRACT.reset_tcp_position_world))),
        }
        reset_checks = {
            "reset_joint_position": reset_metrics["joint_position_max_difference"] <= 1.0e-6,
            "reset_joint_velocity": reset_metrics["joint_velocity_max_abs"] <= 1.0e-6,
            "reset_tcp": reset_metrics["tcp_position_difference_m"] <= 1.0e-4,
        }
        if not all(reset_checks.values()):
            raise RuntimeError(f"M6.4 reset mismatch: {reset_metrics}")

        counter = DepositionUpdateCounter()
        original_update = updater.update

        def counted_update(env_value, *, dt: float):
            counter.record()
            original_update(env_value, dt=dt)

        updater.update = counted_update
        replay = {
            "actual_joint_positions": np.empty((count, 5), np.float32),
            "actual_joint_velocities": np.empty((count, 5), np.float32),
            "actual_link5_positions": np.empty((count, 3), np.float32),
            "actual_link5_quat_xyzw": np.empty((count, 4), np.float32),
            "actual_tcp_positions": np.empty((count, 3), np.float32),
            "actual_spray_axes": np.empty((count, 3), np.float32),
            "spray_request": np.empty(count, bool),
            "spray_enabled": np.empty(count, bool),
            "spray_effective": np.empty(count, bool),
            "affected_cell_count": np.empty(count, np.int64),
            "delta_thickness": np.empty((count, 1600), np.float32),
            "collision": np.empty(count, bool),
            "action_valid": np.empty(count, bool),
            "step_dt": command["step_dt"].copy(),
            "timestamps": command["timestamps"].copy(),
            "baseline_phase": command["baseline_phase"].copy(),
            "lane_index": command["lane_index"].copy(),
        }
        sent_targets = np.empty_like(command["absolute_joint_targets"])
        sent_request = np.empty_like(command["spray_request"])
        terminated_steps: list[int] = []
        for step in range(count):
            spray_action = 1.0 if bool(command["spray_request"][step]) else -1.0
            action = torch.as_tensor(
                np.concatenate((command["absolute_joint_targets"][step], np.asarray([spray_action], np.float32)))[None],
                dtype=torch.float32,
                device=env.device,
            )
            counter.begin()
            result = env.step(action)
            counter.end()
            sent_targets[step] = action[0, :5].detach().cpu().numpy()
            sent_request[step] = bool(action[0, 5].item() > 0.0)
            sample = _capture(env, updater.link5_body_index)
            if bool(result[2][0].item()) or bool(result[3][0].item()):
                terminated_steps.append(step)
            for name in (
                "actual_joint_positions", "actual_joint_velocities", "actual_link5_positions",
                "actual_link5_quat_xyzw", "actual_tcp_positions", "actual_spray_axes",
                "spray_request", "spray_enabled", "spray_effective", "affected_cell_count",
                "delta_thickness", "collision", "action_valid",
            ):
                replay[name][step] = sample[name]
            if step % 100 == 0 or step + 1 == count:
                print(
                    f"[M6.4-REPLAY-STEP] step={step}/{count - 1} phase={command['baseline_phase'][step]} "
                    f"lane={int(command['lane_index'][step])} request={replay['spray_request'][step]} "
                    f"enabled={replay['spray_enabled'][step]} effective={replay['spray_effective'][step]}",
                    flush=True,
                )

        online = env.autonomous_paint_grid[0].detach().cpu().numpy().astype(np.float32)
        masks = region_flat_masks(task)
        positions = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float32)
        normals = np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float32)
        exact_result = recompute_thickness_exact(
            surface_positions=positions,
            surface_normals=normals,
            valid_cell_mask=masks["allowed"],
            actual_spray_tcp_position=replay["actual_tcp_positions"],
            actual_spray_axis=replay["actual_spray_axes"],
            spray_enabled=replay["spray_enabled"],
            initial_thickness=np.zeros(1600, np.float32),
            step_dt=replay["step_dt"],
            deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(),
            device=env.device,
        )
        offline = exact_result.final_thickness[0].detach().cpu().numpy().reshape(task.grid_shape)
        exact_metrics = exact_recompute_metrics(
            online, offline, replay["spray_effective"], exact_result.spray_effective.detach().cpu().numpy()
        )
        command_equality = {
            "absolute_joint_targets": bool(np.array_equal(sent_targets, command["absolute_joint_targets"])),
            "spray_request": bool(np.array_equal(sent_request, command["spray_request"])),
            "timestamps": bool(np.array_equal(replay["timestamps"], command["timestamps"])),
            "step_dt": bool(np.array_equal(replay["step_dt"], command["step_dt"])),
            "baseline_phase": bool(np.array_equal(replay["baseline_phase"], command["baseline_phase"])),
            "lane_index": bool(np.array_equal(replay["lane_index"], command["lane_index"])),
        }
        source_actual_reports = {name: exact_array_report(source[name], replay[name]) for name in source}
        source_actual_equality = {name: bool(report["array_equal"]) for name, report in source_actual_reports.items()}
        motion = full_region_motion_metrics(
            source_joint=source["actual_joint_positions"], replay_joint=replay["actual_joint_positions"],
            source_tcp=source["actual_tcp_positions"], replay_tcp=replay["actual_tcp_positions"],
            source_axis=source["actual_spray_axes"], replay_axis=replay["actual_spray_axes"],
            phase=command["baseline_phase"], lane_index=command["lane_index"], joint_names=CONTRACT.joint_order,
        )
        thickness = full_region_thickness_metrics(
            LOADED_ARCHIVE.source_thickness_online, online, positions=positions, masks=masks
        )
        plan_view = type("ReplayPlan", (), {
            "baseline_phase": command["baseline_phase"],
            "lane_index": command["lane_index"],
            "spray_request": command["spray_request"],
        })()
        spray_base = spray_state_metrics(
            plan_view, replay["spray_request"], replay["spray_enabled"], replay["spray_effective"], replay["delta_thickness"]
        )
        spray = {
            "request_count": spray_base["actual_request_count"],
            "enabled_count": spray_base["enabled_count"],
            "effective_count": spray_base["effective_count"],
            "effective_exact": bool(np.array_equal(replay["spray_effective"], source["spray_effective"])),
            "off_phase_deposition_max": spray_base["off_phase_deposition_max"],
            "first_off_step_deposition_max": spray_base["post_request_first_off_step_deposition_max"],
            "phase": spray_base["phase"],
            "lane": spray_base["lane"],
        }
        runtime_checks = {
            **preflight_checks,
            **reset_checks,
            "completed_1623_steps": len(replay["timestamps"]) == 1623,
            "deposition_update_once_per_step": counter.total == count and all(value == 1 for value in counter.per_step),
            "no_termination": not terminated_steps,
            "no_collision": not bool(np.any(replay["collision"])),
            "all_actions_valid": bool(np.all(replay["action_valid"])),
            "all_finite": all(
                np.isfinite(value).all() for value in replay.values() if np.issubdtype(value.dtype, np.number)
            ),
        }
        checks = full_region_replay_checks(
            command_equality=command_equality,
            source_actual_equality=source_actual_equality,
            motion=motion,
            thickness=thickness,
            exact=exact_metrics,
            spray=spray,
            runtime=runtime_checks,
        )
        quality = target_statistics(online, masks)
        checks.update({
            "target_coverage": quality["target"]["coverage"] >= 0.95,
            "target_underpaint": quality["target"]["underpaint_ratio"] <= 0.05,
            "target_overpaint": quality["target"]["overpaint_ratio"] <= 0.05,
            "saturation_zero": quality["target"]["saturation_ratio"] == 0.0,
        })
        source_signature = {
            name: value.copy()
            for name, value in np.load(ARCHIVE_DIRECTORY / "boundary_deposition_signature.npz", allow_pickle=False).items()
        }
        replay_signature = _boundary_signature(task, online)
        signature_equality = {name: bool(np.array_equal(source_signature[name], replay_signature[name])) for name in source_signature}
        checks["boundary_signature_exact"] = all(signature_equality.values())
        failed = [name for name, passed in checks.items() if not bool(passed)]

        np.savez_compressed(
            OUTPUT_DIRECTORY / "replay_rollout.npz",
            absolute_joint_targets=command["absolute_joint_targets"],
            expected_tcp_positions=command["expected_tcp_positions"],
            expected_spray_axes=command["expected_spray_axes"],
            command_joint_targets_sent=sent_targets,
            command_spray_request_sent=sent_request,
            **replay,
        )
        np.savez_compressed(OUTPUT_DIRECTORY / "source_reference.npz", **source)
        np.save(OUTPUT_DIRECTORY / "source_thickness_online.npy", LOADED_ARCHIVE.source_thickness_online)
        np.save(OUTPUT_DIRECTORY / "replay_thickness_online.npy", online)
        np.save(OUTPUT_DIRECTORY / "replay_thickness_offline_exact.npy", offline)
        np.savez_compressed(OUTPUT_DIRECTORY / "replay_boundary_signature.npz", **replay_signature)
        _write_json("source_vs_replay_motion.json", {"motion": motion, "actual_array_reports": source_actual_reports})
        _write_json("source_vs_replay_thickness.json", thickness)
        _write_json("replay_offline_exact_metrics.json", exact_metrics)
        _write_json("replay_quality_metrics.json", quality)
        _write_json("replay_environment.json", {
            "source_process": {
                "pid": "not_recorded_by_m63b",
                "python": r"D:\IsaacLab_3_0_beta2_patch1\_isaac_sim\kit\python\python.exe",
                "source_directory_name": M64_AUTHORITATIVE_SOURCE_DIRECTORY_NAME,
            },
            "replay_process": _process_info(),
            "archive_hash": LOADED_ARCHIVE.archive_hash,
            "execution_replay_contract_hash": CONTRACT.contract_hash,
            "robot_usd_sha256": CONTRACT.robot_usd_sha256,
            "region_archive_hash": CONTRACT.region_archive_hash,
            "runtime_limits": runtime_limits.tolist(),
            "runtime_actuator": {name: values.tolist() for name, values in actuator_readback.items()},
        })
        _write_json("execution_counter.json", {
            "control_steps": count,
            "deposition_update_count": counter.total,
            "per_step": counter.per_step,
            "all_exactly_one": all(value == 1 for value in counter.per_step),
        })
        validation = {
            "status": "PASS" if not failed else "FAIL",
            "checks": checks,
            "failed_checks": failed,
            "failure_classification": _failure_categories(failed),
            "archive_hash": LOADED_ARCHIVE.archive_hash,
            "execution_replay_contract_hash": CONTRACT.contract_hash,
            "command_array_equality": command_equality,
            "source_actual_array_equality": source_actual_equality,
            "boundary_signature_equality": signature_equality,
            "reset": reset_metrics,
            "request_count": spray["request_count"],
            "enabled_count": spray["enabled_count"],
            "effective_count": spray["effective_count"],
            "terminated_steps": terminated_steps,
            "application_closed": False,
            "error_scan_status": "PENDING_POST_CLOSE",
            "m7_started": False,
        }
        _write_json("replay_validation.json", validation)
        print(
            f"[M6.4-REPLAY] status={validation['status']} archive_hash={LOADED_ARCHIVE.archive_hash} "
            f"source_actual_bitwise={all(source_actual_equality.values())} thickness_bitwise={thickness['array_equal']} "
            f"exact_rmse={exact_metrics['rmse']:.9e} failed={failed} output={OUTPUT_DIRECTORY}",
            flush=True,
        )
        if failed:
            raise RuntimeError(f"M6.4 physical replay validation failed: {failed}")
    finally:
        env.close()


_ERROR_PATTERNS = {
    "Warp CUDA error": re.compile(r"Warp CUDA error", re.IGNORECASE),
    "CUDA error": re.compile(r"CUDA error", re.IGNORECASE),
    "cuDeviceGetUuid": re.compile(r"cuDeviceGetUuid", re.IGNORECASE),
    "unsupported architecture": re.compile(r"unsupported architecture", re.IGNORECASE),
    "http://": re.compile(r"http://", re.IGNORECASE),
    "https://": re.compile(r"https://", re.IGNORECASE),
    "omniverse://": re.compile(r"omniverse://", re.IGNORECASE),
    "legacy_sensor_used_for_spray_tcp=True": re.compile(r"legacy_sensor_used_for_spray_tcp\s*=\s*True", re.IGNORECASE),
    "old_arm_project_path": re.compile(r"D:\\arm_project(?!_isaac601_migration)", re.IGNORECASE),
    "old_IsaacLab_path": re.compile(r"D:\\IsaacLab(?!_3_0_beta2_patch1)", re.IGNORECASE),
    "old_isaacsim_path": re.compile(r"D:\\isaacsim(?!_6_0_1)", re.IGNORECASE),
    "NaN": re.compile(r"\bNaN\b", re.IGNORECASE),
    "Inf": re.compile(r"\bInf\b", re.IGNORECASE),
}


def _write_error_scan() -> dict[str, object]:
    after = set(_kit_log_root.glob("kit_*.log")) if _kit_log_root.is_dir() else set()
    kit_logs = sorted(after - _kit_logs_before, key=lambda path: path.stat().st_mtime)
    files = [OUTPUT_DIRECTORY / "replay_stdout.txt", OUTPUT_DIRECTORY / "replay_stderr.txt", *kit_logs]
    hits = {name: 0 for name in _ERROR_PATTERNS}
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pattern in _ERROR_PATTERNS.items():
            hits[name] += len(pattern.findall(text))
    payload = {
        "scanned_files": [str(path) for path in files],
        "kit_logs": [str(path) for path in kit_logs],
        "pattern_hit_counts": hits,
        "status": "PASS" if not any(hits.values()) else "FAIL",
    }
    _write_json("error_scan.json", payload)
    return payload


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(f"[M6.4-REPLAY-ERROR] type={type(exc).__name__} message={exc!r}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
    simulation_app.close()
    _stdout_tee.flush()
    _stderr_tee.flush()
    scan = _write_error_scan()
    validation_path = OUTPUT_DIRECTORY / "replay_validation.json"
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        validation["application_closed"] = True
        validation["error_scan_status"] = scan["status"]
        validation.setdefault("checks", {})["application_closed"] = True
        validation["checks"]["error_scan"] = scan["status"] == "PASS"
        validation["failed_checks"] = [name for name, passed in validation["checks"].items() if not bool(passed)]
        validation["status"] = "PASS" if not validation["failed_checks"] else "FAIL"
        validation["failure_classification"] = _failure_categories(validation["failed_checks"])
        _write_json("replay_validation.json", validation)
        if validation["status"] != "PASS":
            exit_code = 1
    elif scan["status"] != "PASS":
        exit_code = 1
    _stdout_tee.close()
    _stderr_tee.close()
    if exit_code:
        raise SystemExit(exit_code)

