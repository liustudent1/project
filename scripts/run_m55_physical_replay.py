from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# The archive is verified before AppLauncher is instantiated.  This preliminary
# parser intentionally accepts all remaining AppLauncher arguments as unknown.
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--archive-dir", required=True)
_pre_args, _pre_unknown = _pre_parser.parse_known_args()
ARCHIVE_DIRECTORY = Path(_pre_args.archive_dir).resolve()

import numpy as np

from envs.project_paths import PROJECT_ROOT as RESOLVED_PROJECT_ROOT
from envs.project_paths import REGION_ARCHIVE_ROOT, ROBOT_USD_PATH
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.diagnostic_replay_archive import load_diagnostic_replay_archive
from planning.execution_replay_contract import (
    ExecutionReplayContract,
    build_m53_execution_replay_contract,
)


def _current_execution_contract(loaded) -> ExecutionReplayContract:
    """Rebuild the current executable side of the archived physical contract."""

    archived = loaded.execution_contract
    if not isinstance(archived, ExecutionReplayContract):
        archived = ExecutionReplayContract.from_canonical_payload(archived)
    current_task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id=str(loaded.manifest["part_id"]),
        region_id=str(loaded.manifest["region_id"]),
        require_isaac_compatible=True,
    )
    return build_m53_execution_replay_contract(
        trajectory=loaded.trajectory,
        region_archive_hash=current_task.region_archive_hash,
        reset_joint_position=archived.reset_joint_position,
        reset_joint_velocity=archived.reset_joint_velocity,
        reset_tcp_position_world=archived.reset_tcp_position_world,
        reset_spray_axis_world=archived.reset_spray_axis_world,
        random_seed=archived.random_seed,
        simulation_device=archived.simulation_device,
        robot_usd_path=ROBOT_USD_PATH,
    )


if RESOLVED_PROJECT_ROOT.resolve() != PROJECT_ROOT.resolve():
    raise RuntimeError("project root resolver drifted before physical replay")
_initial_archive = load_diagnostic_replay_archive(
    ARCHIVE_DIRECTORY,
    require_physical_replay=False,
    verify_robot_usd=True,
)
EXPECTED_EXECUTION_CONTRACT = _current_execution_contract(_initial_archive)
LOADED_ARCHIVE = load_diagnostic_replay_archive(
    ARCHIVE_DIRECTORY,
    expected_execution_contract=EXPECTED_EXECUTION_CONTRACT,
    require_physical_replay=True,
    verify_robot_usd=True,
)


def _validate_process_isolation_before_app() -> None:
    forbidden_roots = tuple(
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
        try:
            resolved = Path(entry).resolve()
        except OSError:
            continue
        if any(resolved == root or root in resolved.parents for root in forbidden_roots):
            polluted.append(str(resolved))
    # The parent process clears PYTHONPATH before invoking isaaclab.bat.  The
    # launcher then deliberately repopulates it with the *new* Isaac Lab/Sim
    # package roots, so validate each resulting entry instead of rejecting a
    # non-empty PYTHONPATH wholesale.
    python_path = os.environ.get("PYTHONPATH", "")
    for entry in python_path.split(os.pathsep):
        if not entry:
            continue
        try:
            resolved = Path(entry).resolve()
        except OSError:
            continue
        if any(resolved == root or root in resolved.parents for root in forbidden_roots):
            polluted.append(f"PYTHONPATH={resolved}")
    for name in ("PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV"):
        if os.environ.get(name):
            polluted.append(f"{name}={os.environ[name]}")
    isaacsim_path = os.environ.get("ISAACSIM_PATH")
    if isaacsim_path and Path(isaacsim_path).resolve() == Path(r"D:\isaacsim").resolve():
        polluted.append(f"ISAACSIM_PATH={isaacsim_path}")
    if polluted:
        raise RuntimeError(f"old environment path pollution detected before AppLauncher: {polluted}")


_validate_process_isolation_before_app()


from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M5.5 isolated physical replay from one M5.4 archive.")
parser.add_argument("--archive-dir", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if Path(args.archive_dir).resolve() != ARCHIVE_DIRECTORY:
    raise RuntimeError("archive directory changed between preflight and launcher parsing")
if args.device not in (None, EXPECTED_EXECUTION_CONTRACT.simulation_device):
    raise ValueError(
        f"CLI device {args.device!r} conflicts with archived execution device "
        f"{EXPECTED_EXECUTION_CONTRACT.simulation_device!r}"
    )
args.device = EXPECTED_EXECUTION_CONTRACT.simulation_device

def _next_output_directory() -> Path:
    base = ARCHIVE_DIRECTORY.parent / "m55_replay"
    if not base.exists():
        return base
    for index in range(2, 1000):
        candidate = ARCHIVE_DIRECTORY.parent / f"m55_replay_{index:03d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError("no unused M5.5 replay output directory is available")


OUTPUT_DIRECTORY = _next_output_directory()
OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=False)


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
# AppLauncher/Kit may replace Python's stream objects during initialization.
# Reinstall the tee after launch so runtime diagnostics are persisted.
sys.stdout = _stdout_tee
sys.stderr = _stderr_tee


import torch
import warp as wp

from envs.isaaclab3_compat import torch_snapshot, torch_view
from envs.region_autonomous.isaac_env import AbsoluteReplayIsaacEnvCfg, RegionAutonomousIsaacEnv
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.tool_frames import SPRAY_AXIS_TCP, link5_spray_tcp_pose_torch, quat_rotate_wxyz_torch
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG
from planning.deposition_kernel import recompute_thickness_exact
from planning.diagnostic_replay_metrics import (
    exact_recompute_metrics,
    input_array_equality,
    phase_deposition_metrics,
    replay_gate_checks,
    thickness_replay_metrics,
    trajectory_replay_metrics,
)


def _runtime_tcp(env, link5_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene["robot"]
    link_position = torch_view(robot.data.body_pos_w, name="robot.data.body_pos_w")[:, link5_index] - env.scene.env_origins
    link_quat_xyzw = torch_view(robot.data.body_quat_w, name="robot.data.body_quat_w")[:, link5_index]
    tcp, quat_wxyz = link5_spray_tcp_pose_torch(link_position, link_quat_xyzw)
    axis = quat_rotate_wxyz_torch(quat_wxyz, torch.as_tensor(SPRAY_AXIS_TCP, device=env.device))
    return tcp, torch.nn.functional.normalize(axis, dim=1)


def _capture(env) -> dict[str, np.ndarray | bool | int]:
    robot = env.scene["robot"]
    return {
        "joint": torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy(),
        "velocity": torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy(),
        "tcp": env.autonomous_actual_spray_tcp_position[0].detach().cpu().numpy().copy(),
        "axis": env.autonomous_actual_spray_axis[0].detach().cpu().numpy().copy(),
        "request": bool(env.spray_request[0].item()),
        "enabled": bool(env.spray_enabled[0].item()),
        "effective": bool(env.spray_effective[0].item()),
        "affected": int(env.autonomous_affected_cell_count[0].item()),
        "delta": env.autonomous_last_deposit[0].reshape(-1).detach().cpu().numpy().copy(),
    }


def _process_info() -> dict[str, object]:
    return {
        "pid": os.getpid(),
        "sys_executable": sys.executable,
        "sys_version": sys.version,
        "argv": sys.argv,
        "sys_path": list(sys.path),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "PYTHONPATH",
                "PYTHONHOME",
                "CONDA_PREFIX",
                "CONDA_DEFAULT_ENV",
                "VIRTUAL_ENV",
                "ISAACSIM_PATH",
            )
        },
        "project_root": str(PROJECT_ROOT),
        "torch_version": torch.__version__,
        "warp_version": getattr(wp, "__version__", "unknown"),
        "warp_path": str(Path(wp.__file__).resolve()),
    }


def _write_json(name: str, value: object) -> None:
    (OUTPUT_DIRECTORY / name).write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _classify_failures(failed: list[str]) -> list[str]:
    categories: list[str] = []
    if any(name.startswith("reset_") for name in failed):
        categories.append("C_reset_state_inconsistent")
    if any(name.startswith("input_") and "spray" not in name for name in failed):
        categories.append("E_command_timing_or_input_inconsistent")
    if any("spray" in name or "request" in name or "enabled" in name for name in failed):
        categories.append("F_spray_timing_inconsistent")
    if any(name.startswith(("tcp_", "spray_axis")) for name in failed):
        categories.append("G_runtime_tcp_data_source_inconsistent")
    if any(name.startswith("offline_") for name in failed):
        categories.append("H_deposition_update_or_recompute_inconsistent")
    if any(name.startswith(("prismatic_", "revolute_")) for name in failed):
        categories.append("D_actuator_or_physx_nondeterminism")
    if any(name.startswith(("thickness_", "total_", "affected_", "centroid")) for name in failed):
        categories.append("D_actuator_or_physx_nondeterminism")
    return list(dict.fromkeys(categories)) or (["J_undetermined"] if failed else [])


def main() -> dict[str, object]:
    contract = EXPECTED_EXECUTION_CONTRACT
    trajectory = LOADED_ARCHIVE.trajectory
    manifest = LOADED_ARCHIVE.manifest
    np.random.seed(contract.random_seed)
    torch.manual_seed(contract.random_seed)
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id=str(manifest["part_id"]),
        region_id=str(manifest["region_id"]),
        require_isaac_compatible=True,
    )
    if task.region_archive_hash != contract.region_archive_hash:
        raise ValueError("runtime RegionTask archive hash differs from replay contract")
    conditions = task.task_conditions
    paint_config = AutonomousIsaacPaintConfig(
        grid_resolution=task.grid_shape[0],
        target=float(conditions["target_thickness"]),
        h_min=float(conditions["h_min"]),
        h_max=float(conditions["h_max"]),
        forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]),
        target_standoff=task.standoff_m,
    )
    count = len(trajectory["timestamps"])
    env_cfg = AbsoluteReplayIsaacEnvCfg()
    env_cfg.seed = int(contract.random_seed)
    env_cfg.sim.device = contract.simulation_device
    env_cfg.sim.dt = float(contract.physics_dt_s)
    env_cfg.decimation = int(contract.control_decimation)
    env_cfg.sim.render_interval = int(contract.control_decimation)
    env_cfg.region_archive_root = str(REGION_ARCHIVE_ROOT.resolve())
    env_cfg.part_id = task.part_id
    env_cfg.region_id = task.region_id
    env_cfg.scene.num_envs = 1
    env_cfg.scene.env_spacing = 5.0
    env_cfg.episode_length_s = (count + 20) * float(contract.control_dt_s)
    env = RegionAutonomousIsaacEnv(cfg=env_cfg)
    try:
        updater = IsaacPaintStateUpdater(
            env,
            mesh_hash=task.part.manifest["mesh_hash"],
            config=paint_config,
            region_task=task,
        )
        robot = env.scene["robot"]
        if not np.isclose(float(env.physics_dt), contract.physics_dt_s, rtol=0.0, atol=1.0e-12):
            raise RuntimeError("runtime physics dt differs from replay contract")
        if int(env.cfg.decimation) != contract.control_decimation:
            raise RuntimeError("runtime control decimation differs from replay contract")
        if tuple(robot.joint_names) != tuple(contract.joint_order):
            raise RuntimeError(f"runtime joint order mismatch: {robot.joint_names}")
        if updater.link5_body_index != contract.link5_body_index or robot.body_names[updater.link5_body_index] != "Link_5":
            raise RuntimeError("runtime Link_5 body index differs from replay contract")
        runtime_limits = torch_snapshot(
            robot.data.joint_pos_limits, name="robot.data.joint_pos_limits"
        )[0, :5].cpu().numpy()
        expected_limits = np.column_stack(
            (contract.runtime_joint_lower, contract.runtime_joint_upper)
        )
        if not np.allclose(runtime_limits, expected_limits, rtol=0.0, atol=1.0e-6):
            raise RuntimeError(
                f"runtime joint limits differ from replay contract: {runtime_limits.tolist()}"
            )
        actuator_readback = {
            "stiffness": torch_snapshot(
                robot.data.joint_stiffness, name="robot.data.joint_stiffness"
            )[0, :5].cpu().numpy(),
            "damping": torch_snapshot(
                robot.data.joint_damping, name="robot.data.joint_damping"
            )[0, :5].cpu().numpy(),
            "effort_limit_sim": torch_snapshot(
                robot.data.joint_effort_limits, name="robot.data.joint_effort_limits"
            )[0, :5].cpu().numpy(),
            "velocity_limit_sim": torch_snapshot(
                robot.data.joint_velocity_limits, name="robot.data.joint_velocity_limits"
            )[0, :5].cpu().numpy(),
        }
        for name, values in actuator_readback.items():
            expected_value = float(contract.actuator_config[name])
            if not np.allclose(values, expected_value, rtol=0.0, atol=1.0e-5):
                raise RuntimeError(
                    f"runtime actuator {name} differs from replay contract: {values.tolist()}"
                )
        env.reset()
        reset_position = torch.as_tensor(contract.reset_joint_position, dtype=torch.float32, device=env.device).reshape(1, -1)
        reset_velocity = torch.as_tensor(contract.reset_joint_velocity, dtype=torch.float32, device=env.device).reshape(1, -1)
        robot.write_joint_position_to_sim_index(position=reset_position)
        robot.write_joint_velocity_to_sim_index(velocity=reset_velocity)
        env.sim.forward()
        env.scene.update(dt=0.0)
        actual_reset_joint = torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5].cpu().numpy()
        actual_reset_velocity = torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5].cpu().numpy()
        actual_reset_tcp, actual_reset_axis = _runtime_tcp(env, updater.link5_body_index)
        actual_reset_tcp_np = actual_reset_tcp[0].detach().cpu().numpy()
        actual_reset_axis_np = actual_reset_axis[0].detach().cpu().numpy()
        reset_metrics = {
            "joint_position_max_difference": float(np.max(np.abs(actual_reset_joint - np.asarray(contract.reset_joint_position)))),
            "joint_velocity_max_abs": float(np.max(np.abs(actual_reset_velocity))),
            "tcp_position_difference_m": float(np.linalg.norm(actual_reset_tcp_np - np.asarray(contract.reset_tcp_position_world))),
            "axis_difference_deg": float(np.degrees(np.arccos(np.clip(np.dot(actual_reset_axis_np, contract.reset_spray_axis_world), -1.0, 1.0)))),
        }
        reset_checks = {
            "joint_position": reset_metrics["joint_position_max_difference"] <= 1.0e-6,
            "joint_velocity": reset_metrics["joint_velocity_max_abs"] <= 1.0e-6,
            "tcp_position": reset_metrics["tcp_position_difference_m"] <= 1.0e-4,
        }
        if not all(reset_checks.values()):
            raise RuntimeError(f"M5.5 reset mismatch: {reset_metrics}")

        actual_joint = np.empty((count, 5), dtype=np.float32)
        actual_velocity = np.empty((count, 5), dtype=np.float32)
        actual_tcp = np.empty((count, 3), dtype=np.float32)
        actual_axis = np.empty((count, 3), dtype=np.float32)
        request = np.empty(count, dtype=bool)
        enabled = np.empty(count, dtype=bool)
        effective = np.empty(count, dtype=bool)
        affected = np.empty(count, dtype=np.int64)
        delta = np.empty((count, task.grid_shape[0] * task.grid_shape[1]), dtype=np.float32)
        sent_target = np.empty_like(trajectory["absolute_joint_target"])
        sent_request = np.empty_like(trajectory["spray_request"], dtype=bool)
        terminated = False
        for step in range(count):
            spray_value = 1.0 if bool(trajectory["spray_request"][step]) else -1.0
            action = torch.as_tensor(
                np.concatenate((trajectory["absolute_joint_target"][step], np.asarray([spray_value], dtype=np.float32)))[None],
                dtype=torch.float32,
                device=env.device,
            )
            result = env.step(action)
            sent_target[step] = action[0, :5].detach().cpu().numpy()
            sent_request[step] = bool(action[0, 5].item() > 0.0)
            sample = _capture(env)
            terminated = terminated or bool(result[2][0].item()) or bool(result[3][0].item())
            actual_joint[step] = sample["joint"]
            actual_velocity[step] = sample["velocity"]
            actual_tcp[step] = sample["tcp"]
            actual_axis[step] = sample["axis"]
            request[step] = sample["request"]
            enabled[step] = sample["enabled"]
            effective[step] = sample["effective"]
            affected[step] = sample["affected"]
            delta[step] = sample["delta"]
            if step % 50 == 0 or step + 1 == count:
                print(
                    f"[M5.5-STEP] step={step}/{count - 1} phase={trajectory['diagnostic_phase'][step]} "
                    f"request={request[step]} enabled={enabled[step]} effective={effective[step]}",
                    flush=True,
                )

        thickness_online = env.autonomous_paint_grid[0].detach().cpu().numpy().astype(np.float32)
        surface_positions = updater.cell_positions.detach().cpu().numpy().astype(np.float32)
        surface_normals = updater.cell_normals.detach().cpu().numpy().astype(np.float32)
        valid = env.autonomous_valid_mask.reshape(-1).detach().cpu().numpy().astype(bool)
        target = env.autonomous_target_mask.reshape(-1).detach().cpu().numpy().astype(bool)
        forbidden = env.autonomous_forbidden_mask.reshape(-1).detach().cpu().numpy().astype(bool)
        offline_result = recompute_thickness_exact(
            surface_positions=surface_positions,
            surface_normals=surface_normals,
            valid_cell_mask=valid,
            actual_spray_tcp_position=actual_tcp,
            actual_spray_axis=actual_axis,
            spray_enabled=enabled,
            initial_thickness=updater.initial_thickness.reshape(-1).detach().cpu().numpy(),
            step_dt=trajectory["step_dt"],
            deposition_metadata=CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(),
            device=env.device,
        )
        thickness_offline = offline_result.final_thickness[0].detach().cpu().numpy().reshape(task.grid_shape)
        source_metrics = trajectory_replay_metrics(
            source_joint=trajectory["actual_joint_state"],
            replay_joint=actual_joint,
            source_tcp=trajectory["actual_spray_tcp_position"],
            replay_tcp=actual_tcp,
            source_axis=trajectory["actual_spray_axis"],
            replay_axis=actual_axis,
            diagnostic_phase=trajectory["diagnostic_phase"],
            step_dt=trajectory["step_dt"],
            surface_normal=task.surface_normal,
            joint_names=contract.joint_order,
        )
        thickness_metrics = thickness_replay_metrics(
            source_thickness=LOADED_ARCHIVE.thickness_online,
            replay_thickness=thickness_online,
            cell_positions=surface_positions,
            grid_shape=task.grid_shape,
            valid_mask=valid,
            target_mask=target,
            hard_forbidden_mask=forbidden,
        )
        phase_metrics = phase_deposition_metrics(
            trajectory["diagnostic_phase"], delta, request, enabled, effective
        )
        exact_metrics = exact_recompute_metrics(
            thickness_online,
            thickness_offline,
            effective,
            offline_result.spray_effective.detach().cpu().numpy(),
        )
        checks = replay_gate_checks(source_metrics, thickness_metrics, exact_metrics, phase_metrics)
        spray_sequence_equality = {
            "spray_request": bool(np.array_equal(request, trajectory["spray_request"])),
            "spray_enabled": bool(np.array_equal(enabled, trajectory["spray_enabled"])),
            "spray_effective": bool(np.array_equal(effective, trajectory["spray_effective"])),
        }
        input_checks = input_array_equality(
            trajectory,
            {
                "absolute_joint_target": sent_target,
                "spray_request": sent_request,
                "timestamps": trajectory["timestamps"].copy(),
                "step_dt": trajectory["step_dt"].copy(),
                "diagnostic_phase": trajectory["diagnostic_phase"].copy(),
            },
        )
        checks.update(
            {
                "reset_joint_position": reset_checks["joint_position"],
                "reset_joint_velocity": reset_checks["joint_velocity"],
                "reset_tcp": reset_checks["tcp_position"],
                "no_termination": not terminated,
                **{f"input_{name}_identical": passed for name, passed in input_checks.items()},
                "request_count_260": int(np.count_nonzero(request)) == 260,
                "enabled_count_260": int(np.count_nonzero(enabled)) == 260,
                "effective_count_260": int(np.count_nonzero(effective)) == 260,
                "no_tail_spray": float(np.max(delta[~request])) == 0.0,
                **{
                    f"source_replay_{name}_equal": passed
                    for name, passed in spray_sequence_equality.items()
                },
            }
        )
        failed = [name for name, passed in checks.items() if not bool(passed)]
        validation = {
            "status": "PASS" if not failed else "FAIL",
            "checks": checks,
            "failed_checks": failed,
            "failure_classification": _classify_failures(failed),
        }
        np.savez_compressed(
            OUTPUT_DIRECTORY / "replay_rollout.npz",
            absolute_joint_target=trajectory["absolute_joint_target"],
            command_joint_target_sent=sent_target,
            actual_joint_state=actual_joint,
            actual_joint_velocity=actual_velocity,
            source_actual_joint_state=trajectory["actual_joint_state"],
            expected_tcp_position=trajectory["expected_tcp_position"],
            actual_spray_tcp_position=actual_tcp,
            source_actual_spray_tcp_position=trajectory["actual_spray_tcp_position"],
            expected_spray_axis=trajectory["expected_spray_axis"],
            actual_spray_axis=actual_axis,
            source_actual_spray_axis=trajectory["actual_spray_axis"],
            spray_request=request,
            spray_request_sent=sent_request,
            spray_enabled=enabled,
            spray_effective=effective,
            affected_cell_count=affected,
            delta_thickness_per_step=delta,
            step_dt=trajectory["step_dt"],
            timestamps=trajectory["timestamps"],
            diagnostic_phase=trajectory["diagnostic_phase"],
        )
        np.save(OUTPUT_DIRECTORY / "replay_thickness_online.npy", thickness_online)
        np.save(OUTPUT_DIRECTORY / "replay_thickness_offline_exact.npy", thickness_offline)
        metrics = {
            "archive_directory": str(ARCHIVE_DIRECTORY),
            "archive_hash": LOADED_ARCHIVE.archive_hash,
            "execution_replay_contract_hash": contract.contract_hash,
            "source_process": manifest.get("source_process", {}),
            "replay_process": _process_info(),
            "reset": reset_metrics,
            "input_array_equality": input_checks,
            "source_replay_spray_sequence_equality": spray_sequence_equality,
            "runtime_joint_limits": runtime_limits.tolist(),
            "runtime_actuator": {
                name: values.tolist() for name, values in actuator_readback.items()
            },
            "phase_deposition": phase_metrics,
            "online_offline_exact": exact_metrics,
            "request_count": int(np.count_nonzero(request)),
            "enabled_count": int(np.count_nonzero(enabled)),
            "effective_count": int(np.count_nonzero(effective)),
            "terminated_or_timeout": terminated,
        }
        _write_json("replay_metrics.json", metrics)
        _write_json("replay_validation.json", validation)
        _write_json("source_vs_replay_metrics.json", {"trajectory": source_metrics, "thickness": thickness_metrics})
        print(f"[M5.5] validation={validation['status']} output={OUTPUT_DIRECTORY} failed={failed}", flush=True)
        if failed:
            raise RuntimeError(f"M5.5 replay validation failed: {failed}")
        return validation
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
    files = [OUTPUT_DIRECTORY / "replay_stdout.txt", OUTPUT_DIRECTORY / "replay_stderr.txt"]
    after = set(_kit_log_root.glob("kit_*.log")) if _kit_log_root.is_dir() else set()
    kit_logs = sorted(after - _kit_logs_before, key=lambda path: path.stat().st_mtime)
    files.extend(kit_logs)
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
    _write_json("replay_error_scan.json", payload)
    return payload


if __name__ == "__main__":
    exit_code = 0
    scan = None
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(f"[M5.5-ERROR] type={type(exc).__name__} message={exc!r}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
    _stdout_tee.flush()
    _stderr_tee.flush()
    scan = _write_error_scan()
    if scan["status"] != "PASS":
        exit_code = 1
    validation_path = OUTPUT_DIRECTORY / "replay_validation.json"
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        validation.setdefault("checks", {})["error_scan"] = scan["status"] == "PASS"
        validation.setdefault("checks", {})["application_closed"] = True
        validation["failed_checks"] = [
            name for name, passed in validation["checks"].items() if not bool(passed)
        ]
        validation["status"] = "PASS" if not validation["failed_checks"] else "FAIL"
        validation["failure_classification"] = _classify_failures(validation["failed_checks"])
        _write_json("replay_validation.json", validation)
    metrics_path = OUTPUT_DIRECTORY / "replay_metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["application_closed"] = True
        metrics["error_scan_status"] = scan["status"]
        metrics["kit_logs"] = scan["kit_logs"]
        _write_json("replay_metrics.json", metrics)
    # Keep the tee installed while Kit closes so close-time diagnostics are
    # retained.  Successful process exit is the final close confirmation.
    simulation_app.close()
    _stdout_tee.flush()
    _stderr_tee.flush()
    _stdout_tee.close()
    _stderr_tee.close()
    if exit_code:
        raise SystemExit(exit_code)
