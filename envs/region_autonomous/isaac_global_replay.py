from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from envs import surface_metadata
from envs.env_cfg import PaintingSceneCfg, build_dynamic_board_constants
from envs.gantry_kinematics import (
    JOINT_LIMITS,
    joint_positions_to_spray_tcp_pose,
    quat_rotate,
)
from envs.tool_frames import SPRAY_AXIS_TCP
from envs.region_autonomous.isaac_env import (
    AbsoluteReplayIsaacEnvCfg,
    RegionAutonomousIsaacEnv,
)
from envs.region_autonomous.isaac_paint_state import (
    AutonomousIsaacPaintConfig,
    IsaacPaintStateUpdater,
)
from envs.region_autonomous.isaac_rollout import _tcp_pose_in_region_frame
from planning.archive_schema import write_json_atomic, write_npz_atomic
from planning.candidate_archive import CandidateTrajectoryData, ThicknessDeltaData
from planning.deposition_kernel import (
    DepositionKernelConfig,
    ThicknessErrorMetrics,
    compare_thickness,
    recompute_thickness_from_trajectory,
    sparse_to_global_dense,
)
from planning.global_plan_archive import LoadedGlobalPlan
from planning.surface_cells import GlobalSurfaceCellTable


@dataclass(frozen=True)
class IsaacGlobalReplayResult:
    step_count: int
    joint_rmse: float
    joint_max_abs_error: float
    tcp_position_rmse_m: float
    tcp_position_max_error_m: float
    tcp_direction_rmse_deg: float
    min_joint_limit_margin: float
    collision_steps: int
    infeasible_steps: int
    spray_command_steps: int
    spray_effective_steps: int
    spray_sync_error_steps: int
    original_vs_isaac: ThicknessErrorMetrics
    offline_vs_isaac: ThicknessErrorMetrics


def replay_global_plan_in_isaac(
    loaded: LoadedGlobalPlan,
    *,
    plan_directory: str | Path,
    candidate_cells: GlobalSurfaceCellTable,
    block_reference: str | None = None,
    settle_steps: int = 20,
    device: str | None = None,
) -> IsaacGlobalReplayResult:
    loaded.metadata.require_physical_replay()
    block = block_reference or loaded.part_reference
    config = _paint_config(loaded.process_config or {})
    step_count = loaded.trajectory.trajectory.step_count
    env_cfg = AbsoluteReplayIsaacEnvCfg()
    if block:
        env_cfg.scene = PaintingSceneCfg.build_dynamic(
            block_name=block,
            num_envs=1,
        )
    env_cfg.scene.num_envs = 1
    if device:
        env_cfg.sim.device = device
    env_cfg.episode_length_s = max(
        10.0,
        (step_count + settle_steps + 10) * loaded.metadata.control_dt,
    )
    env = RegionAutonomousIsaacEnv(cfg=env_cfg)
    try:
        if block:
            env.board_constants = build_dynamic_board_constants(block)
        updater = IsaacPaintStateUpdater(
            env,
            mesh_hash=loaded.mesh_hash or candidate_cells.mesh_hash,
            config=config,
        )
        _validate_surface_binding(loaded, candidate_cells, updater.surface_cells)
        env.reset()
        _set_home(env, loaded.home_joint_position)
        _set_base_thickness(env, loaded.base_thickness, candidate_cells)
        home_action = torch.tensor(
            [*loaded.home_joint_position.tolist(), -1.0],
            dtype=torch.float32,
            device=env.device,
        ).unsqueeze(0)
        for _ in range(max(0, settle_steps)):
            env.step(home_action)

        trajectory = loaded.trajectory.trajectory
        spray_command = _forced_spray_sequence(loaded)
        buffers = _ReplayBuffers()
        for index in range(step_count):
            action = torch.tensor(
                [
                    *trajectory.absolute_joint_target[index].tolist(),
                    1.0 if spray_command[index] else -1.0,
                ],
                dtype=torch.float32,
                device=env.device,
            ).unsqueeze(0)
            env.step(action)
            buffers.capture(
                env,
                command_joint_target=trajectory.absolute_joint_target[index],
                spray_command=bool(spray_command[index]),
                timestamp=(index + 1) * loaded.metadata.control_dt,
            )

        replayed_trajectory = buffers.to_trajectory()
        isaac_thickness = ThicknessDeltaData.from_local_dense(
            env.autonomous_paint_grid[0].detach().cpu().numpy(),
            updater.local_to_global_surface_cell_id,
        )
        offline_delta = recompute_thickness_from_trajectory(
            replayed_trajectory,
            updater.surface_cells,
            _deposition_config(config, loaded.metadata.control_dt),
            local_to_global_surface_cell_id=updater.local_to_global_surface_cell_id,
        )
        offline_final = _add_base_thickness(
            offline_delta,
            loaded.base_thickness,
            updater.surface_cells,
        )
        original_final = _dense_to_thickness(
            loaded.predicted_thickness,
            updater.surface_cells,
            updater.local_to_global_surface_cell_id,
        )
        original_vs_isaac = compare_thickness(
            original_final,
            isaac_thickness,
            updater.surface_cells,
        )
        offline_vs_isaac = compare_thickness(
            offline_final,
            isaac_thickness,
            updater.surface_cells,
        )
        result = buffers.result(
            reference_tcp_pose=trajectory.tcp_pose_base,
            original_vs_isaac=original_vs_isaac,
            offline_vs_isaac=offline_vs_isaac,
        )
        _write_replay_outputs(
            Path(plan_directory),
            loaded,
            replayed_trajectory,
            isaac_thickness,
            updater.surface_cells,
            result,
        )
        return result
    finally:
        env.close()


@dataclass
class _ReplayBuffers:
    command_target: list[np.ndarray] = None
    actual_joint: list[np.ndarray] = None
    tcp_base: list[np.ndarray] = None
    tcp_region: list[np.ndarray] = None
    spray_command: list[bool] = None
    spray_effective: list[bool] = None
    timestamp: list[float] = None
    distance: list[float] = None
    normal_error: list[float] = None
    joint_margin: list[float] = None
    collision: list[bool] = None
    feasible: list[bool] = None

    def __post_init__(self) -> None:
        for name in (
            "command_target",
            "actual_joint",
            "tcp_base",
            "tcp_region",
            "spray_command",
            "spray_effective",
            "timestamp",
            "distance",
            "normal_error",
            "joint_margin",
            "collision",
            "feasible",
        ):
            if getattr(self, name) is None:
                setattr(self, name, [])

    def capture(
        self,
        env,
        *,
        command_joint_target: np.ndarray,
        spray_command: bool,
        timestamp: float,
    ) -> None:
        robot = env.scene["robot"]
        joint = robot.data.joint_pos[0, :5]
        tcp, quat = joint_positions_to_spray_tcp_pose(
            robot.data.joint_pos[:, :5],
        )
        tcp_region = _tcp_pose_in_region_frame(env, tcp, quat)
        direction = quat_rotate(quat, SPRAY_AXIS_TCP)
        direction = direction / (
            torch.linalg.norm(direction, dim=1, keepdim=True) + 1.0e-8
        )
        normal = surface_metadata.surface_normal_at(env, tcp)
        normal_error = torch.acos(
            torch.clamp(torch.sum(direction * normal, dim=1), -1.0, 1.0)
        )[0]
        distance = surface_metadata.signed_distance_to_surface(env, tcp)[0]
        lower = torch.tensor(
            [JOINT_LIMITS[name][0] for name in JOINT_LIMITS],
            dtype=joint.dtype,
            device=joint.device,
        )
        upper = torch.tensor(
            [JOINT_LIMITS[name][1] for name in JOINT_LIMITS],
            dtype=joint.dtype,
            device=joint.device,
        )
        margin = torch.minimum(joint - lower, upper - joint).min()
        collision = bool((distance >= 0.0) & (distance < 0.02))
        feasible = bool(
            torch.isfinite(joint).all()
            and torch.isfinite(tcp[0]).all()
            and margin >= 0.0
            and not collision
            and bool(env.autonomous_action_valid[0].item())
        )
        effective = bool(env.spray_effective_trigger[0].item())
        self.command_target.append(
            np.asarray(command_joint_target, dtype=np.float64).copy()
        )
        self.actual_joint.append(joint.detach().cpu().numpy().copy())
        self.tcp_base.append(
            torch.cat((tcp[0], quat[0])).detach().cpu().numpy()
        )
        self.tcp_region.append(
            tcp_region[0].detach().cpu().numpy().copy()
        )
        self.spray_command.append(spray_command)
        self.spray_effective.append(effective)
        self.timestamp.append(timestamp)
        self.distance.append(float(distance.item()))
        self.normal_error.append(float(normal_error.item()))
        self.joint_margin.append(float(margin.item()))
        self.collision.append(collision)
        self.feasible.append(feasible)

    def to_trajectory(self) -> CandidateTrajectoryData:
        command = np.asarray(self.command_target)
        effective = np.asarray(self.spray_effective, dtype=bool)
        raw_action = np.column_stack(
            (command, np.where(effective, 1.0, -1.0))
        )
        return CandidateTrajectoryData(
            raw_action=raw_action,
            absolute_joint_target=command,
            actual_joint_state=np.asarray(self.actual_joint),
            tcp_pose_base=np.asarray(self.tcp_base),
            tcp_pose_region=np.asarray(self.tcp_region),
            spray_state=effective,
            timestamps=np.asarray(self.timestamp),
            distance_to_surface=np.asarray(self.distance),
            normal_error=np.asarray(self.normal_error),
            joint_limit_margin=np.asarray(self.joint_margin),
            collision_state=np.asarray(self.collision),
            feasibility_state=np.asarray(self.feasible),
        )

    def result(
        self,
        *,
        reference_tcp_pose: np.ndarray,
        original_vs_isaac: ThicknessErrorMetrics,
        offline_vs_isaac: ThicknessErrorMetrics,
    ) -> IsaacGlobalReplayResult:
        command = np.asarray(self.command_target)
        actual = np.asarray(self.actual_joint)
        error = actual - command
        replay_tcp_pose = np.asarray(self.tcp_base)
        reference_tcp_pose = np.asarray(reference_tcp_pose, dtype=np.float64)
        if reference_tcp_pose.shape != replay_tcp_pose.shape:
            raise ValueError("reference and replay spray_tcp trajectories must match")
        tcp_position_error = np.linalg.norm(
            replay_tcp_pose[:, :3] - reference_tcp_pose[:, :3], axis=1
        )
        replay_axis = _spray_axis_from_pose(replay_tcp_pose)
        reference_axis = _spray_axis_from_pose(reference_tcp_pose)
        tcp_direction_error_deg = np.degrees(
            np.arccos(
                np.clip(np.sum(replay_axis * reference_axis, axis=1), -1.0, 1.0)
            )
        )
        command_spray = np.asarray(self.spray_command, dtype=bool)
        effective_spray = np.asarray(self.spray_effective, dtype=bool)
        return IsaacGlobalReplayResult(
            step_count=len(command),
            joint_rmse=float(np.sqrt(np.mean(error**2))),
            joint_max_abs_error=float(np.max(np.abs(error))),
            tcp_position_rmse_m=float(
                np.sqrt(np.mean(tcp_position_error**2))
            ),
            tcp_position_max_error_m=float(np.max(tcp_position_error)),
            tcp_direction_rmse_deg=float(
                np.sqrt(np.mean(tcp_direction_error_deg**2))
            ),
            min_joint_limit_margin=float(np.min(self.joint_margin)),
            collision_steps=int(np.sum(self.collision)),
            infeasible_steps=int(np.sum(~np.asarray(self.feasible, dtype=bool))),
            spray_command_steps=int(np.sum(command_spray)),
            spray_effective_steps=int(np.sum(effective_spray)),
            spray_sync_error_steps=int(np.sum(command_spray != effective_spray)),
            original_vs_isaac=original_vs_isaac,
            offline_vs_isaac=offline_vs_isaac,
        )


def _spray_axis_from_pose(tcp_pose: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(tcp_pose, dtype=np.float64)[:, 3:7]
    quaternion = quaternion / np.maximum(
        np.linalg.norm(quaternion, axis=1, keepdims=True), 1.0e-12
    )
    w, x, y, z = quaternion.T
    axis = np.column_stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        )
    )
    return axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1.0e-12)


def _paint_config(process_config: dict[str, object]) -> AutonomousIsaacPaintConfig:
    fields = AutonomousIsaacPaintConfig.__dataclass_fields__
    values = {
        name: process_config[name]
        for name in fields
        if name in process_config
    }
    return AutonomousIsaacPaintConfig(**values)


def _deposition_config(
    config: AutonomousIsaacPaintConfig,
    control_dt: float,
) -> DepositionKernelConfig:
    return DepositionKernelConfig(
        deposit_rate_per_second=config.deposit_rate_per_step / control_dt,
        cone_half_angle_deg=config.cone_half_angle_deg,
        target_standoff=config.target_standoff,
        min_standoff=config.min_standoff,
        max_standoff=config.max_standoff,
        min_alignment_cos=config.min_alignment_cos,
        gaussian_sigma_factor=config.gaussian_sigma_factor,
    )


def _validate_surface_binding(
    loaded: LoadedGlobalPlan,
    candidate_cells: GlobalSurfaceCellTable,
    replay_cells: GlobalSurfaceCellTable,
) -> None:
    if loaded.global_surface_binding_hash and (
        candidate_cells.binding_hash != loaded.global_surface_binding_hash
    ):
        raise ValueError("global plan and candidate archive surface binding mismatch")
    if candidate_cells.binding_hash != replay_cells.binding_hash:
        raise ValueError(
            "Isaac workpiece/global surface cells do not match the archived plan"
        )


def _set_home(env, home: np.ndarray) -> None:
    joint = torch.tensor(
        home,
        dtype=torch.float32,
        device=env.device,
    ).unsqueeze(0)
    env.scene["robot"].write_joint_state_to_sim(
        joint,
        torch.zeros_like(joint),
        env_ids=torch.tensor([0], dtype=torch.long, device=env.device),
    )


def _set_base_thickness(
    env,
    base: np.ndarray,
    cells: GlobalSurfaceCellTable,
) -> None:
    dense_index = cells.dense_index()
    mapping = env.autonomous_paint_updater.local_to_global_surface_cell_id
    local = np.zeros(mapping.shape, dtype=np.float32)
    for index in zip(*np.nonzero(mapping >= 0)):
        local[index] = float(base[dense_index[int(mapping[index])]])
    env.autonomous_paint_grid[0] = torch.as_tensor(
        local,
        dtype=torch.float32,
        device=env.device,
    )


def _forced_spray_sequence(loaded: LoadedGlobalPlan) -> np.ndarray:
    spray = loaded.trajectory.trajectory.spray_state.copy()
    offsets = loaded.trajectory.block_offsets
    for index, kind in enumerate(loaded.trajectory.block_kind):
        if str(kind) == "transition":
            spray[int(offsets[index]) : int(offsets[index + 1])] = False
    return spray


def _dense_to_thickness(
    dense: np.ndarray,
    cells: GlobalSurfaceCellTable,
    mapping: np.ndarray,
) -> ThicknessDeltaData:
    local = np.zeros(mapping.shape, dtype=np.float64)
    dense_index = cells.dense_index()
    for index in zip(*np.nonzero(mapping >= 0)):
        local[index] = dense[dense_index[int(mapping[index])]]
    return ThicknessDeltaData.from_local_dense(local, mapping)


def _add_base_thickness(
    delta: ThicknessDeltaData,
    base: np.ndarray,
    cells: GlobalSurfaceCellTable,
) -> ThicknessDeltaData:
    final = np.asarray(base, dtype=np.float64).copy()
    final += sparse_to_global_dense(delta, cells)
    return _dense_to_thickness(
        final,
        cells,
        delta.local_to_global_surface_cell_id,
    )


def _write_replay_outputs(
    directory: Path,
    loaded: LoadedGlobalPlan,
    trajectory: CandidateTrajectoryData,
    thickness: ThicknessDeltaData,
    cells: GlobalSurfaceCellTable,
    result: IsaacGlobalReplayResult,
) -> None:
    write_npz_atomic(
        directory / "isaac_replayed_trajectory.npz",
        **loaded.metadata.to_npz_fields(),
        raw_action=trajectory.raw_action,
        command_joint_target=trajectory.absolute_joint_target,
        absolute_joint_target=trajectory.absolute_joint_target,
        actual_joint_state=trajectory.actual_joint_state,
        actual_tcp_pose_base=trajectory.tcp_pose_base,
        actual_tcp_pose_region=trajectory.tcp_pose_region,
        tcp_pose_base=trajectory.tcp_pose_base,
        tcp_pose_region=trajectory.tcp_pose_region,
        spray_state=trajectory.spray_state,
        timestamps=trajectory.timestamps,
        distance_to_surface=trajectory.distance_to_surface,
        normal_error=trajectory.normal_error,
        joint_limit_margin=trajectory.joint_limit_margin,
        collision_state=trajectory.collision_state,
        feasibility_state=trajectory.feasibility_state,
    )
    write_npz_atomic(
        directory / "isaac_replayed_thickness.npz",
        **loaded.metadata.to_npz_fields(),
        global_surface_cell_id=thickness.global_surface_cell_id,
        global_thickness=thickness.global_delta_thickness,
        local_dense_region_grid=thickness.local_dense_region_grid,
        local_to_global_surface_cell_id=thickness.local_to_global_surface_cell_id,
        mesh_hash=np.asarray(cells.mesh_hash),
        global_surface_binding_hash=np.asarray(cells.binding_hash),
        subdivision_config_hash=np.asarray(cells.subdivision_config_hash),
        surface_cell_coordinate_frame=np.asarray(cells.coordinate_frame),
        surface_cell_schema_version=np.asarray(cells.schema_version, dtype=np.int32),
    )
    payload = asdict(result)
    payload["original_vs_isaac"] = asdict(result.original_vs_isaac)
    payload["offline_vs_isaac"] = asdict(result.offline_vs_isaac)
    write_json_atomic(
        directory / "isaac_replay_metrics.json",
        {
            **loaded.metadata.to_dict(),
            "artifact_type": "isaac_global_plan_replay_metrics",
            "plan_id": loaded.plan_id,
            "metrics": payload,
        },
    )
