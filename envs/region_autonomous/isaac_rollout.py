from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from envs import surface_metadata
from envs.gantry_kinematics import (
    JOINT_LIMITS,
)
from envs.isaaclab3_compat import torch_view
from planning.archive_schema import ArchiveMetadata
from planning.boundary_signature import signature_from_global_grid
from planning.candidate_archive import (
    CandidateTrajectoryData,
    CandidateWriter,
    ThicknessDeltaData,
)
from planning.deposition_kernel import (
    compare_thickness,
    recompute_thickness_exact,
)
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DepositionModelConfig,
    require_matching_deposition_model_contracts,
)
from planning.region_schema import BoundaryType
from planning.trajectory_candidate import (
    CandidateKey,
    CandidateMetrics,
    TrajectoryCandidate,
)


@dataclass(frozen=True)
class RolloutCandidateSpec:
    region_id: str
    candidate_id: str
    rollout_id: str
    scan_direction: tuple[float, float] = (1.0, 0.0)
    generation_mode: str = "independent_rollout"
    direction: str = "forward"


@dataclass
class _PerEnvBuffer:
    raw_action: list[np.ndarray] = field(default_factory=list)
    absolute_joint_target: list[np.ndarray] = field(default_factory=list)
    actual_joint_state: list[np.ndarray] = field(default_factory=list)
    tcp_pose_base: list[np.ndarray] = field(default_factory=list)
    tcp_pose_region: list[np.ndarray] = field(default_factory=list)
    spray_state: list[bool] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    distance_to_surface: list[float] = field(default_factory=list)
    normal_error: list[float] = field(default_factory=list)
    joint_limit_margin: list[float] = field(default_factory=list)
    collision_state: list[bool] = field(default_factory=list)
    feasibility_state: list[bool] = field(default_factory=list)
    actual_spray_tcp_position: list[np.ndarray] = field(default_factory=list)
    actual_spray_axis: list[np.ndarray] = field(default_factory=list)
    spray_request: list[bool] = field(default_factory=list)
    spray_enabled: list[bool] = field(default_factory=list)
    spray_effective: list[bool] = field(default_factory=list)
    affected_cell_count: list[int] = field(default_factory=list)
    step_dt: list[float] = field(default_factory=list)


class IsaacCandidateRolloutRecorder:
    def __init__(
        self,
        env,
        *,
        writer: CandidateWriter,
        candidate_specs: list[RolloutCandidateSpec],
        metadata: ArchiveMetadata,
        deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
        sensor_name: str = "spray_gun_sensor",
    ) -> None:
        if len(candidate_specs) != env.num_envs:
            raise ValueError("candidate_specs must contain one entry per env_id")
        if not hasattr(env, "autonomous_paint_updater"):
            raise ValueError("IsaacPaintStateUpdater must be attached before the recorder")
        updater_cells = env.autonomous_paint_updater.surface_cells
        if writer.global_cells.binding_hash != updater_cells.binding_hash:
            raise ValueError(
                "candidate writer and Isaac paint updater use different "
                "global surface cell bindings"
            )
        if abs(float(metadata.control_dt) - float(env.step_dt)) > 1.0e-12:
            raise ValueError(
                f"archive control_dt={metadata.control_dt} does not match "
                f"environment step_dt={env.step_dt}"
            )
        self.writer = writer
        self.specs = candidate_specs
        self.metadata = metadata
        self.deposition_config = deposition_config
        require_matching_deposition_model_contracts(
            metadata.deposition_model_metadata,
            deposition_config.archive_metadata(),
        )
        self.sensor_name = sensor_name
        self.buffers = [_PerEnvBuffer() for _ in range(env.num_envs)]
        self.completed: list[tuple[int, CandidateKey, str]] = []
        self.completed_env_ids: set[int] = set()
        env.autonomous_rollout_recorder = self

    def capture_post_physics(self, env, raw_action: torch.Tensor) -> None:
        robot = env.scene["robot"]
        actual_joint = torch_view(
            robot.data.joint_pos,
            name="robot.data.joint_pos",
        )[:, :5]
        command_target = getattr(env, "command_joint_target", actual_joint)
        tcp = env.autonomous_actual_spray_tcp_position
        quat = env.autonomous_actual_spray_tcp_quat_wxyz
        direction = env.autonomous_actual_spray_axis
        tcp_region = _tcp_pose_in_region_frame(env, tcp, quat)
        normal = surface_metadata.surface_normal_at(env, tcp)
        normal_error = torch.acos(
            torch.clamp(torch.sum(direction * normal, dim=1), min=-1.0, max=1.0)
        )
        distance = surface_metadata.signed_distance_to_surface(env, tcp)
        lower = torch.tensor(
            [JOINT_LIMITS[name][0] for name in JOINT_LIMITS],
            device=env.device,
        )
        upper = torch.tensor(
            [JOINT_LIMITS[name][1] for name in JOINT_LIMITS],
            device=env.device,
        )
        margin = torch.minimum(
            actual_joint - lower.unsqueeze(0),
            upper.unsqueeze(0) - actual_joint,
        ).min(dim=1).values
        collision = (distance >= 0.0) & (distance < 0.02)
        action_valid = getattr(
            env,
            "autonomous_action_valid",
            torch.ones(env.num_envs, dtype=torch.bool, device=env.device),
        )
        feasible = (
            torch.isfinite(actual_joint).all(dim=1)
            & torch.isfinite(tcp).all(dim=1)
            & (margin >= 0.0)
            & (~collision)
            & action_valid
        )
        spray_request = env.spray_request
        spray_enabled = env.spray_enabled
        spray_effective = env.spray_effective
        affected_cell_count = env.autonomous_affected_cell_count
        step_dt = env.autonomous_deposition_control_dt
        timestamp = env.episode_length_buf.to(torch.float64) * float(env.step_dt)
        raw = raw_action.detach().cpu().numpy()
        for env_id, buffer in enumerate(self.buffers):
            if env_id in self.completed_env_ids:
                continue
            if not self.writer.should_archive(env_id):
                continue
            buffer.raw_action.append(raw[env_id].copy())
            buffer.absolute_joint_target.append(
                command_target[env_id].detach().cpu().numpy().copy()
            )
            buffer.actual_joint_state.append(
                actual_joint[env_id].detach().cpu().numpy().copy()
            )
            buffer.tcp_pose_base.append(
                torch.cat((tcp[env_id], quat[env_id])).detach().cpu().numpy()
            )
            buffer.tcp_pose_region.append(
                tcp_region[env_id].detach().cpu().numpy().copy()
            )
            buffer.spray_state.append(bool(spray_effective[env_id].item()))
            buffer.timestamps.append(float(timestamp[env_id].item()))
            buffer.distance_to_surface.append(float(distance[env_id].item()))
            buffer.normal_error.append(float(normal_error[env_id].item()))
            buffer.joint_limit_margin.append(float(margin[env_id].item()))
            buffer.collision_state.append(bool(collision[env_id].item()))
            buffer.feasibility_state.append(bool(feasible[env_id].item()))
            buffer.actual_spray_tcp_position.append(
                tcp[env_id].detach().cpu().numpy().copy()
            )
            buffer.actual_spray_axis.append(
                direction[env_id].detach().cpu().numpy().copy()
            )
            buffer.spray_request.append(bool(spray_request[env_id].item()))
            buffer.spray_enabled.append(bool(spray_enabled[env_id].item()))
            buffer.spray_effective.append(bool(spray_effective[env_id].item()))
            buffer.affected_cell_count.append(
                int(affected_cell_count[env_id].item())
            )
            buffer.step_dt.append(float(step_dt[env_id].item()))

    def finalize_env(
        self,
        env,
        env_id: int,
        *,
        success: bool,
        termination_reason: str,
    ) -> CandidateKey:
        spec = self.specs[env_id]
        key = CandidateKey(spec.region_id, spec.candidate_id)
        if env_id in self.completed_env_ids:
            return key
        if not self.writer.should_archive(env_id):
            self.completed.append((env_id, key, termination_reason))
            self.completed_env_ids.add(env_id)
            self.buffers[env_id] = _PerEnvBuffer()
            return key
        buffer = self.buffers[env_id]
        if not buffer.timestamps:
            raise ValueError(f"env {env_id} rollout buffer is empty")
        trajectory = _trajectory_from_buffer(buffer)
        final_grid = (
            env.autonomous_paint_grid[env_id].detach().cpu().numpy().copy()
        )
        initial_grid = (
            env.autonomous_paint_updater.initial_thickness.detach().cpu().numpy().copy()
        )
        original_grid = np.asarray(final_grid - initial_grid, dtype=np.float32)
        mapping = env.autonomous_paint_updater.local_to_global_surface_cell_id
        original = ThicknessDeltaData.from_local_dense(original_grid, mapping)
        exact = recompute_thickness_exact(
            surface_positions=env.autonomous_paint_updater.surface_cells.position_base,
            surface_normals=env.autonomous_paint_updater.surface_cells.normal_base,
            valid_cell_mask=env.autonomous_valid_mask.detach().cpu().numpy().reshape(-1),
            actual_spray_tcp_position=trajectory.actual_spray_tcp_position,
            actual_spray_axis=trajectory.actual_spray_axis,
            spray_enabled=trajectory.spray_enabled,
            initial_thickness=initial_grid.reshape(-1),
            step_dt=trajectory.step_dt,
            deposition_metadata=self.metadata.deposition_model_metadata,
            config=self.deposition_config,
        )
        offline_grid = (
            exact.final_thickness[0].detach().cpu().numpy().reshape(initial_grid.shape)
            - initial_grid
        )
        offline = ThicknessDeltaData.from_local_dense(offline_grid, mapping)
        comparison = compare_thickness(
            original,
            offline,
            env.autonomous_paint_updater.surface_cells,
        )
        target_mask = env.autonomous_target_mask.detach().cpu().numpy().astype(bool)
        forbidden_mask = (
            env.autonomous_forbidden_mask.detach().cpu().numpy().astype(bool)
        )
        neighbor_mask = (
            env.autonomous_neighbor_region_mask.detach().cpu().numpy().astype(bool)
        )
        target_deposition = float(original_grid[target_mask].sum())
        forbidden_deposition = float(original_grid[forbidden_mask].sum())
        cross_region_deposition = float(original_grid[neighbor_mask].sum())
        semantic_denominator = max(target_deposition, 1.0e-8)
        forbidden_count = max(int(forbidden_mask.sum()), 1)
        forbidden_affected_area_ratio = float(
            (
                original_grid[forbidden_mask]
                >= env.autonomous_paint_updater.config.forbidden_cell_threshold
            ).sum()
        ) / forbidden_count
        metrics = _candidate_metrics(
            original_grid,
            trajectory,
            env.autonomous_paint_updater.config,
            control_dt=self.metadata.control_dt,
        )
        candidate = TrajectoryCandidate(
            key=key,
            rollout_id=spec.rollout_id,
            entry_pose=trajectory.tcp_pose_region[0],
            exit_pose=trajectory.tcp_pose_region[-1],
            selected_scan_direction=np.asarray(spec.scan_direction),
            task_space_path=trajectory.tcp_pose_region,
            joint_space_path=trajectory.actual_joint_state,
            spray_state_sequence=trajectory.spray_state,
            thickness_delta=original_grid,
            intrinsic_cost=trajectory.timestamps[-1]
            + 10.0 * metrics.underpaint
            + 20.0 * metrics.overpaint,
            metrics=metrics,
            generation_mode=spec.generation_mode,
            metadata={
                "direction": spec.direction,
                "env_id": env_id,
                "mesh_hash": self.writer.global_cells.mesh_hash,
                "surface_binding_hash": self.writer.global_cells.binding_hash,
            },
        )
        boundary_ids = _outer_boundary_global_ids(mapping)
        signature = signature_from_global_grid(
            boundary_id=f"{spec.region_id}_outer",
            boundary_type=BoundaryType.OUTER,
            region_id=spec.region_id,
            neighbor_region_id=None,
            cell_ids=boundary_ids,
            thickness_delta=original_grid,
            target=env.autonomous_paint_updater.config.target,
            h_min=env.autonomous_paint_updater.config.h_min,
            h_max=env.autonomous_paint_updater.config.h_max,
        )
        valid = bool(
            success
            and all(buffer.feasibility_state)
            and not any(buffer.collision_state)
        )
        self.writer.write(
            candidate,
            trajectory,
            original,
            (signature,),
            validation={
                "valid": valid,
                "status": "PASS" if valid else "FAIL",
                "success": bool(success),
                "termination_reason": termination_reason,
                "collision_free": not any(buffer.collision_state),
                "all_steps_feasible": all(buffer.feasibility_state),
                "forbidden_cell_threshold": (
                    env.autonomous_paint_updater.config.forbidden_cell_threshold
                ),
                "forbidden_affected_area_ratio": (
                    forbidden_affected_area_ratio
                ),
                "forbidden_deposition_ratio": (
                    forbidden_deposition / semantic_denominator
                ),
                "cross_region_deposition": cross_region_deposition,
                "cross_region_deposition_ratio": (
                    cross_region_deposition / semantic_denominator
                ),
                "original_vs_offline": comparison.__dict__,
            },
            offline_recomputed_thickness=offline,
        )
        self.completed.append((env_id, candidate.key, termination_reason))
        self.completed_env_ids.add(env_id)
        self.buffers[env_id] = _PerEnvBuffer()
        return candidate.key


def _trajectory_from_buffer(buffer: _PerEnvBuffer) -> CandidateTrajectoryData:
    return CandidateTrajectoryData(
        raw_action=np.asarray(buffer.raw_action),
        absolute_joint_target=np.asarray(buffer.absolute_joint_target),
        actual_joint_state=np.asarray(buffer.actual_joint_state),
        tcp_pose_base=np.asarray(buffer.tcp_pose_base),
        tcp_pose_region=np.asarray(buffer.tcp_pose_region),
        spray_state=np.asarray(buffer.spray_state),
        timestamps=np.asarray(buffer.timestamps),
        distance_to_surface=np.asarray(buffer.distance_to_surface),
        normal_error=np.asarray(buffer.normal_error),
        joint_limit_margin=np.asarray(buffer.joint_limit_margin),
        collision_state=np.asarray(buffer.collision_state),
        feasibility_state=np.asarray(buffer.feasibility_state),
        actual_spray_tcp_position=np.asarray(buffer.actual_spray_tcp_position),
        actual_spray_axis=np.asarray(buffer.actual_spray_axis),
        spray_request=np.asarray(buffer.spray_request),
        spray_enabled=np.asarray(buffer.spray_enabled),
        spray_effective=np.asarray(buffer.spray_effective),
        affected_cell_count=np.asarray(buffer.affected_cell_count),
        step_dt=np.asarray(buffer.step_dt),
    )


def _candidate_metrics(
    grid: np.ndarray,
    trajectory: CandidateTrajectoryData,
    config,
    *,
    control_dt: float,
) -> CandidateMetrics:
    edge = np.zeros_like(grid, dtype=bool)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    core = ~edge
    values = grid[core]
    coverage = float(np.mean(values >= config.h_min))
    underpaint = float(np.mean(values < config.h_min))
    overpaint = float(np.mean(values > config.h_max))
    uniformity = float(1.0 / (1.0 + np.std(values)))
    path_length = float(
        np.linalg.norm(
            np.diff(trajectory.tcp_pose_base[:, :3], axis=0),
            axis=1,
        ).sum()
    )
    total_time = float(trajectory.timestamps[-1] - trajectory.timestamps[0])
    safety_score = float(
        np.mean(trajectory.feasibility_state)
        * (1.0 - np.mean(trajectory.collision_state))
    )
    return CandidateMetrics(
        coverage=coverage,
        underpaint=underpaint,
        overpaint=overpaint,
        uniformity=uniformity,
        path_length=path_length,
        spray_time=float(np.sum(trajectory.spray_state) * control_dt),
        total_time=total_time,
        safety_score=safety_score,
        failure_probability=0.0 if safety_score >= 1.0 else 1.0 - safety_score,
    )


def _outer_boundary_global_ids(mapping: np.ndarray) -> np.ndarray:
    mask = np.zeros(mapping.shape, dtype=bool)
    mask[[0, -1], :] = True
    mask[:, [0, -1]] = True
    return mapping[mask & (mapping >= 0)]


def _tcp_pose_in_region_frame(
    env,
    tcp: torch.Tensor,
    quat_wxyz: torch.Tensor,
) -> torch.Tensor:
    center = surface_metadata.surface_center(env)
    u_axis, v_axis = surface_metadata.surface_frame(env)
    normal = surface_metadata.surface_normal(env)
    rotation_base_region = torch.stack((u_axis, v_axis, normal), dim=1)
    relative = tcp - center.unsqueeze(0)
    position_region = relative @ rotation_base_region
    rotation_base_tool = _quat_to_matrix(quat_wxyz)
    rotation_region_tool = (
        rotation_base_region.transpose(0, 1).unsqueeze(0) @ rotation_base_tool
    )
    quat_region = _matrix_to_quat(rotation_region_tool)
    return torch.cat((position_region, quat_region), dim=1)


def _quat_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    q = quaternion / (
        torch.linalg.norm(quaternion, dim=1, keepdim=True) + 1.0e-8
    )
    w, x, y, z = q.unbind(dim=1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=1,
    ).reshape(-1, 3, 3)


def _matrix_to_quat(matrix: torch.Tensor) -> torch.Tensor:
    m00 = matrix[:, 0, 0]
    m11 = matrix[:, 1, 1]
    m22 = matrix[:, 2, 2]
    w = torch.sqrt(torch.clamp(1.0 + m00 + m11 + m22, min=1.0e-8)) / 2
    x = (matrix[:, 2, 1] - matrix[:, 1, 2]) / (4 * w)
    y = (matrix[:, 0, 2] - matrix[:, 2, 0]) / (4 * w)
    z = (matrix[:, 1, 0] - matrix[:, 0, 1]) / (4 * w)
    quat = torch.stack((w, x, y, z), dim=1)
    return quat / (torch.linalg.norm(quat, dim=1, keepdim=True) + 1.0e-8)
