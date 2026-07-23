from __future__ import annotations

from dataclasses import dataclass

import torch

from envs.gantry_kinematics import (
    joint_positions_to_spray_tcp_pose,
    joint_positions_to_spray_tcp_position,
    quat_rotate,
)
from envs.tool_frames import SPRAY_AXIS_TCP
from envs.region_autonomous.action_adapter import ActionState, JointDeltaAdapter, RegionActionContext
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.observations import RegionObservationInput, build_region_observation
from envs.region_autonomous.paint_state import apply_thickness_delta
from envs.region_autonomous.rewards import autonomous_step_reward
from envs.region_autonomous.specs import RegionAutonomousConfig
from envs.region_autonomous.terminations import AutonomousTermination, evaluate_autonomous_termination


@dataclass(frozen=True)
class SmokeStep:
    observation: dict[str, torch.Tensor]
    reward: torch.Tensor
    termination: AutonomousTermination


class RegionAutonomousSmokeEnv:
    """Deterministic CPU smoke harness for the autonomous contract.

    This is deliberately not a replacement for Isaac physics. It verifies the
    observation/action/state-update/termination loop before the manager-based
    Isaac bridge is enabled.
    """

    def __init__(
        self,
        config: RegionAutonomousConfig = RegionAutonomousConfig(),
        task: RectangularRegionTaskSpec = RectangularRegionTaskSpec(),
    ) -> None:
        self.config = config
        self.task = task
        self.adapter = JointDeltaAdapter(config.joint_delta_scale_rad)
        rows = torch.arange(config.grid_height, dtype=torch.float32)
        cols = torch.arange(config.grid_width, dtype=torch.float32)
        self.grid_rows, self.grid_cols = torch.meshgrid(rows, cols, indexing="ij")
        edge_distance = torch.minimum(
            torch.minimum(self.grid_rows, config.grid_height - 1 - self.grid_rows),
            torch.minimum(self.grid_cols, config.grid_width - 1 - self.grid_cols),
        )
        self.boundary_distance = edge_distance / torch.clamp(edge_distance.max(), min=1.0)
        self.target_mask = torch.ones((config.grid_height, config.grid_width), dtype=torch.bool)
        self.core_mask = edge_distance >= 1.0
        self.forbidden_mask = torch.zeros_like(self.target_mask)
        self.neighbor_region_mask = torch.zeros_like(self.target_mask)
        self.artificial_seam_mask = torch.zeros_like(self.target_mask)
        self.reachability = torch.ones_like(self.boundary_distance)
        self.context = RegionActionContext(
            joint_lower=task.joint_lower,
            joint_upper=task.joint_upper,
            frame_origin=torch.tensor(task.surface_center),
            frame_u=torch.tensor(task.surface_u),
            frame_v=torch.tensor(task.surface_v),
            frame_normal=torch.tensor(task.surface_normal),
            standoff_m=task.standoff_m,
        )
        self.reset()

    def reset(self) -> dict[str, torch.Tensor]:
        self.joint_position = self.task.entry_joints().clone()
        self.thickness = torch.zeros_like(self.boundary_distance)
        self.previous_action = torch.zeros(6)
        self.spray_on = False
        self.step_count = 0
        self.success_streak = 0
        self.previous_exit_distance = self._minimum_exit_distance()
        return self.observation()

    def _tcp_world(self) -> torch.Tensor:
        return joint_positions_to_spray_tcp_position(
            self.joint_position.reshape(1, 5)
        ).reshape(-1)

    def _tcp_local(self) -> torch.Tensor:
        relative = self._tcp_world() - self.context.frame_origin
        return torch.stack(
            (
                torch.dot(relative, self.context.frame_u),
                torch.dot(relative, self.context.frame_v),
                -torch.dot(relative, self.context.frame_normal),
            )
        )

    def _exit_descriptors(self) -> torch.Tensor:
        nozzle = self.task.spray_tcp_from_surface(self.task.allowed_exit_surfaces)
        relative = nozzle - self.context.frame_origin
        u = relative @ self.context.frame_u
        v = relative @ self.context.frame_v
        d = -(relative @ self.context.frame_normal)
        return torch.stack((u, v, d, torch.zeros_like(u), torch.zeros_like(u)), dim=1)

    def _minimum_exit_distance(self) -> float:
        return float(torch.min(torch.linalg.vector_norm(self._exit_descriptors()[:, :3] - self._tcp_local(), dim=1)).item())

    def observation(self) -> dict[str, torch.Tensor]:
        orientation_error = self.joint_position[3:5] - self.task.entry_joints()[3:5]
        return build_region_observation(
            RegionObservationInput(
                target_mask=self.target_mask,
                forbidden_mask=self.forbidden_mask,
                thickness=self.thickness,
                boundary_distance=self.boundary_distance,
                reachability=self.reachability,
                joint_position=self.joint_position,
                joint_lower=self.context.joint_lower,
                joint_upper=self.context.joint_upper,
                tcp_local=self._tcp_local(),
                orientation_error=orientation_error,
                scan_direction=torch.tensor([1.0, 0.0]),
                exit_local=self._exit_descriptors(),
                exit_mask=torch.ones(2, dtype=torch.bool),
                previous_action=self.previous_action,
                spray_on=torch.tensor([self.spray_on]),
                remaining_fraction=torch.tensor(
                    [max(0.0, 1.0 - self.step_count / self.config.episode_length_steps)]
                ),
            ),
            target_film=self.config.target_film,
            minimum_film=self.config.minimum_film,
            maximum_film=self.config.maximum_film,
        )

    def _deposit_delta(self) -> torch.Tensor:
        if not self.spray_on:
            return torch.zeros_like(self.thickness)
        local = self._tcp_local()
        u_fraction = (local[0] + self.task.half_extent_u) / (2.0 * self.task.half_extent_u)
        v_fraction = (local[1] + self.task.half_extent_v) / (2.0 * self.task.half_extent_v)
        col = u_fraction * (self.config.grid_width - 1)
        row = v_fraction * (self.config.grid_height - 1)
        standoff_quality = torch.exp(-0.5 * ((local[2] - self.task.standoff_m) / 0.08) ** 2)
        orientation_quality = torch.exp(-0.5 * torch.sum((self.joint_position[3:5] - self.task.entry_joints()[3:5]) ** 2) / 0.08**2)
        gaussian = torch.exp(-0.5 * (((self.grid_rows - row) / 0.9) ** 2 + ((self.grid_cols - col) / 0.9) ** 2))
        return 0.055 * standoff_quality * orientation_quality * gaussian

    def step(self, action: torch.Tensor) -> SmokeStep:
        action = action.to(dtype=torch.float32).reshape(6)
        state = ActionState(self.joint_position, self._tcp_world(), self.spray_on)
        command = self.adapter.adapt(action, state, self.context)
        self.joint_position = command.joint_target
        self.spray_on = bool(command.spray_command.item() > 0.0)
        transition = apply_thickness_delta(
            self.thickness,
            self._deposit_delta(),
            self.target_mask,
            self.forbidden_mask,
            target_film=self.config.target_film,
            maximum_film=self.config.maximum_film,
            neighbor_region_mask=self.neighbor_region_mask,
            forbidden_cell_threshold=self.config.forbidden_cell_threshold,
        )
        self.thickness = transition.after
        self.step_count += 1
        target_count = max(int(self.core_mask.sum().item()), 1)
        coverage = float(((self.thickness >= self.config.minimum_film) & self.core_mask).sum().item()) / target_count
        underpaint = float(((self.thickness < self.config.minimum_film) & self.core_mask).sum().item()) / target_count
        qualified = coverage >= self.config.core_coverage_threshold and underpaint <= self.config.core_underpaint_limit
        current_exit_distance = self._minimum_exit_distance()
        exit_progress = self.previous_exit_distance - current_exit_distance
        _, tcp_quat = joint_positions_to_spray_tcp_pose(
            self.joint_position.reshape(1, 5)
        )
        spray_axis = quat_rotate(tcp_quat, SPRAY_AXIS_TCP).reshape(-1)
        allowed_exit_axes = torch.tensor(self.task.surface_normal).reshape(1, 3).repeat(2, 1)
        termination = evaluate_autonomous_termination(
            self.thickness,
            self.core_mask,
            self.forbidden_mask,
            self._tcp_local(),
            self._exit_descriptors(),
            spray_on=self.spray_on,
            step=self.step_count,
            episode_length_steps=self.config.episode_length_steps,
            minimum_film=self.config.minimum_film,
            maximum_film=self.config.maximum_film,
            core_coverage_threshold=self.config.core_coverage_threshold,
            core_underpaint_limit=self.config.core_underpaint_limit,
            overpaint_limit=self.config.overpaint_limit,
            forbidden_cell_threshold=self.config.forbidden_cell_threshold,
            forbidden_affected_area_limit=self.config.forbidden_affected_area_limit,
            forbidden_deposition_ratio_limit=(
                self.config.forbidden_deposition_ratio_limit
            ),
            exit_tolerance_m=self.config.exit_tolerance_m,
            target_mask=self.target_mask,
            spray_axis=spray_axis,
            allowed_exit_axes=allowed_exit_axes,
            exit_direction_tolerance_deg=self.config.exit_direction_tolerance_deg,
            joint_limit_violation=not command.valid,
        )
        if termination.success:
            self.success_streak += 1
            if self.success_streak < self.config.exit_consecutive_steps:
                termination = AutonomousTermination(False, False, "exit_streak")
        else:
            self.success_streak = 0
        reward = autonomous_step_reward(
            transition,
            action,
            self.previous_action,
            target_mask=self.target_mask,
            invalid_action=not command.valid,
            qualified_for_exit=qualified,
            exit_progress=exit_progress,
            success=termination.success,
        )
        self.previous_action = action
        self.previous_exit_distance = current_exit_distance
        return SmokeStep(self.observation(), reward, termination)
