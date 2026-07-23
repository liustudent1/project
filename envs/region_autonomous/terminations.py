from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AutonomousTermination:
    done: bool
    success: bool
    reason: str


def evaluate_autonomous_termination(
    thickness: torch.Tensor,
    core_mask: torch.Tensor,
    forbidden_mask: torch.Tensor,
    tcp_local: torch.Tensor,
    allowed_exits_local: torch.Tensor,
    *,
    spray_on: bool,
    step: int,
    episode_length_steps: int,
    minimum_film: float,
    maximum_film: float,
    core_coverage_threshold: float,
    core_underpaint_limit: float,
    overpaint_limit: float | None,
    forbidden_cell_threshold: float,
    forbidden_affected_area_limit: float,
    forbidden_deposition_ratio_limit: float,
    exit_tolerance_m: float,
    target_mask: torch.Tensor | None = None,
    spray_axis: torch.Tensor | None = None,
    allowed_exit_axes: torch.Tensor | None = None,
    exit_direction_tolerance_deg: float = 10.0,
    success_streak: int = 1,
    required_success_steps: int = 1,
    collision: bool = False,
    joint_limit_violation: bool = False,
    ik_failure_streak: int = 0,
    max_ik_failure_streak: int = 8,
) -> AutonomousTermination:
    if collision:
        return AutonomousTermination(True, False, "collision")
    if joint_limit_violation:
        return AutonomousTermination(True, False, "joint_limit")
    if ik_failure_streak >= max_ik_failure_streak:
        return AutonomousTermination(True, False, "ik_failure")

    core = core_mask.to(torch.bool)
    core_count = max(int(core.sum().item()), 1)
    coverage = float(((thickness >= minimum_film) & core).sum().item()) / core_count
    underpaint = float(((thickness < minimum_film) & core).sum().item()) / core_count
    overpaint = float(((thickness > maximum_film) & core).sum().item()) / core_count
    forbidden = forbidden_mask.to(torch.bool)
    target = core if target_mask is None else target_mask.to(torch.bool)
    forbidden_count = max(int(forbidden.sum().item()), 1)
    forbidden_total = float(thickness[forbidden].sum().item())
    target_total = float(thickness[target].sum().item())
    forbidden_affected_area_ratio = float(
        ((thickness >= forbidden_cell_threshold) & forbidden).sum().item()
    ) / forbidden_count
    forbidden_deposition_ratio = forbidden_total / max(target_total, 1.0e-8)
    exit_distance = torch.linalg.vector_norm(allowed_exits_local[:, :3] - tcp_local[:3], dim=-1)
    position_ok = exit_distance <= exit_tolerance_m
    if (spray_axis is None) != (allowed_exit_axes is None):
        raise ValueError("spray_axis and allowed_exit_axes must be provided together")
    if spray_axis is not None and allowed_exit_axes is not None:
        axis = spray_axis[:3] / torch.clamp(torch.linalg.vector_norm(spray_axis[:3]), min=1.0e-8)
        exit_axes = allowed_exit_axes[:, :3]
        exit_axes = exit_axes / torch.clamp(
            torch.linalg.vector_norm(exit_axes, dim=1, keepdim=True), min=1.0e-8
        )
        cosine = torch.clamp(exit_axes @ axis, min=-1.0, max=1.0)
        direction_error_deg = torch.rad2deg(torch.acos(cosine))
        position_ok = position_ok & (direction_error_deg <= exit_direction_tolerance_deg)
    at_exit = bool(torch.any(position_ok).item())
    success = (
        coverage >= core_coverage_threshold
        and underpaint <= core_underpaint_limit
        and (overpaint_limit is None or overpaint <= overpaint_limit)
        and forbidden_affected_area_ratio <= forbidden_affected_area_limit
        and forbidden_deposition_ratio <= forbidden_deposition_ratio_limit
        and not spray_on
        and at_exit
    )
    if success and success_streak >= required_success_steps:
        return AutonomousTermination(True, True, "success")
    if step >= episode_length_steps:
        return AutonomousTermination(True, False, "time_out")
    return AutonomousTermination(False, False, "running")
