from __future__ import annotations

from dataclasses import dataclass

import torch

from envs.region_autonomous.paint_state import PaintTransition


@dataclass(frozen=True)
class AutonomousRewardWeights:
    deficit_reduction: float = 8.0
    useful_deposit: float = 1.0
    new_overpaint: float = 12.0
    forbidden_deposition_ratio: float = 30.0
    cross_region_deposition_ratio: float = 2.0
    action_magnitude: float = 0.002
    action_rate: float = 0.004
    invalid_action: float = 2.0
    exit_progress: float = 0.2
    success: float = 25.0
    time: float = 0.001


def autonomous_step_reward(
    transition: PaintTransition,
    action: torch.Tensor,
    previous_action: torch.Tensor,
    *,
    target_mask: torch.Tensor,
    invalid_action: torch.Tensor | bool,
    qualified_for_exit: torch.Tensor | bool,
    exit_progress: torch.Tensor | float,
    success: torch.Tensor | bool,
    weights: AutonomousRewardWeights = AutonomousRewardWeights(),
) -> torch.Tensor:
    target_count = torch.clamp(target_mask.to(torch.bool).sum(), min=1)
    reward = weights.deficit_reduction * transition.deficit_reduction.sum() / target_count
    reward = reward + weights.useful_deposit * transition.useful_deposit.sum() / target_count
    reward = reward - weights.new_overpaint * transition.new_overpaint.sum() / target_count
    reward = reward - (
        weights.forbidden_deposition_ratio
        * transition.forbidden_deposition_ratio
    )
    reward = reward - (
        weights.cross_region_deposition_ratio
        * transition.cross_region_deposition_ratio
    )
    reward = reward - weights.action_magnitude * torch.mean(action.square())
    reward = reward - weights.action_rate * torch.mean((action - previous_action).square())
    reward = reward - weights.invalid_action * torch.as_tensor(invalid_action, dtype=reward.dtype, device=reward.device)
    reward = reward - weights.time
    reward = reward + weights.exit_progress * torch.as_tensor(
        exit_progress, dtype=reward.dtype, device=reward.device
    ) * torch.as_tensor(qualified_for_exit, dtype=reward.dtype, device=reward.device)
    reward = reward + weights.success * torch.as_tensor(success, dtype=reward.dtype, device=reward.device)
    return reward
