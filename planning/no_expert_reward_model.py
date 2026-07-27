"""Auditable raw reward components for the M7 constrained spraying problem."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping

import torch


REWARD_SCHEMA_VERSION = "no_expert_regional_reward_v1"


@dataclass(frozen=True)
class RewardState:
    thickness: torch.Tensor
    target_mask: torch.Tensor
    forbidden_mask: torch.Tensor
    valid_mask: torch.Tensor
    allowed_deposition_mask: torch.Tensor
    nearest_legal_exit_distance_m: float


@dataclass(frozen=True)
class RewardEvents:
    collision: bool = False
    joint_limit_violation: bool = False
    workspace_violation: bool = False
    standoff_violation: bool = False
    spray_axis_violation: bool = False
    success: bool = False
    safety_failure: bool = False


@dataclass(frozen=True)
class RewardComponents:
    quality_progress: float
    coverage_progress: float
    underpaint_reduction: float
    overpaint_increase: float
    forbidden_deposition: float
    invalid_deposition: float
    motion_cost: float
    spray_switch_cost: float
    exit_progress: float
    terminal_success: float
    terminal_failure: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


REWARD_COMPONENT_DEFINITIONS = {
    "quality_progress": {"sign": "positive_for_improvement", "unit": "dimensionless potential difference", "definition": "quality_potential(next)-quality_potential(current)"},
    "coverage_progress": {"sign": "positive_when_h_min_coverage_increases", "unit": "target-cell ratio", "definition": "coverage(next)-coverage(current)"},
    "underpaint_reduction": {"sign": "positive_when_underpaint_decreases", "unit": "target-cell ratio", "definition": "underpaint(current)-underpaint(next)"},
    "overpaint_increase": {"sign": "negative_when_overpaint_increases", "unit": "target-cell ratio", "definition": "overpaint(current)-overpaint(next)"},
    "forbidden_deposition": {"sign": "non_positive", "unit": "thickness sum", "definition": "-sum(max(next-current,0) on forbidden cells)"},
    "invalid_deposition": {"sign": "non_positive", "unit": "thickness sum", "definition": "-sum(max(next-current,0) on invalid or disallowed cells)"},
    "motion_cost": {"sign": "non_positive", "unit": "normalized action squared", "definition": "-mean(relative_joint_action^2)"},
    "spray_switch_cost": {"sign": "non_positive", "unit": "switch event", "definition": "-1 if spray request changes else 0"},
    "exit_progress": {"sign": "positive_toward_legal_exit", "unit": "meter", "definition": "nearest_exit_distance(current)-nearest_exit_distance(next)"},
    "terminal_success": {"sign": "positive", "unit": "terminal event", "definition": "+1 on success else 0"},
    "terminal_failure": {"sign": "negative", "unit": "terminal event", "definition": "-1 on safety failure else 0"},
}


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def reward_contract_payload() -> dict[str, object]:
    return {
        "schema_version": REWARD_SCHEMA_VERSION,
        "components": REWARD_COMPONENT_DEFINITIONS,
        "weights_frozen": False,
        "aggregation": "external_weighted_sum_of_raw_components",
        "dependencies": ["current_state", "next_state", "current_action", "previous_spray_request", "constraint_events"],
    }

REWARD_SCHEMA_HASH = hashlib.sha256(_canonical_bytes(reward_contract_payload())).hexdigest()


def _ratios(state: RewardState, *, h_min: float, h_max: float) -> tuple[float, float, float]:
    target = state.target_mask.to(torch.bool)
    count = max(int(target.sum().item()), 1)
    coverage = float(((state.thickness >= h_min) & target).sum().item()) / count
    underpaint = float(((state.thickness < h_min) & target).sum().item()) / count
    overpaint = float(((state.thickness > h_max) & target).sum().item()) / count
    return coverage, underpaint, overpaint


def quality_potential(state: RewardState, *, target_thickness: float) -> float:
    target = state.target_mask.to(torch.bool)
    selected = state.thickness[target]
    if not len(selected):
        return 0.0
    return float(torch.mean(1.0 - torch.abs(selected - target_thickness) / target_thickness).item())


def compute_reward_components(
    current: RewardState,
    next_state: RewardState,
    action: torch.Tensor,
    *,
    previous_spray_request: bool,
    spray_request: bool,
    target_thickness: float,
    h_min: float,
    h_max: float,
    events: RewardEvents = RewardEvents(),
) -> RewardComponents:
    if current.thickness.shape != next_state.thickness.shape:
        raise ValueError("reward thickness states must have matching shapes")
    delta = torch.clamp(next_state.thickness - current.thickness, min=0.0)
    current_coverage, current_underpaint, current_overpaint = _ratios(current, h_min=h_min, h_max=h_max)
    next_coverage, next_underpaint, next_overpaint = _ratios(next_state, h_min=h_min, h_max=h_max)
    forbidden = next_state.forbidden_mask.to(torch.bool)
    invalid_or_disallowed = (~next_state.valid_mask.to(torch.bool)) | (~next_state.allowed_deposition_mask.to(torch.bool))
    return RewardComponents(
        quality_progress=quality_potential(next_state, target_thickness=target_thickness) - quality_potential(current, target_thickness=target_thickness),
        coverage_progress=next_coverage - current_coverage,
        underpaint_reduction=current_underpaint - next_underpaint,
        overpaint_increase=current_overpaint - next_overpaint,
        forbidden_deposition=-float(delta[forbidden].sum().item()),
        invalid_deposition=-float(delta[invalid_or_disallowed].sum().item()),
        motion_cost=-float(torch.mean(torch.clamp(action[:5], -1.0, 1.0).square()).item()),
        spray_switch_cost=-float(bool(previous_spray_request) != bool(spray_request)),
        exit_progress=float(current.nearest_legal_exit_distance_m - next_state.nearest_legal_exit_distance_m),
        terminal_success=1.0 if events.success else 0.0,
        terminal_failure=-1.0 if events.safety_failure else 0.0,
    )


def reward_dependency_registry() -> Mapping[str, tuple[str, ...]]:
    common = ("current_state", "next_state")
    return {
        "quality_progress": common,
        "coverage_progress": common,
        "underpaint_reduction": common,
        "overpaint_increase": common,
        "forbidden_deposition": common + ("constraint_masks",),
        "invalid_deposition": common + ("constraint_masks",),
        "motion_cost": ("current_action",),
        "spray_switch_cost": ("current_action", "limited_action_history"),
        "exit_progress": common + ("region_exit_set",),
        "terminal_success": ("termination_events",),
        "terminal_failure": ("constraint_events",),
    }
