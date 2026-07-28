"""Dimensionless reward-potential formulation for Gate M7.2R.

This module does not alter the frozen v1 reward model.  It defines v2 raw
components and their future scalarization membership; final scalar weights
remain deliberately unfrozen and training remains disabled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping, Sequence

import numpy as np
import torch

from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG, DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_observation_contract import OBSERVATION_SCHEMA_HASH
from planning.no_expert_reward_model import RewardEvents, RewardState


REWARD_V2_SCHEMA_VERSION = "no_expert_regional_spraying_reward_v2"
QUALITY_POTENTIAL_SCHEMA_VERSION = "normalized_piecewise_quadratic_target_potential_v1"
EPSILON = 1.0e-8


@dataclass(frozen=True)
class RewardV2Normalization:
    quality_reference: float
    nominal_actual_joint_delta: tuple[float, float, float, float, float]
    region_length_scale_m: float
    quality_reference_source: str = "median_positive_change_from_independent_canonical_valid_pulses"
    motion_reference_source: str = "median_abs_actual_delta_from_independent_symmetric_joint_probes"

    def __post_init__(self) -> None:
        if not np.isfinite(self.quality_reference) or self.quality_reference <= 0.0:
            raise ValueError("quality_reference must be finite and positive")
        if len(self.nominal_actual_joint_delta) != 5 or any(not np.isfinite(v) or v <= 0.0 for v in self.nominal_actual_joint_delta):
            raise ValueError("five finite positive nominal joint deltas are required")
        if not np.isfinite(self.region_length_scale_m) or self.region_length_scale_m <= 0.0:
            raise ValueError("region_length_scale_m must be finite and positive")


@dataclass(frozen=True)
class RewardV2Components:
    quality_progress_raw: float
    quality_progress_normalized: float
    coverage_progress_diagnostic: float
    underpaint_reduction_diagnostic: float
    overpaint_increase_diagnostic: float
    forbidden_deposition: float
    invalid_deposition: float
    motion_cost_normalized: float
    spray_switch_cost_normalized: float
    exit_progress_normalized_gated: float
    terminal_success: float
    terminal_failure: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def quality_loss(
    normalized_thickness: torch.Tensor,
    *,
    lower_ratio: float,
    upper_ratio: float,
) -> torch.Tensor:
    x = normalized_thickness.to(torch.float32)
    return (x - 1.0).square() + torch.relu(lower_ratio - x).square() + torch.relu(x - upper_ratio).square()


def quality_potential_v2(
    thickness: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    target_thickness: float = 1.0,
    h_min: float = 0.8,
    h_max: float = 1.25,
) -> float:
    target = target_mask.to(torch.bool)
    selected = thickness.to(torch.float32)[target]
    if selected.numel() == 0:
        return 0.0
    normalized = selected / float(target_thickness)
    loss = quality_loss(normalized, lower_ratio=h_min / target_thickness, upper_ratio=h_max / target_thickness)
    return -float(loss.mean().item())


def quality_progress_raw(current: RewardState, next_state: RewardState, *, target_thickness: float, h_min: float, h_max: float) -> float:
    return quality_potential_v2(next_state.thickness, next_state.target_mask, target_thickness=target_thickness, h_min=h_min, h_max=h_max) - quality_potential_v2(current.thickness, current.target_mask, target_thickness=target_thickness, h_min=h_min, h_max=h_max)


def quality_metrics(state: RewardState, *, h_min: float, h_max: float) -> dict[str, float]:
    target = state.target_mask.to(torch.bool)
    selected = state.thickness[target]
    count = max(int(selected.numel()), 1)
    return {
        "coverage_ratio": float((selected >= h_min).sum().item()) / count,
        "underpaint_ratio": float((selected < h_min).sum().item()) / count,
        "overpaint_ratio": float((selected > h_max).sum().item()) / count,
        "saturation_ratio": float((selected >= CANONICAL_DEPOSITION_MODEL_CONFIG.max_accumulated_thickness).sum().item()) / count,
        "thickness_mean": float(selected.mean().item()) if selected.numel() else 0.0,
        "thickness_std": float(selected.std(unbiased=False).item()) if selected.numel() else 0.0,
    }


def calibrate_quality_reference(positive_progress: Sequence[float]) -> float:
    values = np.asarray([float(value) for value in positive_progress if np.isfinite(value) and value > 0.0], dtype=np.float64)
    if values.size == 0:
        raise ValueError("canonical valid pulse set produced no positive quality change")
    return float(np.median(values))


def normalized_motion_cost(actual_joint_delta: torch.Tensor, nominal_actual_joint_delta: Sequence[float]) -> float:
    delta = actual_joint_delta.to(torch.float32).reshape(-1)
    nominal = torch.as_tensor(nominal_actual_joint_delta, dtype=torch.float32, device=delta.device)
    if delta.numel() != 5 or nominal.numel() != 5 or torch.any(nominal <= 0.0):
        raise ValueError("motion normalization requires five positive nominal deltas")
    return -float(torch.mean((delta / nominal).square()).item())


def completion_score(current_potential: float, reset_potential: float, *, epsilon: float = EPSILON) -> float:
    initial_distance = max(-float(reset_potential), 0.0)
    current_distance = max(-float(current_potential), 0.0)
    return float(np.clip(1.0 - current_distance / (initial_distance + epsilon), 0.0, 1.0))


def exit_quality_gate(completion: float, *, start: float = 0.80, full: float = 0.95) -> float:
    if full <= start:
        raise ValueError("exit gate full threshold must exceed start")
    t = float(np.clip((completion - start) / (full - start), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def compute_reward_components_v2(
    current: RewardState,
    next_state: RewardState,
    actual_joint_delta: torch.Tensor,
    *,
    previous_spray_request: bool,
    spray_request: bool,
    reset_quality_potential: float,
    normalization: RewardV2Normalization,
    events: RewardEvents = RewardEvents(),
    target_thickness: float = 1.0,
    h_min: float = 0.8,
    h_max: float = 1.25,
) -> RewardV2Components:
    if current.thickness.shape != next_state.thickness.shape:
        raise ValueError("reward thickness states must have matching shapes")
    raw = quality_progress_raw(current, next_state, target_thickness=target_thickness, h_min=h_min, h_max=h_max)
    current_metrics = quality_metrics(current, h_min=h_min, h_max=h_max)
    next_metrics = quality_metrics(next_state, h_min=h_min, h_max=h_max)
    delta = torch.clamp(next_state.thickness - current.thickness, min=0.0)
    forbidden = next_state.forbidden_mask.to(torch.bool)
    invalid = (~next_state.valid_mask.to(torch.bool)) | (~next_state.allowed_deposition_mask.to(torch.bool))
    current_phi = quality_potential_v2(current.thickness, current.target_mask, target_thickness=target_thickness, h_min=h_min, h_max=h_max)
    completion = completion_score(current_phi, reset_quality_potential)
    gate = exit_quality_gate(completion)
    exit_delta = (current.nearest_legal_exit_distance_m - next_state.nearest_legal_exit_distance_m) / normalization.region_length_scale_m
    return RewardV2Components(
        quality_progress_raw=raw,
        quality_progress_normalized=raw / (normalization.quality_reference + EPSILON),
        coverage_progress_diagnostic=next_metrics["coverage_ratio"] - current_metrics["coverage_ratio"],
        underpaint_reduction_diagnostic=current_metrics["underpaint_ratio"] - next_metrics["underpaint_ratio"],
        overpaint_increase_diagnostic=current_metrics["overpaint_ratio"] - next_metrics["overpaint_ratio"],
        forbidden_deposition=-float(delta[forbidden].sum().item()),
        invalid_deposition=-float(delta[invalid].sum().item()),
        motion_cost_normalized=normalized_motion_cost(actual_joint_delta, normalization.nominal_actual_joint_delta),
        spray_switch_cost_normalized=-float(bool(previous_spray_request) != bool(spray_request)),
        exit_progress_normalized_gated=float(exit_delta * gate),
        terminal_success=1.0 if events.success else 0.0,
        terminal_failure=-1.0 if events.safety_failure else 0.0,
    )


def reward_v2_contract_payload(normalization: RewardV2Normalization) -> dict[str, object]:
    return {
        "schema_version": REWARD_V2_SCHEMA_VERSION,
        "quality_potential": {
            "schema_version": QUALITY_POTENTIAL_SCHEMA_VERSION,
            "normalized_thickness": "x_i=h_i/h_target",
            "loss": "(x_i-1)^2+relu(h_min/h_target-x_i)^2+relu(x_i-h_max/h_target)^2",
            "potential": "-mean_target_cells(loss_i)",
            "progress": "Phi(H_next)-Phi(H_current)",
            "structural_shape_weights": {"target": 1.0, "under": 1.0, "over": 1.0},
        },
        "normalization": asdict(normalization),
        "exit_gate": {"completion": "1-D(H_current)/(D(H_reset)+epsilon)", "function": "smoothstep(completion;0.80,0.95)", "start": 0.80, "full": 0.95},
        "future_scalarization_membership": {
            "eligible_nonterminal": ["quality_progress_normalized", "motion_cost_normalized", "spray_switch_cost_normalized", "exit_progress_normalized_gated"],
            "constraint_or_penalty": ["forbidden_deposition", "invalid_deposition"],
            "diagnostic_only": ["coverage_progress_diagnostic", "underpaint_reduction_diagnostic", "overpaint_increase_diagnostic"],
            "terminal": ["terminal_success", "terminal_failure"],
        },
        "final_reward_weights_frozen": False,
        "training_allowed": False,
        "observation_schema_hash": OBSERVATION_SCHEMA_HASH,
        "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
    }


def reward_v2_contract_hash(normalization: RewardV2Normalization) -> str:
    return hashlib.sha256(_canonical_bytes(reward_v2_contract_payload(normalization))).hexdigest()


def reject_training_until_v2_weights_are_frozen() -> None:
    raise RuntimeError("reward v2 scalar weights are not frozen; training is disabled")
