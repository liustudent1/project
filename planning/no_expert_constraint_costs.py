"""Non-negative hard constraint costs, separate from scalar task reward."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping


CONSTRAINT_COST_SCHEMA_VERSION = "no_expert_regional_spraying_constraint_cost_v1"


@dataclass(frozen=True)
class ConstraintCosts:
    collision: float = 0.0; joint_limit: float = 0.0; workspace: float = 0.0; standoff: float = 0.0
    spray_axis_angle: float = 0.0; forbidden_deposition: float = 0.0; invalid_deposition: float = 0.0; outside_allowed_mask: float = 0.0
    def __post_init__(self) -> None:
        if any(value < 0.0 for value in asdict(self).values()): raise ValueError("constraint costs must be non-negative")


def constraint_cost_contract_payload() -> dict[str, object]:
    names = list(ConstraintCosts.__dataclass_fields__)
    sources = {
        "collision": "NoExpertIsaacBinding.ConstraintSnapshot.collision",
        "joint_limit": "NoExpertIsaacBinding.ConstraintSnapshot.joint_limit_violation",
        "workspace": "NoExpertIsaacBinding.ConstraintSnapshot.workspace_violation",
        "standoff": "NoExpertIsaacBinding.ConstraintSnapshot.standoff_violation",
        "spray_axis_angle": "NoExpertIsaacBinding.ConstraintSnapshot.spray_axis_violation",
        "forbidden_deposition": "NoExpertIsaacBinding.ConstraintSnapshot.forbidden_deposition",
        "invalid_deposition": "NoExpertIsaacBinding.ConstraintSnapshot.invalid_deposition",
        "outside_allowed_mask": "NoExpertIsaacBinding.ConstraintSnapshot.allowed_mask_outside_deposition",
    }
    return {"schema_version": CONSTRAINT_COST_SCHEMA_VERSION, "costs": {name: {"non_negative": True, "episode_budget": 0.0, "separate_from_task_reward": True, "source": sources[name], "aggregation": "sum_per_episode"} for name in names}, "termination_precedence": ["safety_failure", "success", "timeout", "running"], "positive_quality_cannot_offset_hard_violation": True}


CONSTRAINT_COST_HASH = hashlib.sha256(json.dumps(constraint_cost_contract_payload(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def costs_from_snapshot(snapshot: Mapping[str, object]) -> ConstraintCosts:
    return ConstraintCosts(collision=float(bool(snapshot.get("collision"))), joint_limit=float(bool(snapshot.get("joint_limit_violation"))), workspace=float(bool(snapshot.get("workspace_violation"))), standoff=float(bool(snapshot.get("standoff_violation"))), spray_axis_angle=float(bool(snapshot.get("spray_axis_violation"))), forbidden_deposition=max(float(snapshot.get("forbidden_deposition",0.0)),0.0), invalid_deposition=max(float(snapshot.get("invalid_deposition",0.0)),0.0), outside_allowed_mask=max(float(snapshot.get("allowed_mask_outside_deposition",0.0)),0.0))
