"""Pure diagnostic policies and statistics for Gate M7.2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np
import torch

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_observation_contract import OBSERVATION_SCHEMA_HASH
from planning.no_expert_region_mdp import PROBLEM_SCHEMA_HASH
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH


DIAGNOSTIC_SCHEMA_VERSION = "no_expert_regional_spraying_random_diagnostics_v1"
M71_BINDING_SCHEMA_VERSION = "no_expert_regional_spraying_isaac_env_v1"
M71_BINDING_HASH = "f71c0ec7201bc28f7668c3a45185a92dd39b789aef700f72a0c41ad8c7924c42"
DEFAULT_SEEDS = (20260731, 20260732, 20260733, 20260734, 20260735)
DEFAULT_HORIZONS = (50, 100)
REWARD_NAMES = (
    "quality_progress", "coverage_progress", "underpaint_reduction", "overpaint_increase",
    "forbidden_deposition", "invalid_deposition", "motion_cost", "spray_switch_cost",
    "exit_progress", "terminal_success", "terminal_failure",
)


@dataclass(frozen=True)
class DiagnosticPolicyDefinition:
    name: str
    family: str
    joint_parameter: float
    spray_mode: str
    spray_probability: float = 0.10
    correlation: float = 0.85
    hold_steps: int = 8


POLICY_DEFINITIONS = (
    DiagnosticPolicyDefinition("uniform_small", "uniform_independent", 0.25, "always_off"),
    DiagnosticPolicyDefinition("uniform_full", "uniform_independent", 1.0, "random_switch", spray_probability=0.12),
    DiagnosticPolicyDefinition("gaussian_local", "gaussian_local", 0.15, "low_frequency_pulse"),
    DiagnosticPolicyDefinition("temporally_correlated", "temporally_correlated", 0.20, "short_fixed_pulse", hold_steps=8),
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def diagnostic_contract_payload(
    *, binding_hash: str, region_archive_hash: str, robot_usd_hash: str,
    seeds: Sequence[int] = DEFAULT_SEEDS, horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> dict[str, object]:
    if binding_hash != M71_BINDING_HASH:
        raise ValueError("M7.1 binding hash mismatch")
    return {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "m70_problem_hash": PROBLEM_SCHEMA_HASH,
        "m70_observation_hash": OBSERVATION_SCHEMA_HASH,
        "m70_reward_hash": REWARD_SCHEMA_HASH,
        "m71_binding_schema_version": M71_BINDING_SCHEMA_VERSION,
        "m71_binding_hash": binding_hash,
        "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
        "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
        "region_archive_hash": region_archive_hash,
        "robot_usd_hash": robot_usd_hash,
        "runtime": {
            "environment_type": "ManagerBasedRLEnv", "num_envs": 1, "headless": True,
            "device": "cuda:0", "physics_dt_s": 0.01, "control_decimation": 2,
            "control_dt_s": 0.02, "normal_actuator": True, "action_scale": 0.025,
        },
        "seeds": [int(value) for value in seeds],
        "horizons": [int(value) for value in horizons],
        "policies": [asdict(item) for item in POLICY_DEFINITIONS],
        "artifact_semantics": {
            "action_source": "random_diagnostic_policy_or_scripted_sensitivity_probe",
            "eligible_for_bc": False, "eligible_as_candidate": False,
            "training_started": False, "reward_weights_modified": False,
        },
        "physical_confirmation_pending": not TCP_FRAME_PHYSICAL_CONFIRMATION,
    }


def diagnostic_contract_hash(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_bytes(dict(payload))).hexdigest()


def policy_definition(name: str) -> DiagnosticPolicyDefinition:
    for definition in POLICY_DEFINITIONS:
        if definition.name == name:
            return definition
    raise KeyError(name)


def _spray_signal(definition: DiagnosticPolicyDefinition, steps: int, rng: np.random.Generator) -> np.ndarray:
    signal = np.full(steps, -1.0, dtype=np.float32)
    if definition.spray_mode == "always_off":
        return signal
    if definition.spray_mode == "random_switch":
        signal[rng.random(steps) < definition.spray_probability] = 1.0
        return signal
    if definition.spray_mode == "low_frequency_pulse":
        for start in range(12, steps, 28):
            signal[start : min(start + 4, steps)] = 1.0
        return signal
    if definition.spray_mode == "short_fixed_pulse":
        start = min(15, max(0, steps // 3))
        signal[start : min(start + 4, steps)] = 1.0
        return signal
    raise ValueError(f"unknown spray mode: {definition.spray_mode}")


def generate_diagnostic_actions(name: str, steps: int, seed: int) -> np.ndarray:
    definition = policy_definition(name)
    if steps <= 0:
        raise ValueError("steps must be positive")
    rng = np.random.default_rng(int(seed))
    if definition.family == "uniform_independent":
        joint = rng.uniform(-definition.joint_parameter, definition.joint_parameter, size=(steps, 5))
    elif definition.family == "gaussian_local":
        joint = np.clip(rng.normal(0.0, definition.joint_parameter, size=(steps, 5)), -1.0, 1.0)
    elif definition.family == "temporally_correlated":
        joint = np.zeros((steps, 5), dtype=np.float64)
        current = np.zeros(5, dtype=np.float64)
        for step in range(steps):
            if step % definition.hold_steps == 0:
                innovation = rng.normal(0.0, definition.joint_parameter, size=5)
                current = definition.correlation * current + (1.0 - definition.correlation) * innovation
            joint[step] = current
        joint = np.clip(joint, -1.0, 1.0)
    else:
        raise ValueError(f"unknown policy family: {definition.family}")
    actions = np.empty((steps, 6), dtype=np.float32)
    actions[:, :5] = joint.astype(np.float32)
    actions[:, 5] = _spray_signal(definition, steps, rng)
    return actions


def empirical_jacobian(
    positive_state_delta: np.ndarray,
    negative_state_delta: np.ndarray,
    perturbation: float,
    *,
    state_definition: Sequence[str],
) -> dict[str, object]:
    positive = np.asarray(positive_state_delta, dtype=np.float64)
    negative = np.asarray(negative_state_delta, dtype=np.float64)
    if positive.shape != negative.shape or positive.ndim != 2:
        raise ValueError("positive/negative state deltas must share [actions,state] shape")
    if not np.isfinite(perturbation) or perturbation <= 0.0:
        raise ValueError("perturbation must be finite and positive")
    matrix = ((positive - negative) / (2.0 * float(perturbation))).T
    singular = np.linalg.svd(matrix, compute_uv=False)
    tolerance = max(matrix.shape) * np.finfo(np.float64).eps * (singular[0] if len(singular) else 0.0)
    rank = int(np.count_nonzero(singular > tolerance))
    condition = float(np.inf if not len(singular) or singular[-1] <= tolerance else singular[0] / singular[-1])
    return {
        "shape": list(matrix.shape), "matrix": matrix.tolist(), "singular_values": singular.tolist(),
        "numerical_rank": rank, "condition_number": condition,
        "state_definition": list(state_definition), "perturbation": float(perturbation),
        "finite": bool(np.isfinite(matrix).all() and np.isfinite(singular).all()),
        "scope": "local_empirical_finite_difference_not_analytic_or_global",
    }


def reward_statistics(values: np.ndarray, names: Sequence[str] = REWARD_NAMES) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(names):
        raise ValueError("reward array shape mismatch")
    result: dict[str, object] = {}
    for index, name in enumerate(names):
        column = array[:, index]
        nonzero = np.abs(column) > 1.0e-12
        result[name] = {
            "count": int(len(column)), "nonzero_count": int(np.count_nonzero(nonzero)),
            "nonzero_ratio": float(np.mean(nonzero)), "positive_ratio": float(np.mean(column > 0.0)),
            "negative_ratio": float(np.mean(column < 0.0)), "mean": float(np.mean(column)),
            "std": float(np.std(column)), "min": float(np.min(column)), "max": float(np.max(column)),
            "percentiles": {str(q): float(np.percentile(column, q)) for q in (1, 5, 25, 50, 75, 95, 99)},
            "cumulative_sum": float(np.sum(column)),
        }
    return result


def reward_correlation(values: np.ndarray, names: Sequence[str] = REWARD_NAMES) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(names):
        raise ValueError("reward array shape mismatch")
    std = np.std(array, axis=0)
    safe = np.where(std > 1.0e-12, std, 1.0)
    normalized = (array - np.mean(array, axis=0)) / safe
    correlation = normalized.T @ normalized / max(len(array), 1)
    correlation[std <= 1.0e-12, :] = 0.0
    correlation[:, std <= 1.0e-12] = 0.0
    np.fill_diagonal(correlation, np.where(std > 1.0e-12, 1.0, 0.0))
    lookup = {name: index for index, name in enumerate(names)}
    def pair(left: str, right: str) -> float:
        return float(correlation[lookup[left], lookup[right]])
    return {
        "names": list(names), "matrix": correlation.tolist(),
        "selected": {
            "quality_vs_coverage": pair("quality_progress", "coverage_progress"),
            "quality_vs_underpaint": pair("quality_progress", "underpaint_reduction"),
            "coverage_vs_underpaint": pair("coverage_progress", "underpaint_reduction"),
            "motion_vs_quality": pair("motion_cost", "quality_progress"),
        },
        "symmetric": bool(np.allclose(correlation, correlation.T, rtol=0.0, atol=1.0e-12)),
        "finite": bool(np.isfinite(correlation).all()),
    }


def observation_aliasing_audit(
    observation: np.ndarray,
    next_observation: np.ndarray,
    action: np.ndarray,
    tcp: np.ndarray,
    reward: np.ndarray,
    deposition_sum: np.ndarray,
    termination: np.ndarray,
    *,
    max_samples: int = 800,
) -> dict[str, object]:
    obs = np.asarray(observation, dtype=np.float32)
    next_obs = np.asarray(next_observation, dtype=np.float32)
    count = min(len(obs), int(max_samples))
    if count < 2:
        return {"sample_count": count, "ambiguous_pair_count": 0, "status": "INSUFFICIENT"}
    indices = np.linspace(0, len(obs) - 1, count, dtype=np.int64)
    selected = torch.from_numpy(obs[indices])
    scale = torch.clamp(selected.std(dim=0, unbiased=False), min=1.0e-6)
    standardized = (selected - selected.mean(dim=0)) / scale
    distance = torch.cdist(standardized, standardized) / math.sqrt(obs.shape[1])
    distance.fill_diagonal_(float("inf"))
    nearest_distance, nearest_local = torch.min(distance, dim=1)
    nearest = indices[nearest_local.numpy()]
    current = indices
    action_distance = np.linalg.norm(action[current] - action[nearest], axis=1)
    next_distance = np.linalg.norm(next_obs[current] - next_obs[nearest], axis=1) / math.sqrt(obs.shape[1])
    tcp_distance = np.linalg.norm(tcp[current] - tcp[nearest], axis=1)
    reward_difference = np.linalg.norm(reward[current] - reward[nearest], axis=1)
    deposition_difference = np.abs(deposition_sum[current] - deposition_sum[nearest])
    termination_difference = termination[current] != termination[nearest]
    close_threshold = float(np.percentile(nearest_distance.numpy(), 10))
    near_action = action_distance <= 0.20
    ambiguous = (nearest_distance.numpy() <= close_threshold) & near_action
    dynamic_threshold = float(np.percentile(next_distance, 90))
    reward_threshold = float(np.percentile(reward_difference, 90))
    high_dynamic = ambiguous & (next_distance > dynamic_threshold)
    high_reward = ambiguous & (reward_difference > reward_threshold)
    high_termination = ambiguous & termination_difference
    representatives = []
    for local in np.flatnonzero(ambiguous)[:10]:
        representatives.append({
            "first": int(current[local]), "second": int(nearest[local]),
            "observation_distance": float(nearest_distance[local]), "action_distance": float(action_distance[local]),
            "next_observation_distance": float(next_distance[local]), "tcp_distance_m": float(tcp_distance[local]),
            "reward_difference": float(reward_difference[local]), "deposition_difference": float(deposition_difference[local]),
            "termination_difference": bool(termination_difference[local]),
        })
    severe = int(np.count_nonzero(high_dynamic | high_reward | high_termination))
    return {
        "sample_count": count, "nearest_neighbor_observation_distances": nearest_distance.numpy().tolist(),
        "close_observation_threshold": close_threshold, "near_action_threshold": 0.20,
        "ambiguous_pair_count": int(np.count_nonzero(ambiguous)),
        "high_dynamic_divergence_count": int(np.count_nonzero(high_dynamic)),
        "high_reward_divergence_count": int(np.count_nonzero(high_reward)),
        "high_termination_divergence_count": int(np.count_nonzero(high_termination)),
        "representative_ambiguous_pairs": representatives,
        "severe_unexplained_aliasing": severe > max(5, int(0.10 * max(np.count_nonzero(ambiguous), 1))),
        "mlp_markov_sufficiency_risk": "high" if severe else "low_observed_in_diagnostic_sample",
        "history_or_gru_comparison_recommended": bool(severe), "status": "PASS",
    }


def safety_exploration_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    total = len(rows)
    categories = (
        "collision", "joint_limit", "workspace", "standoff", "axis_angle",
        "forbidden_deposition", "invalid_deposition", "timeout",
    )
    result = {name: float(sum(bool(row.get(name, False)) for row in rows) / max(total, 1)) for name in categories}
    survival = np.asarray([float(row["survival_steps"]) for row in rows], dtype=np.float64) if rows else np.zeros(0)
    first = [int(row["first_failure_step"]) for row in rows if row.get("first_failure_step") is not None]
    return {
        "rollout_count": total, "rates": result,
        "average_survival_steps": float(np.mean(survival)) if len(survival) else 0.0,
        "first_failure_steps": first,
    }


def training_readiness(
    *, action_rank: int, zero_response_ratio: float, discontinuity: bool,
    reward_hacking: Mapping[str, bool], small_policy_immediate_failure_ratio: float,
    severe_aliasing: bool, extreme_reward_scale: bool, finite: bool,
    deposition_once: bool, m6_dependency: bool,
) -> dict[str, object]:
    blockers = {
        "action_controllability": action_rank < 5 or zero_response_ratio >= 0.5,
        "action_discontinuity": bool(discontinuity),
        "reward_hacking": any(bool(value) for value in reward_hacking.values()),
        "small_random_safety_collapse": small_policy_immediate_failure_ratio >= 0.8,
        "observation_aliasing": bool(severe_aliasing),
        "reward_scale_pathology": bool(extreme_reward_scale),
        "nonfinite": not finite,
        "deposition_update_count": not deposition_once,
        "m6_dependency": bool(m6_dependency),
    }
    failed = [name for name, value in blockers.items() if value]
    return {
        "blockers": blockers, "blocking_items": failed,
        "status": "PASS" if not failed else "BLOCKED",
        "recommendation": "allow_m73_reward_and_training_readiness_design" if not failed else "do_not_allow_m73",
    }
