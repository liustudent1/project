"""Deterministic scalarization design for frozen Reward v2 components."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from typing import Mapping, Sequence

import numpy as np

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_observation_contract import OBSERVATION_SCHEMA_HASH


SCALAR_REWARD_SCHEMA_VERSION = "no_expert_regional_spraying_scalar_reward_v1"
REWARD_PROFILE_SCHEMA_VERSION = "no_expert_regional_spraying_reward_profile_v1"
PROBLEM_V2_HASH = "51d59af5f43e319db2218756025c0a5b1c6cd162b1211690189a366384a8b78e"
REWARD_V2_HASH = "9b4a588dd97cdf382fe02fc67e3db5e6233c168fa38ffa94553eb29d9e84f00c"
BINDING_V2_HASH = "b071e3859badcd04d2b9e42286fa2bb8502d8c4b07c748320b267d7f53cfb65a"
ELIGIBLE_COMPONENTS = ("quality_progress_normalized", "motion_cost_normalized", "spray_switch_cost_normalized", "exit_progress_normalized_gated")
DIAGNOSTIC_ONLY = ("coverage_progress_diagnostic", "underpaint_reduction_diagnostic", "overpaint_increase_diagnostic", "saturation", "thickness_mean", "thickness_std")
SEARCH_SPACE = {
    "w_motion": (0.01, 0.025, 0.05, 0.10, 0.20, 0.50, 1.00),
    "w_switch": (0.005, 0.01, 0.025, 0.05, 0.10),
    "w_exit": (0.05, 0.10, 0.20, 0.40, 0.50),
    "b_success": (2.0, 5.0, 10.0), "b_failure": (2.0, 5.0, 10.0), "b_timeout": (0.0, 0.5, 1.0),
}


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class RewardProfile:
    w_quality: float = 1.0
    w_motion: float = 0.05
    w_switch: float = 0.025
    w_exit: float = 0.10
    b_success: float = 5.0
    b_failure: float = 5.0
    b_timeout: float = 0.5

    def __post_init__(self) -> None:
        if self.w_quality != 1.0 or any(value < 0.0 for value in asdict(self).values()):
            raise ValueError("w_quality is fixed to one and all profile magnitudes must be non-negative")


def scalar_step_reward(components: Mapping[str, float], profile: RewardProfile) -> float:
    return float(profile.w_quality * components["quality_progress_normalized"] + profile.w_motion * components["motion_cost_normalized"] + profile.w_switch * components["spray_switch_cost_normalized"] + profile.w_exit * components["exit_progress_normalized_gated"])


def scalar_terminal_reward(*, success: bool, safety_failure: bool, timeout: bool, profile: RewardProfile) -> float:
    return float(profile.b_success * success - profile.b_failure * safety_failure - profile.b_timeout * timeout)


def scalar_reward_contract_payload(*, region_archive_hash: str, robot_usd_hash: str, actuator_contract: Mapping[str, object]) -> dict[str, object]:
    return {"schema_version": SCALAR_REWARD_SCHEMA_VERSION, "problem_v2_hash": PROBLEM_V2_HASH, "reward_v2_hash": REWARD_V2_HASH, "binding_v2_hash": BINDING_V2_HASH, "observation_hash": OBSERVATION_SCHEMA_HASH, "tcp_hash": TCP_FRAME_CONTRACT_HASH, "deposition_hash": DEPOSITION_MODEL_CONTRACT_HASH, "region_archive_hash": region_archive_hash, "robot_usd_hash": robot_usd_hash, "action_scale": 0.025, "actuator_contract": dict(actuator_contract), "eligible_step_components": list(ELIGIBLE_COMPONENTS), "diagnostic_only": list(DIAGNOSTIC_ONLY), "formula": "q + w_motion*m + w_switch*s + w_exit*e", "w_quality_fixed": 1.0, "dense_quality_semantics": "dense quality progress objective; not classic policy-invariant potential-based shaping", "gamma_frozen": False}


def scalar_reward_contract_hash(**kwargs) -> str:
    return hashlib.sha256(_canonical(scalar_reward_contract_payload(**kwargs))).hexdigest()


def reward_profile_payload(profile: RewardProfile, scalar_hash: str) -> dict[str, object]:
    return {"schema_version": REWARD_PROFILE_SCHEMA_VERSION, "scalar_reward_hash": scalar_hash, "weights": asdict(profile), "reward_profile_frozen": True, "gamma_frozen": False, "training_task_profile_frozen": False, "trainer_config_frozen": False, "training_allowed": False}


def reward_profile_hash(profile: RewardProfile, scalar_hash: str) -> str:
    return hashlib.sha256(_canonical(reward_profile_payload(profile, scalar_hash))).hexdigest()


def all_profiles() -> list[RewardProfile]:
    keys = tuple(SEARCH_SPACE)
    return [RewardProfile(**dict(zip(keys, values))) for values in itertools.product(*(SEARCH_SPACE[key] for key in keys))]


def behavioral_margins(profile: RewardProfile, scenarios: Mapping[str, Mapping[str, object]]) -> dict[str, float]:
    reward = lambda name: scalar_step_reward(scenarios[name]["components"], profile)
    stationary = np.asarray([scalar_step_reward(item, profile) for item in scenarios["stationary_spray_sequence"]["component_sequence"]], dtype=np.float64)
    exit_contribution = profile.w_exit * float(scenarios["high_completion_valid_exit_progress"]["components"]["exit_progress_normalized_gated"])
    rapid = sum(scalar_step_reward(item, profile) for item in scenarios["rapid_spray_switch"]["component_sequence"])
    success = reward("terminal_base") + profile.b_success
    running = reward("terminal_base")
    timeout = running - profile.b_timeout
    failure = running - profile.b_failure
    stationary_late_sum = float(stationary[-10:].sum())
    return {
        "underpaint_valid_pulse": reward("underpaint_valid_pulse") - 0.25,
        "moderate_underpaint_valid_pulse": reward("moderate_underpaint_valid_pulse") - 1.0e-9,
        "near_target_harmful_pulse": -reward("near_target_harmful_pulse") - 1.0e-9,
        "overpaint_pulse": -0.05 - reward("overpaint_pulse"),
        "zero_motion_hold": 1.0 if abs(reward("zero_motion_hold")) <= 1.0e-9 else -abs(reward("zero_motion_hold")),
        "motion_without_spray": -reward("nonzero_motion_without_spray"),
        "no_footprint_spray": -reward("no_footprint_spray"),
        "rapid_spray_switch": -rapid,
        "low_completion_exit_chasing": -reward("low_completion_exit_chasing"),
        "high_completion_exit_positive": exit_contribution - 1.0e-9,
        "high_completion_exit_bounded": 0.5 - exit_contribution,
        "stationary_late_nonpositive": 1.0 if stationary_late_sum <= 1.0e-9 else -stationary_late_sum,
        "stationary_crosses_negative": float(np.count_nonzero(stationary < 0) - 1),
        "success_over_timeout": success - timeout,
        "failure_below_running": running - failure,
        "failure_below_timeout": timeout - failure,
    }


def profile_feasible(margins: Mapping[str, float], *, tolerance: float = 1.0e-9) -> bool:
    return all(float(value) >= -tolerance for value in margins.values())


def search_profiles(calibration: Mapping[str, Mapping[str, object]]) -> list[dict[str, object]]:
    rows = []
    for profile in all_profiles():
        margins = behavioral_margins(profile, calibration)
        rows.append({"profile": asdict(profile), "feasible": profile_feasible(margins), "minimum_margin": float(min(margins.values())), "margins": margins})
    return rows


def select_profile(rows: Sequence[Mapping[str, object]], holdout: Mapping[str, Mapping[str, object]], calibration: Mapping[str, Mapping[str, object]] | None = None) -> tuple[RewardProfile, dict[str, object]]:
    calibration_for_robustness = holdout if calibration is None else calibration
    candidates = []
    for row in rows:
        if not row["feasible"]: continue
        profile = RewardProfile(**row["profile"]); holdout_margins = behavioral_margins(profile, holdout)
        if not profile_feasible(holdout_margins):
            continue
        robustness = []
        for _, perturbed in profile_perturbations(profile):
            calibration_perturbed = behavioral_margins(perturbed, calibration_for_robustness)
            holdout_perturbed = behavioral_margins(perturbed, holdout)
            combined_minimum = min(*calibration_perturbed.values(), *holdout_perturbed.values())
            robustness.append((profile_feasible(calibration_perturbed) and profile_feasible(holdout_perturbed), combined_minimum))
        robust_pass_count = sum(int(item[0]) for item in robustness)
        robust_minimum = min(item[1] for item in robustness)
        boundary_count = sum(
            value in {min(SEARCH_SPACE[field]), max(SEARCH_SPACE[field])}
            for field, value in asdict(profile).items()
            if field != "w_quality"
        )
        candidates.append((
            float(min(row["margins"].values())),
            robust_pass_count,
            robust_minimum,
            -(profile.w_motion + profile.w_switch + profile.w_exit),
            -(profile.b_success + profile.b_failure + profile.b_timeout),
            -boundary_count,
            profile,
            holdout_margins,
        ))
    if not candidates: raise RuntimeError("no feasible scalarization")
    chosen = max(candidates, key=lambda item: item[:6])
    return chosen[6], {
        "calibration_minimum_margin": chosen[0],
        "robustness_pass_count": chosen[1],
        "robustness_minimum_margin": chosen[2],
        "holdout_margins": chosen[7],
        "holdout_minimum_margin": float(min(chosen[7].values())),
    }


def profile_perturbations(profile: RewardProfile) -> list[tuple[str, RewardProfile]]:
    result = []
    for field in ("w_motion", "w_switch", "w_exit", "b_success", "b_failure"):
        for scale in (0.8, 1.2):
            values = asdict(profile); values[field] *= scale; result.append((f"{field}_{scale:.1f}", RewardProfile(**values)))
    return result


def training_guard(*, reward_profile_frozen: bool, gamma_frozen: bool, training_task_profile_frozen: bool, trainer_config_frozen: bool) -> None:
    if not all((reward_profile_frozen, gamma_frozen, training_task_profile_frozen, trainer_config_frozen)):
        raise RuntimeError("training disabled until reward, gamma, task, and trainer profiles are frozen")
