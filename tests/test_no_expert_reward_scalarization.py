from __future__ import annotations

from dataclasses import asdict

import pytest

from planning.no_expert_constraint_costs import (
    CONSTRAINT_COST_HASH,
    ConstraintCosts,
    constraint_cost_contract_payload,
    costs_from_snapshot,
)
from planning.no_expert_reward_scalarization import (
    BINDING_V2_HASH,
    DIAGNOSTIC_ONLY,
    ELIGIBLE_COMPONENTS,
    PROBLEM_V2_HASH,
    REWARD_V2_HASH,
    RewardProfile,
    all_profiles,
    behavioral_margins,
    profile_feasible,
    profile_perturbations,
    reward_profile_hash,
    scalar_reward_contract_hash,
    scalar_reward_contract_payload,
    scalar_step_reward,
    scalar_terminal_reward,
    search_profiles,
    select_profile,
    training_guard,
)


def _components(q=0.0, m=0.0, s=0.0, e=0.0):
    return {
        "quality_progress_normalized": q,
        "motion_cost_normalized": m,
        "spray_switch_cost_normalized": s,
        "exit_progress_normalized_gated": e,
    }


def _dataset(scale=1.0):
    terminal = _components()
    return {
        "underpaint_valid_pulse": {"components": _components(q=1.0 * scale, m=-0.02)},
        "moderate_underpaint_valid_pulse": {"components": _components(q=0.5 * scale, m=-0.02)},
        "near_target_harmful_pulse": {"components": _components(q=-0.10 * scale)},
        "overpaint_pulse": {"components": _components(q=-0.20 * scale)},
        "zero_motion_hold": {"components": _components()},
        "nonzero_motion_without_spray": {"components": _components(m=-0.2)},
        "no_footprint_spray": {"components": _components(s=-1.0)},
        "rapid_spray_switch": {"component_sequence": [_components(s=-1.0) for _ in range(4)]},
        "low_completion_exit_chasing": {"components": _components(m=-0.1)},
        "high_completion_valid_exit_progress": {"components": _components(e=0.10)},
        "stationary_spray_sequence": {
            "component_sequence": [_components(q=0.2)] * 5 + [_components(q=-0.1)] * 10
        },
        "terminal_base": {"components": terminal},
    }


def _contract_kwargs():
    return {
        "region_archive_hash": "region-hash",
        "robot_usd_hash": "robot-hash",
        "actuator_contract": {"stiffness": 100.0, "damping": 10.0},
    }


def test_reward_v2_hashes_are_frozen():
    assert PROBLEM_V2_HASH == "51d59af5f43e319db2218756025c0a5b1c6cd162b1211690189a366384a8b78e"
    assert REWARD_V2_HASH == "9b4a588dd97cdf382fe02fc67e3db5e6233c168fa38ffa94553eb29d9e84f00c"
    assert BINDING_V2_HASH == "b071e3859badcd04d2b9e42286fa2bb8502d8c4b07c748320b267d7f53cfb65a"


def test_scalar_contract_hash_is_deterministic():
    assert scalar_reward_contract_hash(**_contract_kwargs()) == scalar_reward_contract_hash(**_contract_kwargs())


def test_scalar_contract_references_frozen_dependencies():
    payload = scalar_reward_contract_payload(**_contract_kwargs())
    assert payload["problem_v2_hash"] == PROBLEM_V2_HASH
    assert payload["reward_v2_hash"] == REWARD_V2_HASH
    assert payload["binding_v2_hash"] == BINDING_V2_HASH


def test_quality_weight_is_fixed_to_one():
    with pytest.raises(ValueError):
        RewardProfile(w_quality=0.5)


def test_negative_weights_are_rejected():
    with pytest.raises(ValueError):
        RewardProfile(w_motion=-0.1)


def test_diagnostic_metrics_are_not_scalarized():
    assert set(DIAGNOSTIC_ONLY).isdisjoint(ELIGIBLE_COMPONENTS)
    payload = scalar_reward_contract_payload(**_contract_kwargs())
    assert not set(payload["diagnostic_only"]) & set(payload["eligible_step_components"])


def test_constraint_costs_are_nonnegative():
    with pytest.raises(ValueError):
        ConstraintCosts(collision=-1.0)


def test_constraint_budgets_are_zero_and_separate():
    payload = constraint_cost_contract_payload()
    assert CONSTRAINT_COST_HASH
    assert all(item["episode_budget"] == 0.0 for item in payload["costs"].values())
    assert all(item["separate_from_task_reward"] for item in payload["costs"].values())


def test_constraint_snapshot_conversion():
    costs = costs_from_snapshot({"collision": True, "forbidden_deposition": 0.5})
    assert costs.collision == 1.0
    assert costs.forbidden_deposition == 0.5
    assert costs.invalid_deposition == 0.0


def test_search_space_has_exactly_4725_profiles():
    assert len(all_profiles()) == 4725


def test_weight_search_is_deterministic():
    first = search_profiles(_dataset())
    second = search_profiles(_dataset())
    assert first == second


def test_calibration_and_holdout_are_separate_inputs():
    rows = search_profiles(_dataset())
    selected, report = select_profile(rows, _dataset(scale=0.9))
    assert isinstance(selected, RewardProfile)
    assert report["holdout_margins"] != behavioral_margins(selected, _dataset())


def test_underpaint_pulse_is_positive():
    assert scalar_step_reward(_dataset()["underpaint_valid_pulse"]["components"], RewardProfile()) > 0.25


def test_overpaint_pulse_is_negative():
    assert scalar_step_reward(_dataset()["overpaint_pulse"]["components"], RewardProfile()) < -0.05


def test_motion_only_is_nonpositive():
    assert scalar_step_reward(_dataset()["nonzero_motion_without_spray"]["components"], RewardProfile()) <= 0.0


def test_no_footprint_is_nonpositive():
    assert scalar_step_reward(_dataset()["no_footprint_spray"]["components"], RewardProfile()) <= 0.0


def test_premature_exit_is_nonpositive():
    assert scalar_step_reward(_dataset()["low_completion_exit_chasing"]["components"], RewardProfile()) <= 0.0


def test_completed_exit_is_positive_and_bounded():
    profile = RewardProfile()
    contribution = profile.w_exit * _dataset()["high_completion_valid_exit_progress"]["components"]["exit_progress_normalized_gated"]
    assert 0.0 < contribution <= 0.5


def test_stationary_spraying_eventually_turns_negative():
    margins = behavioral_margins(RewardProfile(), _dataset())
    assert margins["stationary_late_nonpositive"] > 0.0
    assert margins["stationary_crosses_negative"] > 0.0


def test_terminal_preference():
    profile = RewardProfile()
    success = scalar_terminal_reward(success=True, safety_failure=False, timeout=False, profile=profile)
    running = scalar_terminal_reward(success=False, safety_failure=False, timeout=False, profile=profile)
    timeout = scalar_terminal_reward(success=False, safety_failure=False, timeout=True, profile=profile)
    failure = scalar_terminal_reward(success=False, safety_failure=True, timeout=False, profile=profile)
    assert success > timeout
    assert failure < running and failure < timeout


def test_profile_perturbations_are_complete_and_feasible():
    variants = profile_perturbations(RewardProfile())
    assert len(variants) == 10
    assert all(profile_feasible(behavioral_margins(profile, _dataset())) for _, profile in variants)


def test_online_offline_scalar_formula_is_exact():
    components = _components(q=0.123, m=-0.234, s=-1.0, e=0.02)
    profile = RewardProfile()
    online = scalar_step_reward(components, profile)
    offline = sum((components[name] * weight for name, weight in zip(
        ELIGIBLE_COMPONENTS,
        (profile.w_quality, profile.w_motion, profile.w_switch, profile.w_exit),
    )))
    assert online == offline


def test_reward_profile_hash_is_deterministic():
    assert reward_profile_hash(RewardProfile(), "scalar") == reward_profile_hash(RewardProfile(), "scalar")


def test_training_guard_refuses_unfrozen_gamma_task_and_trainer():
    with pytest.raises(RuntimeError):
        training_guard(
            reward_profile_frozen=True,
            gamma_frozen=False,
            training_task_profile_frozen=False,
            trainer_config_frozen=False,
        )


def test_contract_declares_no_m6_dependency_and_pending_physical_confirmation():
    payload = scalar_reward_contract_payload(**_contract_kwargs())
    assert "m6" not in str(payload).lower()
    assert payload["gamma_frozen"] is False

