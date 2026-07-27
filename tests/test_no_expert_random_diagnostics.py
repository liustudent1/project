from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from envs.tool_frames import TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.no_expert_observation_contract import OBSERVATION_DIM, OBSERVATION_SCHEMA_HASH
from planning.no_expert_random_diagnostics import (
    DEFAULT_HORIZONS,
    DEFAULT_SEEDS,
    DIAGNOSTIC_SCHEMA_VERSION,
    M71_BINDING_HASH,
    POLICY_DEFINITIONS,
    REWARD_NAMES,
    diagnostic_contract_hash,
    diagnostic_contract_payload,
    empirical_jacobian,
    generate_diagnostic_actions,
    observation_aliasing_audit,
    reward_correlation,
    reward_statistics,
    safety_exploration_metrics,
    training_readiness,
)
from planning.no_expert_region_mdp import PROBLEM_SCHEMA_HASH
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH


ROOT = Path(__file__).resolve().parents[1]


def _payload() -> dict[str, object]:
    return diagnostic_contract_payload(
        binding_hash=M71_BINDING_HASH,
        region_archive_hash="a" * 64,
        robot_usd_hash="b" * 64,
    )


def test_diagnostic_contract_references_frozen_m70_and_m71_hashes() -> None:
    payload = _payload()
    assert payload["schema_version"] == DIAGNOSTIC_SCHEMA_VERSION
    assert payload["m70_problem_hash"] == PROBLEM_SCHEMA_HASH
    assert payload["m70_observation_hash"] == OBSERVATION_SCHEMA_HASH
    assert payload["m70_reward_hash"] == REWARD_SCHEMA_HASH
    assert payload["m71_binding_hash"] == M71_BINDING_HASH
    assert diagnostic_contract_hash(payload) == diagnostic_contract_hash(payload)
    with pytest.raises(ValueError, match="binding hash mismatch"):
        diagnostic_contract_payload(binding_hash="0" * 64, region_archive_hash="a" * 64, robot_usd_hash="b" * 64)


def test_diagnostic_contract_has_minimum_seed_and_horizon_coverage() -> None:
    assert len(DEFAULT_SEEDS) >= 5
    assert len(DEFAULT_HORIZONS) >= 2
    assert min(DEFAULT_HORIZONS) >= 50


def test_three_random_policy_families_and_four_spray_modes_are_defined() -> None:
    families = {item.family for item in POLICY_DEFINITIONS}
    modes = {item.spray_mode for item in POLICY_DEFINITIONS}
    assert families == {"uniform_independent", "gaussian_local", "temporally_correlated"}
    assert modes == {"always_off", "random_switch", "low_frequency_pulse", "short_fixed_pulse"}


@pytest.mark.parametrize("name", [item.name for item in POLICY_DEFINITIONS])
def test_random_policy_seed_is_deterministic_and_bounded(name: str) -> None:
    first = generate_diagnostic_actions(name, 100, 1234)
    second = generate_diagnostic_actions(name, 100, 1234)
    assert first.shape == (100, 6) and first.dtype == np.float32
    assert np.array_equal(first, second)
    assert np.isfinite(first).all() and np.max(np.abs(first)) <= 1.0
    assert set(np.unique(first[:, 5])).issubset({-1.0, 1.0})


def test_random_rollout_actions_change_with_seed_and_do_not_carry_state() -> None:
    first = generate_diagnostic_actions("gaussian_local", 50, 10)
    different = generate_diagnostic_actions("gaussian_local", 50, 11)
    reset_repeat = generate_diagnostic_actions("gaussian_local", 50, 10)
    assert not np.array_equal(first, different)
    assert np.array_equal(first, reset_repeat)


def test_empirical_jacobian_is_finite_and_reports_rank() -> None:
    positive = np.eye(5, dtype=np.float64)
    negative = -positive
    result = empirical_jacobian(positive, negative, 1.0, state_definition=[f"q{i}" for i in range(5)])
    assert result["shape"] == [5, 5]
    assert result["numerical_rank"] == 5
    assert result["condition_number"] == pytest.approx(1.0)
    assert result["finite"] is True


def test_reward_statistics_are_finite_and_complete() -> None:
    values = np.arange(44, dtype=np.float32).reshape(4, len(REWARD_NAMES)) - 10.0
    result = reward_statistics(values)
    assert set(result) == set(REWARD_NAMES)
    for statistics in result.values():
        assert statistics["count"] == 4
        assert all(np.isfinite(value) for value in (statistics["mean"], statistics["std"], statistics["min"], statistics["max"]))


def test_reward_correlation_is_finite_and_symmetric() -> None:
    rng = np.random.default_rng(7)
    result = reward_correlation(rng.normal(size=(64, len(REWARD_NAMES))))
    matrix = np.asarray(result["matrix"])
    assert result["finite"] is True and result["symmetric"] is True
    assert np.allclose(matrix, matrix.T, rtol=0.0, atol=1.0e-12)


def test_observation_aliasing_audit_has_required_outputs() -> None:
    rng = np.random.default_rng(9)
    count = 20
    observation = rng.normal(size=(count, OBSERVATION_DIM)).astype(np.float32)
    result = observation_aliasing_audit(
        observation,
        observation + 0.01,
        rng.normal(size=(count, 6)).astype(np.float32),
        rng.normal(size=(count, 3)).astype(np.float32),
        rng.normal(size=(count, len(REWARD_NAMES))).astype(np.float32),
        np.zeros(count, dtype=np.float32),
        np.zeros(count, dtype=np.bool_),
    )
    assert result["sample_count"] == count
    for key in ("ambiguous_pair_count", "high_dynamic_divergence_count", "high_reward_divergence_count", "high_termination_divergence_count"):
        assert key in result


def test_safety_failure_classification_and_survival_are_explicit() -> None:
    rows = [
        {"collision": True, "survival_steps": 2, "first_failure_step": 1},
        {"joint_limit": True, "survival_steps": 8, "first_failure_step": 7},
    ]
    result = safety_exploration_metrics(rows)
    assert result["rates"]["collision"] == 0.5
    assert result["rates"]["joint_limit"] == 0.5
    assert result["average_survival_steps"] == 5.0


def test_training_readiness_allows_only_blocker_free_diagnostics() -> None:
    clean = training_readiness(
        action_rank=5, zero_response_ratio=0.0, discontinuity=False,
        reward_hacking={}, small_policy_immediate_failure_ratio=0.0,
        severe_aliasing=False, extreme_reward_scale=False, finite=True,
        deposition_once=True, m6_dependency=False,
    )
    blocked = training_readiness(
        action_rank=4, zero_response_ratio=0.0, discontinuity=False,
        reward_hacking={}, small_policy_immediate_failure_ratio=0.0,
        severe_aliasing=False, extreme_reward_scale=False, finite=True,
        deposition_once=True, m6_dependency=False,
    )
    assert clean["recommendation"] == "allow_m73_reward_and_training_readiness_design"
    assert blocked["status"] == "BLOCKED" and "action_controllability" in blocked["blocking_items"]


def test_extreme_reward_scale_is_a_training_readiness_blocker() -> None:
    result = training_readiness(
        action_rank=5, zero_response_ratio=0.0, discontinuity=False,
        reward_hacking={}, small_policy_immediate_failure_ratio=0.0,
        severe_aliasing=False, extreme_reward_scale=True, finite=True,
        deposition_once=True, m6_dependency=False,
    )
    assert result["status"] == "BLOCKED"
    assert result["blockers"]["reward_scale_pathology"] is True


def test_diagnostic_artifacts_are_ineligible_for_bc_or_candidates() -> None:
    semantics = _payload()["artifact_semantics"]
    assert semantics["eligible_for_bc"] is False
    assert semantics["eligible_as_candidate"] is False
    assert semantics["training_started"] is False


def test_physical_confirmation_pending_is_preserved() -> None:
    assert TCP_FRAME_PHYSICAL_CONFIRMATION is False
    assert _payload()["physical_confirmation_pending"] is True


def test_runtime_script_contains_no_training_or_m6_dependency() -> None:
    source = (ROOT / "scripts/run_m72_random_diagnostics.py").read_text(encoding="utf-8")
    assert '"training_started": False' in source
    assert '"optimizer_created": False' in source
    assert '"m6_archive_read": False' in source
    assert '"m6_plan_used": False' in source
    assert '"m6_rollout_used": False' in source
    forbidden = ("scripts/train.py", "rsl_rl.runners", "PPO(", "CandidateWriter(")
    assert not any(token in source for token in forbidden)


def test_runtime_script_covers_reset_sensitivity_hacking_and_repeatability() -> None:
    source = (ROOT / "scripts/run_m72_random_diagnostics.py").read_text(encoding="utf-8")
    for token in (
        "binding.reset()", "scripted_sensitivity_probe", "stationary_spray_on",
        "rapid_spray_switching", "motion_without_spray", "premature_exit_chasing",
        "boundary_camping", "no_footprint_spraying", "bitwise_equal",
    ):
        assert token in source


def test_finalizer_records_application_close_and_error_scan() -> None:
    source = (ROOT / "scripts/finalize_m72_results.py").read_text(encoding="utf-8")
    assert 'checks["error_scan"]' in source
    assert 'checks["application_closed"]' in source
    assert "m72_training_readiness.json" in source
