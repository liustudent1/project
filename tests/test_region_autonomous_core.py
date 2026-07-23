from __future__ import annotations

import torch

from envs.region_autonomous.observations import RegionObservationInput, build_region_observation
from envs.region_autonomous.paint_state import apply_thickness_delta
from envs.region_autonomous.rewards import autonomous_step_reward
from envs.region_autonomous.specs import RegionAutonomousConfig
from envs.region_autonomous.mlp_policy import RegionAutonomousMLP, SharedRegionRepairMLP
from envs.region_autonomous.smoke_env import RegionAutonomousSmokeEnv
from envs.region_autonomous.terminations import evaluate_autonomous_termination


def _observation_input(config: RegionAutonomousConfig) -> RegionObservationInput:
    shape = (config.grid_height, config.grid_width)
    return RegionObservationInput(
        target_mask=torch.ones(shape, dtype=torch.bool),
        forbidden_mask=torch.zeros(shape, dtype=torch.bool),
        thickness=torch.zeros(shape),
        boundary_distance=torch.ones(shape),
        reachability=torch.ones(shape),
        joint_position=torch.zeros(5),
        joint_lower=torch.tensor([-4.3, -2.2, 0.0, -3.14, -3.14]),
        joint_upper=torch.tensor([0.8, 0.6, 0.75, 3.14, 3.14]),
        tcp_local=torch.zeros(3),
        orientation_error=torch.zeros(2),
        scan_direction=torch.tensor([1.0, 0.0]),
        exit_local=torch.zeros((2, 5)),
        exit_mask=torch.ones(2, dtype=torch.bool),
        previous_action=torch.zeros(6),
        spray_on=torch.zeros(1),
        remaining_fraction=torch.ones(1),
    )


def test_minimal_observation_has_no_expert_or_phase_channels() -> None:
    config = RegionAutonomousConfig()
    observation = build_region_observation(
        _observation_input(config),
        target_film=config.target_film,
        minimum_film=config.minimum_film,
        maximum_film=config.maximum_film,
    )
    assert set(observation) == {"grid", "robot"}
    assert observation["grid"].shape == (6, 16, 16)
    assert observation["robot"].shape == (38,)


def test_paint_update_is_independent_from_reward_computation() -> None:
    shape = (4, 4)
    target = torch.ones(shape, dtype=torch.bool)
    forbidden = torch.zeros(shape, dtype=torch.bool)
    before = torch.zeros(shape)
    transition = apply_thickness_delta(
        before,
        torch.full(shape, 0.1),
        target,
        forbidden,
        target_film=1.0,
        maximum_film=1.25,
    )
    assert torch.allclose(before, torch.zeros_like(before))
    assert torch.allclose(transition.after, torch.full(shape, 0.1))
    reward = autonomous_step_reward(
        transition,
        torch.zeros(6),
        torch.zeros(6),
        target_mask=target,
        invalid_action=False,
        qualified_for_exit=False,
        exit_progress=0.0,
        success=False,
    )
    assert reward.item() > 0.0


def test_forbidden_and_cross_region_deposition_are_separate_ratios() -> None:
    thickness = torch.zeros((1, 3))
    target = torch.tensor([[True, False, False]])
    neighbor = torch.tensor([[False, True, False]])
    forbidden = torch.tensor([[False, False, True]])
    transition = apply_thickness_delta(
        thickness,
        torch.tensor([[1.0, 0.2, 0.1]]),
        target,
        forbidden,
        target_film=1.0,
        maximum_film=1.25,
        neighbor_region_mask=neighbor,
        forbidden_cell_threshold=0.05,
    )
    assert torch.isclose(transition.forbidden_deposition_ratio, torch.tensor(0.1))
    assert torch.isclose(
        transition.forbidden_affected_area_ratio, torch.tensor(1.0)
    )
    assert torch.isclose(transition.cross_region_deposition, torch.tensor(0.2))
    assert torch.isclose(
        transition.cross_region_deposition_ratio, torch.tensor(0.2)
    )


def test_success_requires_coverage_gun_off_and_allowed_exit() -> None:
    config = RegionAutonomousConfig()
    thickness = torch.full((4, 4), 1.0)
    core = torch.ones((4, 4), dtype=torch.bool)
    forbidden = torch.zeros((4, 4), dtype=torch.bool)
    exits = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    result = evaluate_autonomous_termination(
        thickness,
        core,
        forbidden,
        torch.zeros(3),
        exits,
        spray_on=False,
        step=100,
        episode_length_steps=config.episode_length_steps,
        minimum_film=config.minimum_film,
        maximum_film=config.maximum_film,
        core_coverage_threshold=config.core_coverage_threshold,
        core_underpaint_limit=config.core_underpaint_limit,
        overpaint_limit=config.overpaint_limit,
        forbidden_cell_threshold=config.forbidden_cell_threshold,
        forbidden_affected_area_limit=config.forbidden_affected_area_limit,
        forbidden_deposition_ratio_limit=config.forbidden_deposition_ratio_limit,
        exit_tolerance_m=config.exit_tolerance_m,
    )
    assert result.success and result.reason == "success"
    spraying = evaluate_autonomous_termination(
        thickness,
        core,
        forbidden,
        torch.zeros(3),
        exits,
        spray_on=True,
        step=100,
        episode_length_steps=config.episode_length_steps,
        minimum_film=config.minimum_film,
        maximum_film=config.maximum_film,
        core_coverage_threshold=config.core_coverage_threshold,
        core_underpaint_limit=config.core_underpaint_limit,
        overpaint_limit=config.overpaint_limit,
        forbidden_cell_threshold=config.forbidden_cell_threshold,
        forbidden_affected_area_limit=config.forbidden_affected_area_limit,
        forbidden_deposition_ratio_limit=config.forbidden_deposition_ratio_limit,
        exit_tolerance_m=config.exit_tolerance_m,
    )
    assert not spraying.done


def test_success_requires_exit_axis_and_configured_streak() -> None:
    config = RegionAutonomousConfig()
    thickness = torch.ones((4, 4))
    core = torch.ones((4, 4), dtype=torch.bool)
    forbidden = torch.zeros((4, 4), dtype=torch.bool)
    exits = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    axes = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    common = dict(
        spray_on=False,
        step=10,
        episode_length_steps=config.episode_length_steps,
        minimum_film=config.minimum_film,
        maximum_film=config.maximum_film,
        core_coverage_threshold=config.core_coverage_threshold,
        core_underpaint_limit=config.core_underpaint_limit,
        overpaint_limit=config.overpaint_limit,
        forbidden_cell_threshold=config.forbidden_cell_threshold,
        forbidden_affected_area_limit=config.forbidden_affected_area_limit,
        forbidden_deposition_ratio_limit=config.forbidden_deposition_ratio_limit,
        exit_tolerance_m=config.exit_tolerance_m,
        allowed_exit_axes=axes,
        exit_direction_tolerance_deg=config.exit_direction_tolerance_deg,
        required_success_steps=3,
    )
    wrong_axis = evaluate_autonomous_termination(
        thickness,
        core,
        forbidden,
        torch.zeros(3),
        exits,
        spray_axis=torch.tensor([0.0, 1.0, 0.0]),
        success_streak=3,
        **common,
    )
    assert not wrong_axis.done
    short_streak = evaluate_autonomous_termination(
        thickness,
        core,
        forbidden,
        torch.zeros(3),
        exits,
        spray_axis=torch.tensor([1.0, 0.0, 0.0]),
        success_streak=2,
        **common,
    )
    assert not short_streak.done
    qualified = evaluate_autonomous_termination(
        thickness,
        core,
        forbidden,
        torch.zeros(3),
        exits,
        spray_axis=torch.tensor([1.0, 0.0, 0.0]),
        success_streak=3,
        **common,
    )
    assert qualified.success


def test_smoke_environment_and_mlp_complete_a_short_rollout() -> None:
    env = RegionAutonomousSmokeEnv()
    policy = RegionAutonomousMLP()
    observation = env.reset()
    for _ in range(8):
        action = policy(observation).squeeze(0)
        result = env.step(action)
        observation = result.observation
    assert observation["grid"].shape == (6, 16, 16)
    assert observation["robot"].shape == (38,)
    assert torch.isfinite(result.reward)


def test_shared_region_repair_policy_has_independent_heads() -> None:
    env = RegionAutonomousSmokeEnv()
    observation = env.reset()
    policy = SharedRegionRepairMLP()
    region_action = policy(observation, repair=False)
    repair_action = policy(observation, repair=True)
    assert region_action.shape == repair_action.shape == (1, 6)
    assert policy.region_head[0].weight.data_ptr() != policy.repair_head[0].weight.data_ptr()
