from __future__ import annotations

import torch

from envs.gantry_kinematics import (
    joint_positions_to_nozzle_pose,
    joint_positions_to_nozzle_position,
    joint_positions_to_spray_tcp_pose,
    joint_positions_to_spray_tcp_position,
    quat_rotate,
)
from envs.region_autonomous.action_adapter import (
    ActionState,
    JointDeltaAdapter,
    LocalTaskDeltaAdapter,
    RegionActionContext,
    make_gantry_surface_ik_solver,
)
from envs.region_autonomous.first_task import RectangularRegionTaskSpec


def _context(task: RectangularRegionTaskSpec) -> RegionActionContext:
    return RegionActionContext(
        joint_lower=task.joint_lower,
        joint_upper=task.joint_upper,
        frame_origin=torch.tensor(task.surface_center),
        frame_u=torch.tensor(task.surface_u),
        frame_v=torch.tensor(task.surface_v),
        frame_normal=torch.tensor(task.surface_normal),
        standoff_m=task.standoff_m,
    )


def test_fixed_home_and_entry_are_within_limits_and_have_safe_tcp_clearance() -> None:
    task = RectangularRegionTaskSpec()
    assert task.home_id == "home_zero_candidate"
    assert task.home_status == "provisional"
    home = torch.tensor(task.home_joints)
    entry = task.entry_joints()
    samples = torch.stack([home + fraction * (entry - home) for fraction in torch.linspace(0.0, 1.0, 101)])
    assert torch.all(samples >= task.joint_lower)
    assert torch.all(samples <= task.joint_upper)
    tcp = joint_positions_to_spray_tcp_position(samples)
    surface_y = task.surface_center[1]
    assert torch.min(surface_y - tcp[:, 1]).item() > 0.20


def test_joint_pose_fk_keeps_zero_tool_forward_axis_on_base_x() -> None:
    position, quaternion = joint_positions_to_spray_tcp_pose(torch.zeros((1, 5)))
    assert torch.allclose(
        position,
        joint_positions_to_spray_tcp_position(torch.zeros((1, 5))),
    )
    forward = quat_rotate(quaternion, (1.0, 0.0, 0.0))
    assert torch.allclose(
        forward,
        torch.tensor([[1.0, 0.0, 0.0]]),
        atol=1.0e-6,
    )


def test_legacy_nozzle_fk_aliases_match_canonical_spray_tcp() -> None:
    joints = torch.tensor([[0.1, -0.2, 0.3, 0.4, -0.5]])
    canonical_position, canonical_quaternion = joint_positions_to_spray_tcp_pose(joints)
    legacy_position, legacy_quaternion = joint_positions_to_nozzle_pose(joints)
    assert torch.equal(legacy_position, canonical_position)
    assert torch.equal(legacy_quaternion, canonical_quaternion)
    assert torch.equal(
        joint_positions_to_nozzle_position(joints),
        joint_positions_to_spray_tcp_position(joints),
    )


def test_joint_delta_adapter_clamps_but_reports_joint_limit_violation() -> None:
    task = RectangularRegionTaskSpec()
    context = _context(task)
    adapter = JointDeltaAdapter(0.025)
    state = ActionState(task.entry_joints(), task.spray_tcp_from_surface(task.safe_entry_surface))
    command = adapter.adapt(torch.zeros(6), state, context)
    assert command.valid
    assert torch.allclose(command.joint_target, state.joint_position)
    upper_state = ActionState(task.joint_upper.clone(), state.tcp_local)
    invalid = adapter.adapt(torch.ones(6), upper_state, context)
    assert not invalid.valid
    assert invalid.reason == "joint_limit"
    assert torch.all(invalid.joint_target <= task.joint_upper)


def test_local_task_delta_adapter_uses_continuous_ik_near_safe_entry() -> None:
    task = RectangularRegionTaskSpec()
    context = _context(task)
    entry_q = task.entry_joints()
    entry_tcp = joint_positions_to_spray_tcp_position(entry_q.reshape(1, 5)).reshape(-1)
    state = ActionState(entry_q, entry_tcp)
    adapter = LocalTaskDeltaAdapter(make_gantry_surface_ik_solver())
    zero = adapter.adapt(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -1.0]), state, context)
    assert zero.valid
    assert torch.allclose(zero.joint_target, entry_q, atol=1.0e-5)
    shifted = adapter.adapt(torch.tensor([0.5, 0.0, 0.0, 0.0, 0.0, -1.0]), state, context)
    assert shifted.valid
    shifted_tcp = joint_positions_to_spray_tcp_position(
        shifted.joint_target.reshape(1, 5)
    ).reshape(-1)
    assert torch.isclose(shifted_tcp[0] - entry_tcp[0], torch.tensor(0.005), atol=1.0e-5)


def test_local_task_delta_adapter_reports_ik_failure() -> None:
    task = RectangularRegionTaskSpec()
    context = _context(task)
    state = ActionState(task.entry_joints(), task.spray_tcp_from_surface(task.safe_entry_surface))

    def failed_solver(desired_tcp: torch.Tensor, desired_normal: torch.Tensor, seed: torch.Tensor):
        return seed, False

    command = LocalTaskDeltaAdapter(failed_solver).adapt(torch.zeros(6), state, context)
    assert not command.valid
    assert command.reason == "ik_or_joint_limit"
