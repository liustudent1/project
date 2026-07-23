from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch


@dataclass(frozen=True)
class ActionState:
    joint_position: torch.Tensor
    tcp_local: torch.Tensor
    spray_on: bool = False


@dataclass(frozen=True)
class RegionActionContext:
    joint_lower: torch.Tensor
    joint_upper: torch.Tensor
    frame_origin: torch.Tensor
    frame_u: torch.Tensor
    frame_v: torch.Tensor
    frame_normal: torch.Tensor
    standoff_m: float


@dataclass(frozen=True)
class ActionCommand:
    joint_target: torch.Tensor
    spray_command: torch.Tensor
    valid: bool
    reason: str = ""
    desired_tcp_local: torch.Tensor | None = None


class ActionAdapter(Protocol):
    def adapt(self, action: torch.Tensor, state: ActionState, context: RegionActionContext) -> ActionCommand: ...


class JointDeltaAdapter:
    def __init__(self, joint_delta_scale: torch.Tensor | float = 0.025) -> None:
        self.joint_delta_scale = joint_delta_scale

    def adapt(self, action: torch.Tensor, state: ActionState, context: RegionActionContext) -> ActionCommand:
        if action.shape[-1] != 6:
            raise ValueError("joint_delta action must contain five joint channels and one spray channel")
        bounded = torch.clamp(action, -1.0, 1.0)
        scale = torch.as_tensor(
            self.joint_delta_scale, dtype=state.joint_position.dtype, device=state.joint_position.device
        )
        target = state.joint_position + bounded[:5] * scale
        valid = bool(torch.all(target >= context.joint_lower).item() and torch.all(target <= context.joint_upper).item())
        if not valid:
            target = torch.minimum(torch.maximum(target, context.joint_lower), context.joint_upper)
        return ActionCommand(target, bounded[5], valid, "" if valid else "joint_limit")


IkSolver = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, bool]]


class LocalTaskDeltaAdapter:
    def __init__(
        self,
        ik_solver: IkSolver,
        translation_scale_m: float = 0.010,
        rotation_scale_rad: float = 0.035,
    ) -> None:
        self.ik_solver = ik_solver
        self.translation_scale_m = float(translation_scale_m)
        self.rotation_scale_rad = float(rotation_scale_rad)

    def adapt(self, action: torch.Tensor, state: ActionState, context: RegionActionContext) -> ActionCommand:
        if action.shape[-1] != 6:
            raise ValueError("local_task_delta action must contain u/v/d/alpha/beta/spray")
        bounded = torch.clamp(action, -1.0, 1.0)
        delta = bounded[:3] * self.translation_scale_m
        desired_tcp = (
            state.tcp_local
            + delta[0] * context.frame_u
            + delta[1] * context.frame_v
            + delta[2] * context.frame_normal
        )
        alpha_beta = bounded[3:5] * self.rotation_scale_rad
        desired_normal = (
            context.frame_normal
            + torch.tan(alpha_beta[0]) * context.frame_u
            + torch.tan(alpha_beta[1]) * context.frame_v
        )
        desired_normal = desired_normal / torch.clamp(torch.linalg.vector_norm(desired_normal), min=1.0e-8)
        joints, solved = self.ik_solver(desired_tcp, desired_normal, state.joint_position)
        within_limits = bool(
            solved
            and torch.all(joints >= context.joint_lower).item()
            and torch.all(joints <= context.joint_upper).item()
        )
        return ActionCommand(
            joints if within_limits else state.joint_position,
            bounded[5],
            within_limits,
            "" if within_limits else "ik_or_joint_limit",
            desired_tcp,
        )


def make_gantry_surface_ik_solver() -> IkSolver:
    from envs.gantry_kinematics import surface_targets_to_joints

    def solve(desired_tcp: torch.Tensor, desired_normal: torch.Tensor, seed: torch.Tensor) -> tuple[torch.Tensor, bool]:
        try:
            result = surface_targets_to_joints(
                desired_tcp.reshape(1, 3),
                desired_normal.reshape(1, 3),
                positions_are="nozzle",
            ).reshape(-1)
        except (RuntimeError, ValueError):
            return seed, False
        if not torch.all(torch.isfinite(result)):
            return seed, False
        return result.to(dtype=seed.dtype, device=seed.device), True

    return solve
