from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

from envs.gantry_kinematics import JOINT_LIMITS
from envs.isaaclab3_compat import torch_view


class JointDeltaSprayAction(JointPositionAction):
    """Expert-free joint-delta adapter plus one logical spray command."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        env.spray_command = torch.zeros(
            env.num_envs, dtype=torch.bool, device=self.device
        )
        env.spray_request = env.spray_command
        env.spray_trigger = torch.zeros_like(env.spray_command)

    @property
    def action_dim(self) -> int:
        return 6

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != (self._env.num_envs, 6):
            raise ValueError("joint-delta action must have shape [num_envs, 6]")
        bounded = torch.clamp(actions, min=-1.0, max=1.0)
        current = torch_view(
            self._asset.data.joint_pos,
            name="robot.data.joint_pos",
        )[:, self._joint_ids]
        requested = current + bounded[:, :5] * float(self.cfg.scale)
        lower = torch.tensor(
            [JOINT_LIMITS[name][0] for name in self._joint_names],
            dtype=current.dtype,
            device=current.device,
        )
        upper = torch.tensor(
            [JOINT_LIMITS[name][1] for name in self._joint_names],
            dtype=current.dtype,
            device=current.device,
        )
        valid = ((requested >= lower) & (requested <= upper)).all(dim=1)
        target = torch.minimum(torch.maximum(requested, lower), upper)
        self._raw_actions[:] = actions
        self._processed_actions[:, :5] = target
        self._processed_actions[:, 5] = bounded[:, 5]
        self._env.policy_actions = bounded.detach().clone()
        self._env.raw_policy_action = actions.detach().clone()
        self._env.command_joint_target = target.detach().clone()
        self._env.autonomous_action_valid = valid
        self._env.spray_command = bounded[:, 5] > 0.0
        self._env.spray_request = self._env.spray_command
        self._env.spray_trigger = self._env.spray_command

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target_index(
            target=self._processed_actions[:, :5], joint_ids=self._joint_ids
        )


@configclass
class JointDeltaSprayActionCfg(JointPositionActionCfg):
    class_type: type = JointDeltaSprayAction
    scale: float = 0.025
    preserve_order: bool = True
    use_default_offset: bool = False


class AbsoluteJointTargetSprayAction(JointPositionAction):
    """Absolute five-joint position target plus one spray command."""

    @property
    def action_dim(self) -> int:
        return 6

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape[1] != 6:
            raise ValueError("absolute replay action must have shape [num_envs, 6]")
        self._raw_actions[:] = actions
        requested = actions[:, :5]
        lower = torch.tensor(
            [JOINT_LIMITS[name][0] for name in self._joint_names],
            dtype=requested.dtype,
            device=requested.device,
        )
        upper = torch.tensor(
            [JOINT_LIMITS[name][1] for name in self._joint_names],
            dtype=requested.dtype,
            device=requested.device,
        )
        valid = ((requested >= lower) & (requested <= upper)).all(dim=1)
        target = torch.minimum(torch.maximum(requested, lower), upper)
        self._processed_actions[:, :5] = target
        self._processed_actions[:, 5] = actions[:, 5]
        self._env.autonomous_action_valid = valid
        self._env.command_joint_target = target.detach().clone()
        self._env.absolute_replay_command = actions.detach().clone()
        self._env.spray_command = actions[:, 5] > 0.0
        self._env.spray_request = self._env.spray_command
        self._env.spray_trigger = self._env.spray_command

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target_index(
            target=self._processed_actions[:, :5],
            joint_ids=self._joint_ids,
        )


@configclass
class AbsoluteJointTargetSprayActionCfg(JointPositionActionCfg):
    class_type: type = AbsoluteJointTargetSprayAction
    scale: float = 1.0
    preserve_order: bool = True
    use_default_offset: bool = False
