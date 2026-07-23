import os

import torch
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass

from envs.isaaclab3_compat import torch_view

class Spatial6DOFAction(JointPositionAction):
    """
    全空间 6 自由度相对控制器 (防爆版)：
    前 5 个用于关节步长控制，下发给物理电机。
    第 6 个用于控制喷枪开关，截留在环境逻辑中。
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # 初始化喷枪开关状态 (默认关闭)
        self._env.spray_trigger = torch.zeros(self._env.num_envs, dtype=torch.bool, device=self.device)
        self._env.trajectory_progress_buf = torch.zeros(self._env.num_envs, dtype=torch.long, device=self.device)
        self._env.trajectory_phase_stall_buf = torch.zeros(self._env.num_envs, dtype=torch.long, device=self.device)
        
    @property
    def action_dim(self) -> int:
        return 6 # 强制声明网络输出 6 个维度

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._env.policy_actions = actions
        
        # 提取当前物理关节位置 (安全提取这 5 个关节)
        current_joints = torch_view(
            self._asset.data.joint_pos,
            name="robot.data.joint_pos",
        )[:, self._joint_ids]
        control_actions = actions

        # Phase-based expert tracking: advance only after the robot reaches the
        # current waypoint. This prevents time-indexed targets from running away
        # when the physical robot slows for turns or near joint limits.
        if (
            os.environ.get("PAINTING_ENABLE_PHASE_TRACKING", "0") == "1"
            and hasattr(self._env, "trajectory_tensor")
            and hasattr(self._env, "trajectory_length")
        ):
            phase = self._env.trajectory_progress_buf.clamp(0, self._env.trajectory_length - 1)
            trajectory = self._env.trajectory_tensor.to(self.device)
            tolerances = torch.tensor([0.045, 0.045, 0.035, 0.055, 0.055], device=self.device)
            lookahead = 12
            offsets = torch.arange(lookahead + 1, device=self.device).unsqueeze(0)
            candidate_phase = torch.clamp(
                phase.unsqueeze(1) + offsets,
                max=self._env.trajectory_length - 1,
            )
            candidate_targets = trajectory[candidate_phase]
            candidate_error = torch.max(
                torch.abs((current_joints.unsqueeze(1) - candidate_targets) / tolerances.view(1, 1, -1)),
                dim=2,
            ).values
            nearest_offset = torch.argmin(candidate_error, dim=1)
            nearest_phase = candidate_phase.gather(1, nearest_offset.unsqueeze(1)).squeeze(1)
            current_error = candidate_error[:, 0]
            next_error = candidate_error[:, 1]
            reached = current_error <= 1.0
            passed_target = next_error + 0.05 < current_error
            matched_forward = nearest_phase > phase
            normal_advance = (reached | passed_target | matched_forward) & (phase < self._env.trajectory_length - 1)

            self._env.trajectory_phase_stall_buf = torch.where(
                normal_advance,
                torch.zeros_like(self._env.trajectory_phase_stall_buf),
                self._env.trajectory_phase_stall_buf + 1,
            )
            max_stall = max(1, int(os.environ.get("PAINTING_PHASE_MAX_STALL_STEPS", "6")))
            forced_advance = (
                (self._env.trajectory_phase_stall_buf >= max_stall)
                & (phase < self._env.trajectory_length - 1)
            )
            one_step_phase = torch.clamp(phase + 1, max=self._env.trajectory_length - 1)
            advanced_phase = torch.where(matched_forward, nearest_phase, one_step_phase)
            should_advance = normal_advance | forced_advance
            self._env.trajectory_progress_buf = torch.where(should_advance, advanced_phase, phase)
            self._env.trajectory_phase_stall_buf = torch.where(
                forced_advance,
                torch.zeros_like(self._env.trajectory_phase_stall_buf),
                self._env.trajectory_phase_stall_buf,
            )

        expert_blend = float(os.environ.get("PAINTING_EXPERT_ACTION_BLEND", "0.0"))
        if (
            expert_blend > 0.0
            and hasattr(self._env, "trajectory_tensor")
            and hasattr(self._env, "trajectory_length")
        ):
            expert_blend = max(0.0, min(1.0, expert_blend))
            if hasattr(self._env, "trajectory_progress_buf") and os.environ.get("PAINTING_ENABLE_PHASE_TRACKING", "0") == "1":
                expert_step = self._env.trajectory_progress_buf + 1
            else:
                expert_step = self._env.episode_length_buf
                if hasattr(self._env, "traj_offset_buf"):
                    expert_step = expert_step + self._env.traj_offset_buf
            expert_step = expert_step.clamp(0, self._env.trajectory_length - 1).long()
            expert_target = self._env.trajectory_tensor.to(self.device)[expert_step]
            expert_actions = torch.zeros_like(actions)
            expert_actions[:, :5] = torch.clamp(
                (expert_target - current_joints) / self.cfg.scale,
                min=-1.0,
                max=1.0,
            )
            if hasattr(self._env, "expert_spray_mask"):
                spray_step = expert_step.clamp(0, self._env.expert_spray_mask.shape[0] - 1)
                desired_on = self._env.expert_spray_mask.to(self.device).bool()[spray_step]
                expert_actions[:, 5] = torch.where(
                    desired_on,
                    torch.ones(self._env.num_envs, device=self.device),
                    -torch.ones(self._env.num_envs, device=self.device),
                )
            control_actions = (1.0 - expert_blend) * actions + expert_blend * expert_actions
            self._env.expert_blended_actions = control_actions
        
        # ==========================================
        # 🌟 1. 处理前 5 个维度的关节物理运动
        # ==========================================
        delta_joints = control_actions[:, :5] * self.cfg.scale
        target_joints = current_joints + delta_joints
        
        # 严苛的物理限位防爆锁
        target_joints[:, 0] = torch.clamp(target_joints[:, 0], min=-4.300, max=0.800)
        target_joints[:, 1] = torch.clamp(target_joints[:, 1], min=-2.200, max=0.600)
        target_joints[:, 2] = torch.clamp(target_joints[:, 2], min=0.000, max=0.750)
        target_joints[:, 3] = torch.clamp(target_joints[:, 3], min=-3.14, max=3.14)
        target_joints[:, 4] = torch.clamp(target_joints[:, 4], min=-3.14, max=3.14)
        # Recorder-facing snapshots. These do not alter control behavior.
        self._env.raw_policy_action = actions.detach().clone()
        self._env.command_joint_target = target_joints.detach().clone()
        
        # 🌟 修复：将 5个关节值 和 1个开关值 完美拼合塞进 6 维的箱子！
        self._processed_actions[:, :5] = target_joints
        self._processed_actions[:, 5] = control_actions[:, 5]
        
        # ==========================================
        # 🌟 2. 剥离处理第 6 个维度的逻辑喷枪开关
        # ==========================================
        self._env.spray_command = control_actions[:, 5] > 0.0
        self._env.spray_trigger = self._env.spray_command

    def apply_actions(self):
        # ==========================================
        # 🌟 3. 终极底层拦截
        # 重写底层下发逻辑：只把前 5 维传给底层的 5 个物理关节！
        # 完美防止 Isaac Sim 底层 C++ 引擎报错
        # ==========================================
        self._asset.set_joint_position_target_index(
            target=self._processed_actions[:, :5],
            joint_ids=self._joint_ids,
        )

@configclass
class Spatial6DOFActionCfg(JointPositionActionCfg):
    class_type: type = Spatial6DOFAction
    scale: float = 0.02 # 最大步长
