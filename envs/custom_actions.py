import torch
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass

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
        
    @property
    def action_dim(self) -> int:
        return 6 # 强制声明网络输出 6 个维度

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._env.policy_actions = actions
        
        # 提取当前物理关节位置 (安全提取这 5 个关节)
        current_joints = self._asset.data.joint_pos[:, self._joint_ids]
        
        # ==========================================
        # 🌟 1. 处理前 5 个维度的关节物理运动
        # ==========================================
        delta_joints = actions[:, :5] * self.cfg.scale
        target_joints = current_joints + delta_joints
        
        # 严苛的物理限位防爆锁
        target_joints[:, 0] = torch.clamp(target_joints[:, 0], min=-4.300, max=0.800)
        target_joints[:, 1] = torch.clamp(target_joints[:, 1], min=-2.200, max=0.600)
        target_joints[:, 2] = torch.clamp(target_joints[:, 2], min=0.000, max=0.750)
        target_joints[:, 3] = torch.clamp(target_joints[:, 3], min=-3.14, max=3.14)
        target_joints[:, 4] = torch.clamp(target_joints[:, 4], min=-3.14, max=3.14)
        
        # 🌟 修复：将 5个关节值 和 1个开关值 完美拼合塞进 6 维的箱子！
        self._processed_actions[:, :5] = target_joints
        self._processed_actions[:, 5] = actions[:, 5]
        
        # ==========================================
        # 🌟 2. 剥离处理第 6 个维度的逻辑喷枪开关
        # ==========================================
        self._env.spray_command = actions[:, 5] > 0.0
        self._env.spray_trigger = self._env.spray_command

    def apply_actions(self):
        # ==========================================
        # 🌟 3. 终极底层拦截
        # 重写底层下发逻辑：只把前 5 维传给底层的 5 个物理关节！
        # 完美防止 Isaac Sim 底层 C++ 引擎报错
        # ==========================================
        self._asset.set_joint_position_target(self._processed_actions[:, :5], joint_ids=self._joint_ids)

@configclass
class Spatial6DOFActionCfg(JointPositionActionCfg):
    class_type: type = Spatial6DOFAction
    scale: float = 0.02 # 最大步长
