# ==============================================================================
# 训练主脚本 (Train Script)
# 驱动 5 自由度机器人进行 PPO 强化学习，结合 LfD (从示教中学习) 机制
# ==============================================================================

import sys
import os
import argparse
import glob
import shutil
import math
from collections import OrderedDict

# ==========================================
# 1. 路径挂载：将根目录 D:\arm_project 加入系统路径
# 因为文件在 scripts/ 中，上一级 (..) 即为根目录
# ==========================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# ==========================================
# 2. 引擎初始化 (⚠️ 极其重要：必须在导入 torch 和 envs 之前！)
# ==========================================
from isaaclab.app import AppLauncher

# 解析命令行参数并启动 Omniverse 引擎
parser = argparse.ArgumentParser(description="训练 5 自由度工业喷涂机器人")
parser.add_argument("--max_iterations", type=int, default=None,
                    help="覆盖默认训练代数。用于快速测试 (如 --max_iterations 10)")
parser.add_argument("--save_interval", type=int, default=None,
                    help="覆盖 PPO checkpoint 保存间隔。短程保护性训练建议 5。")
parser.add_argument("--block", type=str, default=None,
                    help="动态工件 block 名称 (支持 global_meta.json 分层训练)")
parser.add_argument("--num_envs", type=int, default=8192,
                    help="并行环境数量。默认 8192；显存或效率不稳时可降到 4096/2048/1024。")
parser.add_argument("--train_mode", choices=["fresh", "latest", "select"], default="fresh",
                    help="训练模式: fresh=新训练, latest=从最新存档续训, select=配合 --resume_index 选择历史目录。")
parser.add_argument("--resume_index", type=int, default=None,
                    help="当 --train_mode select 时，选择历史训练目录编号。")
parser.add_argument("--resume_path", type=str, default=None,
                    help="直接指定 model_*.pt 存档续训，优先级高于 --train_mode。")
parser.add_argument("--reset_action_noise_std", type=float, default=None,
                    help="加载存档后重置策略动作噪声标准差，用于迁移到新板材时恢复探索。")
parser.add_argument("--min_action_noise_std", type=float, default=1e-4,
                    help="训练时夹紧策略动作噪声 std 的正数下限，避免低噪声微调时 Normal(std<0) 崩溃。")
parser.add_argument("--freeze_action_noise_std", action="store_true",
                    help="冻结策略动作噪声 std 参数。用于几乎确定性的保护性微调。")
parser.add_argument("--learning_rate", type=float, default=None,
                    help="覆盖 PPO 学习率。小范围续训建议 5e-5 或更低。")
parser.add_argument("--entropy_coef", type=float, default=None,
                    help="覆盖 PPO entropy 系数。小范围续训建议 0 到 0.0002。")
parser.add_argument("--desired_kl", type=float, default=None,
                    help="覆盖 PPO adaptive schedule 的 desired KL。小范围续训建议 0.003 到 0.006。")
parser.add_argument("--clip_param", type=float, default=None,
                    help="覆盖 PPO clip 范围。保护性微调建议 0.03 到 0.08。")
parser.add_argument("--num_learning_epochs", type=int, default=None,
                    help="覆盖每轮 PPO 学习 epoch。保护性微调建议 1。")
parser.add_argument("--num_mini_batches", type=int, default=None,
                    help="覆盖每轮 mini-batch 数。保护性微调建议 16 或 32。")
parser.add_argument("--reset_optimizer_state", action="store_true",
                    help="续训加载 checkpoint 后清空优化器动量，避免旧 Adam 状态把好策略推离当前小步微调目标。")
parser.add_argument("--paint_deposit_rate", type=float, default=None,
                    help="覆盖喷涂沉积率。工艺降流量/加快喷涂实验建议 0.055 到 0.065。")
parser.add_argument("--paint_deposit_rate_randomization", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                    help="每个 episode 随机喷涂沉积率，用于训练喷枪参数鲁棒性，例如 0.055 0.075。")
parser.add_argument("--spray_cone_half_angle_deg", type=float, default=None,
                    help="覆盖物理喷锥半角，影响实际沉积 footprint 和完整足迹内含判断。")
parser.add_argument("--spray_profile_sigma_factor", type=float, default=None,
                    help="喷幅高斯轮廓 sigma/radius。默认不覆盖；0 表示旧的均匀圆盘沉积，建议先试 0.45。")
parser.add_argument("--spray_profile_sigma_randomization", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                    help="每个 episode 随机喷幅轮廓 sigma/radius，例如 0.40 0.55。")
parser.add_argument("--good_alignment_deg", type=float, default=None,
                    help="覆盖喷枪优选对齐角度阈值。默认约 7 度；姿态收紧实验可用 2.5-3.0。")
parser.add_argument("--min_effective_alignment_deg", type=float, default=None,
                    help="覆盖有效喷涂最大角度阈值。默认约 10 度；通常应比 good_alignment_deg 宽。")
parser.add_argument("--spray_alignment_weight", type=float, default=None,
                    help="覆盖喷枪法向对齐奖励权重。默认 250；严格姿态实验可试 800-1200。")
parser.add_argument("--forbidden_overspray_penalty", type=float, default=None,
                    help="喷幅落到板外/禁喷区时的惩罚。分块喷涂安全实验可试 4-10。")
parser.add_argument("--require_contained_footprint", action="store_true",
                    help="要求完整喷幅足迹都落在当前板面内，否则该步喷涂判为无效。")
parser.add_argument("--footprint_containment_margin", type=float, default=None,
                    help="完整喷幅足迹内收安全余量，单位 m。默认 0。")
parser.add_argument("--cell_centered_paint_grid", action="store_true",
                    help="使用有限面积单元中心评估漆膜，避免把精确几何边界端点当作完整网格单元。")
parser.add_argument("--edge_low_reward_band_fraction", type=float, default=None,
                    help="边缘低价值带宽度，按喷幅半径比例。0.5 表示半个喷幅半径。")
parser.add_argument("--edge_reward_scale", type=float, default=None,
                    help="边缘低价值带内的覆盖奖励倍率。0 表示不给覆盖分，0.2 表示少量给分。")
parser.add_argument("--enable_phase_tracking", action="store_true",
                    help="按实际航点到达情况推进专家轨迹相位，避免时间索引在换向减速时跑离机器人。")
parser.add_argument("--phase_max_stall_steps", type=int, default=None,
                    help="相位最多允许停滞的环境步数，超过后强制前进一帧，避免喷涂 ON 航点死锁。")
parser.add_argument("--speed_compensated_deposit", action="store_true",
                    help="按实际 TCP 移动距离调节每步沉积，降低低速和驻留位置的局部堆漆。")
parser.add_argument("--enable_process_obs", action="store_true",
                    help="把喷枪工艺参数加入观测。会改变观测维度，不能直接加载旧 87 维 checkpoint。")
parser.add_argument("--enable_surface_geometry_obs", action="store_true",
                    help="加入局部法向、主曲率、边界距离和目标速度等 9 维曲面状态。")
parser.add_argument("--disable_invalid_spray_termination", action="store_true",
                    help="关闭 invalid_spray 硬终止，仅保留惩罚项。曲面迁移暖启动时用于避免早期样本被截断。")
parser.add_argument("--invalid_spray_grace_steps", type=int, default=None,
                    help="覆盖 invalid_spray 终止前允许连续无效喷涂的步数。")
parser.add_argument("--invalid_spray_termination_alignment_deg", type=float, default=None,
                    help="覆盖 invalid_spray 终止用的最大允许夹角，单位度。")
parser.add_argument("--tcp_speed_weight", type=float, default=None,
                    help="启用并设置 TCP 速度跟踪奖励权重；曲面课程可试 250-500。默认 0 不启用。")
parser.add_argument("--expert_action_blend", type=float, default=None,
                    help="将专家相对动作按比例混入实际执行动作。0=关闭；曲面迁移教师牵引阶段可试 0.3-0.8。")
parser.add_argument("--expert_action_weight", type=float, default=None,
                    help="覆盖专家动作模仿奖励权重。曲面迁移教师牵引阶段可试 3000-6000。")
parser.add_argument("--expert_rotary_action_weight", type=float, default=None,
                    help="覆盖专家动作模仿内部的旋转关节误差权重。")
parser.add_argument("--expert_spray_action_weight", type=float, default=None,
                    help="覆盖专家动作模仿内部的喷枪开关误差权重。")
parser.add_argument("--expert_action_error_penalty", type=float, default=None,
                    help="覆盖 raw policy 动作偏离专家动作的直接惩罚强度。")
parser.add_argument("--bc_warmup_steps", type=int, default=0,
                    help="PPO 前执行多少步在线专家动作行为克隆 warmup。默认 0 关闭。")
parser.add_argument("--bc_warmup_lr", type=float, default=1e-4,
                    help="行为克隆 warmup 的 actor 学习率。")
parser.add_argument("--bc_warmup_log_interval", type=int, default=50,
                    help="行为克隆 warmup 的终端日志间隔。")
parser.add_argument("--bc_warmup_save", action="store_true",
                    help="行为克隆 warmup 后保存 model_bc_warmup.pt，便于单独 replay 检查。")
parser.add_argument("--bc_safe_spray_targets", action="store_true",
                    help="BC warmup 中喷枪目标同时受当前足迹安全门约束，避免策略在未到安全位置时提前开枪。")
parser.add_argument("--bc_safe_spray_margin", type=float, default=None,
                    help="BC safe spray target 使用的足迹安全余量，单位 m。默认跟随 --footprint_containment_margin；不再额外内收。")
parser.add_argument("--bc_warmup_replay_passes", type=int, default=0,
                    help="BC 在线 warmup 后，对收集到的轨迹观测/专家动作再随机重放训练几轮，降低首行/早期状态遗忘。")
parser.add_argument("--bc_warmup_replay_envs", type=int, default=8,
                    help="每个 BC step 存入 replay 的环境样本数。小值即可覆盖轨迹阶段，避免占用过多内存。")
parser.add_argument("--bc_warmup_replay_batch_size", type=int, default=512,
                    help="BC replay pass 的 minibatch 大小。")
parser.add_argument("--bc_spray_on_sample_weight", type=float, default=1.0,
                    help="BC 中喷涂 ON 样本的额外权重。用于防止入口/边缘喷涂样本被长轨迹平均掉。")
parser.add_argument("--bc_spray_head_only", action="store_true",
                    help="BC 仅更新 actor 最后一层的喷枪输出行，冻结共享层和运动输出，避免开关校正破坏已有轨迹。")
parser.add_argument("--bc_motion_head_only", action="store_true",
                    help="BC 仅更新 actor 最后一层的运动输出行，冻结共享层和喷枪输出，避免局部轨迹校正破坏开关策略。")
parser.add_argument("--bc_motion_head_dims", type=int, nargs="+", default=None,
                    help="配合 --bc_motion_head_only 只训练指定运动动作维，范围 0-4；默认训练全部五个运动维。")
parser.add_argument("--bc_spray_transition_window", type=int, default=0,
                    help="BC 中围绕专家喷枪 ON/OFF 切换点加权的前后窗口步数。0 表示只加权切换点相邻样本。")
parser.add_argument("--bc_spray_transition_weight", type=float, default=1.0,
                    help="BC 中专家喷枪 ON/OFF 切换窗口的样本权重。1 表示关闭切换加权。")
parser.add_argument("--bc_entry_focus_fraction", type=float, default=0.0,
                    help="BC 中轨迹前多少比例视为入口重点段。0 表示关闭入口加权。")
parser.add_argument("--bc_entry_focus_weight", type=float, default=1.0,
                    help="BC 入口重点段样本权重。通常配合 --bc_entry_focus_fraction 使用。")
parser.add_argument("--bc_policy_rollin_start_step", type=int, default=-1,
                    help="BC 到达该 step 后，用当前策略动作少量推进机器人位置以降低协变量偏移。负数关闭。")
parser.add_argument("--bc_policy_rollin_blend", type=float, default=0.0,
                    help="BC policy roll-in 的位置动作混合比例。0=纯专家推进，1=纯策略推进；喷枪仍使用专家目标。")
parser.add_argument("--bc_recovery_motion_weight", type=float, default=1.0,
                    help="当专家应喷但当前足迹无效时，额外放大运动动作监督权重，帮助策略从入口/边缘偏差恢复。")
parser.add_argument("--bc_u_min_focus_band", type=float, default=0.0,
                    help="BC 中对专家目标靠近 u_min 左边界的样本加权，单位 m。0 表示关闭。")
parser.add_argument("--bc_u_min_focus_weight", type=float, default=1.0,
                    help="BC u_min 左边界样本的运动动作监督权重。")
parser.add_argument("--expand_observation_resume", action="store_true",
                    help="当观测维度增加时，将旧 checkpoint 第一层权重复制到新网络，新增观测列置零。")
parser.add_argument("--allow_diagnostic_training", action="store_true",
                    help="允许训练 diagnostic_only 或低曲率多模块诊断课程。默认禁止，防止误训人工接缝。")
parser.add_argument("--partition_curvature_range_threshold", type=float, default=0.02,
                    help="训练前分区保护：曲率 range 低于该值且存在多模块时，默认判定应合并。")
parser.add_argument("--partition_curvature_std_threshold", type=float, default=0.005,
                    help="训练前分区保护：曲率 std 低于该值且存在多模块时，默认判定应合并。")
parser.add_argument("--start_sub_index", type=int, default=0,
                    help="分层训练时从第几个子模块开始，0=从第一个开始。用于崩溃后从 var_01 等位置续跑。")
parser.add_argument("--episode_length_s", type=float, default=None,
                    help="覆盖 episode 时长秒数。默认 36s/1800 步；大板长轨迹可用 48s/2400 步或 60s/3000 步。")
parser.add_argument("--log_dir", type=str, default=None,
                    help="指定日志目录。fresh 时可指定新目录，续训时默认使用存档所在目录。")
parser.add_argument("--interactive", action="store_true",
                    help="启用旧版交互式选择训练模式。默认关闭，便于批量训练。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.bc_spray_head_only and args_cli.bc_motion_head_only:
    raise ValueError("--bc_spray_head_only 与 --bc_motion_head_only 不能同时启用。")
if args_cli.bc_motion_head_dims is not None:
    invalid_motion_dims = [dim for dim in args_cli.bc_motion_head_dims if dim < 0 or dim > 4]
    if invalid_motion_dims:
        raise ValueError(f"--bc_motion_head_dims 仅接受 0-4，收到: {invalid_motion_dims}")
    if not args_cli.bc_motion_head_only:
        raise ValueError("--bc_motion_head_dims 需要同时启用 --bc_motion_head_only。")
print(
    "[INFO] train.py 参数已解析: "
    f"block={args_cli.block}, num_envs={args_cli.num_envs}, "
    f"max_iterations={args_cli.max_iterations}, bc_warmup_steps={args_cli.bc_warmup_steps}, "
    f"log_dir={args_cli.log_dir}",
    flush=True,
)
if args_cli.paint_deposit_rate is not None:
    os.environ["PAINT_DEPOSIT_RATE"] = str(float(args_cli.paint_deposit_rate))
if args_cli.paint_deposit_rate_randomization is not None:
    lo, hi = args_cli.paint_deposit_rate_randomization
    os.environ["PAINT_DEPOSIT_RATE_MIN"] = str(float(lo))
    os.environ["PAINT_DEPOSIT_RATE_MAX"] = str(float(hi))
if args_cli.spray_cone_half_angle_deg is not None:
    os.environ["SPRAY_CONE_HALF_ANGLE_DEG"] = str(float(args_cli.spray_cone_half_angle_deg))
if args_cli.spray_profile_sigma_factor is not None:
    os.environ["SPRAY_PROFILE_SIGMA_FACTOR"] = str(float(args_cli.spray_profile_sigma_factor))
if args_cli.spray_profile_sigma_randomization is not None:
    lo, hi = args_cli.spray_profile_sigma_randomization
    os.environ["SPRAY_PROFILE_SIGMA_FACTOR_MIN"] = str(float(lo))
    os.environ["SPRAY_PROFILE_SIGMA_FACTOR_MAX"] = str(float(hi))
if args_cli.good_alignment_deg is not None:
    os.environ["PAINTING_GOOD_ALIGNMENT_DEG"] = str(float(args_cli.good_alignment_deg))
if args_cli.min_effective_alignment_deg is not None:
    os.environ["PAINTING_MIN_EFFECTIVE_ALIGNMENT_DEG"] = str(float(args_cli.min_effective_alignment_deg))
if args_cli.spray_alignment_weight is not None:
    os.environ["PAINTING_SPRAY_ALIGNMENT_WEIGHT"] = str(float(args_cli.spray_alignment_weight))
if args_cli.forbidden_overspray_penalty is not None:
    os.environ["PAINTING_FORBIDDEN_OVERSPRAY_PENALTY"] = str(float(args_cli.forbidden_overspray_penalty))
if args_cli.require_contained_footprint:
    os.environ["PAINTING_REQUIRE_CONTAINED_FOOTPRINT"] = "1"
if args_cli.footprint_containment_margin is not None:
    os.environ["PAINTING_FOOTPRINT_CONTAINMENT_MARGIN"] = str(float(args_cli.footprint_containment_margin))
if args_cli.cell_centered_paint_grid:
    os.environ["PAINTING_CELL_CENTERED_GRID"] = "1"
if args_cli.edge_low_reward_band_fraction is not None:
    os.environ["PAINTING_EDGE_LOW_REWARD_BAND_FRACTION"] = str(float(args_cli.edge_low_reward_band_fraction))
if args_cli.edge_reward_scale is not None:
    os.environ["PAINTING_EDGE_REWARD_SCALE"] = str(float(args_cli.edge_reward_scale))
if args_cli.enable_phase_tracking:
    os.environ["PAINTING_ENABLE_PHASE_TRACKING"] = "1"
if args_cli.phase_max_stall_steps is not None:
    os.environ["PAINTING_PHASE_MAX_STALL_STEPS"] = str(max(1, int(args_cli.phase_max_stall_steps)))
if args_cli.speed_compensated_deposit:
    os.environ["PAINTING_SPEED_COMPENSATED_DEPOSIT"] = "1"
if args_cli.enable_process_obs:
    os.environ["PAINTING_ENABLE_PROCESS_OBS"] = "1"
if args_cli.enable_surface_geometry_obs:
    os.environ["PAINTING_ENABLE_SURFACE_GEOMETRY_OBS"] = "1"
if args_cli.disable_invalid_spray_termination:
    os.environ["PAINTING_DISABLE_INVALID_SPRAY_TERMINATION"] = "1"
if args_cli.invalid_spray_grace_steps is not None:
    os.environ["PAINTING_INVALID_SPRAY_GRACE_STEPS"] = str(max(1, int(args_cli.invalid_spray_grace_steps)))
if args_cli.invalid_spray_termination_alignment_deg is not None:
    os.environ["PAINTING_INVALID_SPRAY_TERMINATION_ALIGNMENT_DEG"] = str(float(args_cli.invalid_spray_termination_alignment_deg))
if args_cli.tcp_speed_weight is not None:
    os.environ["PAINTING_TCP_SPEED_WEIGHT"] = str(float(args_cli.tcp_speed_weight))
if args_cli.expert_action_blend is not None:
    os.environ["PAINTING_EXPERT_ACTION_BLEND"] = str(max(0.0, min(1.0, float(args_cli.expert_action_blend))))
if args_cli.expert_action_weight is not None:
    os.environ["PAINTING_EXPERT_ACTION_WEIGHT"] = str(float(args_cli.expert_action_weight))
if args_cli.expert_rotary_action_weight is not None:
    os.environ["PAINTING_EXPERT_ROTARY_ACTION_WEIGHT"] = str(float(args_cli.expert_rotary_action_weight))
if args_cli.expert_spray_action_weight is not None:
    os.environ["PAINTING_EXPERT_SPRAY_ACTION_WEIGHT"] = str(float(args_cli.expert_spray_action_weight))
if args_cli.expert_action_error_penalty is not None:
    os.environ["PAINTING_EXPERT_ACTION_ERROR_PENALTY"] = str(float(args_cli.expert_action_error_penalty))
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ==========================================
# 3. 导入核心计算库与环境配置 (引擎启动后才能安全导入)
# ==========================================
import torch
from datetime import datetime

# 明确从根目录下的 envs 文件夹导入你的配置类
from envs.env_cfg import PaintingEnvCfg, PaintingSceneCfg, build_dynamic_board_constants

# 导入 Isaac Lab 和 RL 框架库
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner


def get_ppo_cfg():
    """统一的 PPO 配置。

    分层训练和静态/单块训练共用同一份配置，避免不同脚本分支悄悄漂移。
    """
    learning_rate = 2e-4 if args_cli.learning_rate is None else float(args_cli.learning_rate)
    entropy_coef = 0.001 if args_cli.entropy_coef is None else float(args_cli.entropy_coef)
    desired_kl = 0.01 if args_cli.desired_kl is None else float(args_cli.desired_kl)
    clip_param = 0.2 if args_cli.clip_param is None else float(args_cli.clip_param)
    num_learning_epochs = 5 if args_cli.num_learning_epochs is None else int(args_cli.num_learning_epochs)
    num_mini_batches = 8 if args_cli.num_mini_batches is None else int(args_cli.num_mini_batches)
    return {
        "seed": 42,
        "num_steps_per_env": 100,
        "max_iterations": 1500,
        "save_interval": 50 if args_cli.save_interval is None else max(1, int(args_cli.save_interval)),
        "experiment_name": "painting_robot",
        "empirical_normalization": False,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "runner": {
            "run_name": "painting_robot_v1",
            "experiment_name": "painting_robot",
        },
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 1.0,
            "activation": "elu",
            "actor_hidden_dims": [256, 128, 128],
            "critic_hidden_dims": [256, 128, 128],
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": clip_param,
            "entropy_coef": entropy_coef,
            "num_learning_epochs": num_learning_epochs,
            "num_mini_batches": num_mini_batches,
            "learning_rate": learning_rate,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": desired_kl,
            "max_grad_norm": 1.0,
        },
    }


def resolve_waypoint_path(block_ref: str | None = None) -> str:
    """按优先级寻找 ACO 航点文件。"""
    candidates = []
    if block_ref:
        candidates.append(os.path.join(PROJECT_ROOT, "data", "blocks", block_ref, "optimized_aco_waypoints.pt"))
    candidates.append(os.path.join(PROJECT_ROOT, "data", "optimized_aco_waypoints.pt"))
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("找不到 ACO 航点文件，已检查:\n" + "\n".join(candidates))


def attach_waypoints(env, block_ref: str | None = None):
    """把空间专家航点挂到 env 上，供路径追踪奖励和 look-ahead 观测使用。"""
    expert_path = resolve_waypoint_path(block_ref)
    expert_dict = torch.load(expert_path, map_location=env.device)
    env.expert_positions = expert_dict["positions"]
    if "normals" in expert_dict:
        env.expert_normals = expert_dict["normals"]
    if "spray_mask" in expert_dict:
        env.expert_spray_mask = expert_dict["spray_mask"].to(env.device).bool()
        print(f"          喷枪工艺掩码: on={int(env.expert_spray_mask.sum().item())}/{env.expert_spray_mask.numel()}")
    optional_fields = {
        "surface_points": "expert_surface_points",
        "principal_curvatures": "expert_principal_curvatures",
        "boundary_distance": "expert_boundary_distance",
        "target_speed": "expert_target_speed",
        "region_type": "expert_region_type",
    }
    for source_name, env_name in optional_fields.items():
        if source_name in expert_dict:
            setattr(env, env_name, expert_dict[source_name].to(env.device))
    print(f"[SUCCESS] ACO 专家航点已注入: {expert_path}")
    print(f"          航点数: {env.expert_positions.shape[0]}")
    return expert_path


def _waypoint_curvature_summary(waypoints: dict) -> dict | None:
    curvatures = waypoints.get("principal_curvatures")
    if curvatures is None:
        radius = waypoints.get("radius")
        if radius:
            values = torch.tensor([1.0 / float(radius)], dtype=torch.float32)
        else:
            return None
    else:
        curvatures = torch.as_tensor(curvatures, dtype=torch.float32)
        values = torch.max(torch.abs(curvatures), dim=-1).values
    return {
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "range": float((values.max() - values.min()).item()),
        "std": float(values.std(unbiased=False).item()) if values.numel() > 1 else 0.0,
    }


def _waypoint_module_count(waypoints: dict) -> int:
    module_id = waypoints.get("module_id")
    if module_id is None:
        return 1
    return int(torch.unique(torch.as_tensor(module_id)).numel())


def validate_block_training_allowed(block_ref: str | None):
    """Guard against training diagnostic or artificial same-curvature splits."""
    if not block_ref or args_cli.allow_diagnostic_training:
        return

    block_dir = os.path.join(PROJECT_ROOT, "data", "blocks", block_ref)
    info_path = os.path.join(block_dir, "block_info.json")
    waypoint_path = os.path.join(block_dir, "optimized_aco_waypoints.pt")
    info = {}
    if os.path.exists(info_path):
        import json

        with open(info_path, encoding="utf-8") as stream:
            info = json.load(stream)
    if info.get("diagnostic_only", False):
        reason = info.get("diagnostic_reason", "")
        raise RuntimeError(
            f"拒绝训练 diagnostic_only 课程: {block_ref}\n"
            f"原因: {reason}\n"
            "该课程只用于诊断/反例，不应进入 BC/PPO。若确认要绕过，添加 --allow_diagnostic_training。"
        )
    if not os.path.exists(waypoint_path):
        return
    waypoints = torch.load(waypoint_path, map_location="cpu")
    modules = _waypoint_module_count(waypoints)
    summary = _waypoint_curvature_summary(waypoints)
    if summary is None:
        return
    low_variation = (
        summary["range"] <= float(args_cli.partition_curvature_range_threshold)
        and summary["std"] <= float(args_cli.partition_curvature_std_threshold)
    )
    if modules > 1 and low_variation:
        raise RuntimeError(
            f"拒绝训练低曲率多模块课程: {block_ref}\n"
            f"模块数={modules}, curvature range={summary['range']:.6f}, std={summary['std']:.6f}\n"
            "判断: MERGE_RECOMMENDED。同一低曲率连续区域应合并为连续 raster，不应训练人工接缝。"
        )


def attach_rsi_trajectories(env, block_ref: str | None = None):
    """加载 RSI 关节空间专家轨迹；没有文件时使用零轨迹占位，保证环境可启动。"""
    candidates = []
    if block_ref:
        candidates.append(os.path.join(PROJECT_ROOT, "data", "blocks", block_ref, "expert_trajectories.pt"))
        candidates.append(os.path.join(PROJECT_ROOT, "data", "blocks", block_ref, "expert_trajectory.pt"))
    candidates.append(os.path.join(PROJECT_ROOT, "data", "expert_trajectories.pt"))
    candidates.append(os.path.join(PROJECT_ROOT, "data", "expert_trajectory.pt"))

    loaded = None
    loaded_path = None
    for path in candidates:
        if os.path.exists(path):
            loaded = torch.load(path, map_location=env.device)
            loaded_path = path
            break

    if loaded is None:
        print("[WARN] 未找到 RSI 轨迹，使用 5 关节全零占位轨迹。")
        env.expert_trajectories = {
            "sweep_x": torch.zeros(300, 5, device=env.device),
            "sweep_zigzag": torch.zeros(300, 5, device=env.device),
        }
    elif isinstance(loaded, dict):
        env.expert_trajectories = {name: traj.to(env.device) for name, traj in loaded.items()}
        print(f"[INFO] RSI 多轨迹已加载: {loaded_path}")
    else:
        env.expert_trajectories = {"default": loaded.to(env.device)}
        print(f"[INFO] RSI 单轨迹已加载: {loaded_path}")

    first_key = list(env.expert_trajectories.keys())[0]
    env.trajectory_tensor = env.expert_trajectories[first_key]
    env.trajectory_length = env.trajectory_tensor.shape[0]
    env.traj_offset_buf = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    print(f"[INFO] 初始活跃轨迹: '{first_key}'，总帧数: {env.trajectory_length}")


def make_env_cfg(block_ref: str | None = None, num_envs: int = 4096) -> PaintingEnvCfg:
    """创建静态或动态工件环境配置。block_ref=None 表示静态板材。"""
    env_cfg = PaintingEnvCfg()
    if block_ref:
        env_cfg.scene = PaintingSceneCfg.build_dynamic(block_name=block_ref, num_envs=num_envs)
    env_cfg.scene.num_envs = num_envs
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = float(args_cli.episode_length_s)
    return env_cfg


def inject_scene_metadata(env, block_ref: str | None = None):
    """把动态工件常量挂到运行时 env，供奖励/观测读取。"""
    if block_ref:
        env.board_constants = build_dynamic_board_constants(block_ref)
        print(f"[INFO] 动态表面参数已注入: "
              f"extent_u={env.board_constants['extent_u']:.3f}, "
              f"extent_v={env.board_constants['extent_v']:.3f}, "
              f"center={env.board_constants['surface_center']}, "
              f"normal={env.board_constants['surface_normal']}")


def list_training_runs():
    """Return training directories and their latest model, newest directory last."""
    pattern = os.path.join("logs", "painting_robot_*")
    runs = []
    for log_path in sorted(glob.glob(pattern)):
        model_files = glob.glob(os.path.join(log_path, "**", "model_*.pt"), recursive=True)
        latest_model = max(model_files, key=os.path.getmtime) if model_files else None
        runs.append({"log_dir": log_path, "latest_model": latest_model})
    return runs


def print_training_runs(runs):
    if not runs:
        print("[INFO] 未发现任何历史训练目录。")
        return
    print("[INFO] 发现以下历史训练目录：")
    for i, run in enumerate(runs):
        print(f"  [{i}] {run['log_dir']}")
        if run["latest_model"]:
            mtime = datetime.fromtimestamp(os.path.getmtime(run["latest_model"])).strftime("%Y-%m-%d %H:%M:%S")
            print(f"      最新存档: {os.path.basename(run['latest_model'])} ({mtime})")
        else:
            print("      最新存档: 无")


def latest_model_under(log_path: str) -> str | None:
    model_files = glob.glob(os.path.join(log_path, "**", "model_*.pt"), recursive=True)
    return max(model_files, key=os.path.getmtime) if model_files else None


def _safe_write_tensor(value: torch.Tensor, new_value: torch.Tensor | float):
    """Write only to tensors that are safe for in-place updates.

    Distribution stddev tensors may be expanded views with zero strides. Writing
    to those views fails because many elements alias the same storage location.
    """
    if not torch.is_tensor(value) or any(stride == 0 for stride in value.stride()):
        return False
    with torch.no_grad():
        if torch.is_tensor(new_value):
            value.copy_(new_value.to(device=value.device, dtype=value.dtype))
        else:
            value.fill_(float(new_value))
    return True


def _policy_noise_holders(runner):
    candidates = [
        getattr(runner, "policy", None),
        getattr(getattr(runner, "alg", None), "policy", None),
        getattr(getattr(runner, "alg", None), "actor_critic", None),
    ]
    seen = set()
    holders = []
    for obj in candidates:
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        holders.append(obj)
    return holders


def _iter_noise_tensors(runner):
    """Yield writable action-noise tensors from policy modules."""
    seen = set()
    for obj in _policy_noise_holders(runner):
        if hasattr(obj, "named_parameters"):
            for name, value in obj.named_parameters(recurse=True):
                lname = name.lower()
                if "std" in lname and id(value) not in seen:
                    seen.add(id(value))
                    yield name, value
        if hasattr(obj, "named_buffers"):
            for name, value in obj.named_buffers(recurse=True):
                lname = name.lower()
                if "std" in lname and id(value) not in seen:
                    seen.add(id(value))
                    yield name, value
        for attr in ("std", "action_std", "log_std"):
            value = getattr(obj, attr, None)
            if torch.is_tensor(value) and id(value) not in seen:
                seen.add(id(value))
                yield attr, value


def reset_action_noise_std(runner, std: float | None):
    """Best-effort reset of the loaded policy exploration noise.

    RSL-RL field names changed across versions, so this intentionally probes a
    small set of common policy holders instead of relying on one API.
    """
    if std is None:
        return
    changed = False
    for name, value in _iter_noise_tensors(runner):
        target = math.log(std) if "log_std" in name.lower() else std
        changed = _safe_write_tensor(value, target) or changed
    if changed:
        print(f"[INFO] 已重置策略动作噪声 std={std:.3f}")
    else:
        print("[WARN] 未找到可重置的策略动作噪声字段，继续使用存档内噪声。")


def clamp_action_noise_std(runner, min_std: float):
    """Keep RSL-RL Gaussian exploration std strictly positive."""
    min_std = max(float(min_std), 1e-8)
    changed = False
    for name, value in _iter_noise_tensors(runner):
        lname = name.lower()
        floor = math.log(min_std) if "log_std" in lname else min_std
        changed = _safe_write_tensor(value, torch.clamp(value.detach(), min=floor)) or changed
    return changed


def freeze_action_noise_std(runner, enabled: bool):
    """Optionally lock exploration noise for near-deterministic fine-tuning."""
    if not enabled:
        return
    changed = False
    for _name, value in _iter_noise_tensors(runner):
        if value.requires_grad:
            value.requires_grad_(False)
            changed = True
    if changed:
        print("[INFO] 已冻结策略动作噪声 std 参数。")
    else:
        print("[WARN] 未找到可冻结的策略动作噪声字段。")


def install_action_noise_std_guard(runner, min_std: float):
    """Clamp std before every policy sample, including inside PPO minibatches."""
    if not clamp_action_noise_std(runner, min_std):
        print("[WARN] 未找到可夹紧的策略动作噪声字段。")
        return

    actor_critic = _actor_critic_from_runner(runner)
    if actor_critic is None or getattr(actor_critic, "_painting_std_guard_installed", False):
        print(f"[INFO] 策略动作噪声 std 下限已启用: min_std={max(float(min_std), 1e-8):.6g}")
        return

    original_act = actor_critic.act

    def guarded_act(*args, **kwargs):
        clamp_action_noise_std(runner, min_std)
        return original_act(*args, **kwargs)

    actor_critic.act = guarded_act
    actor_critic._painting_std_guard_installed = True
    print(f"[INFO] 策略动作噪声 std 下限已启用: min_std={max(float(min_std), 1e-8):.6g}")


def force_optimizer_learning_rate(runner, lr: float | None):
    """Keep a loaded checkpoint from restoring an old optimizer LR."""
    if lr is None:
        return
    optimizers = [
        getattr(runner, "optimizer", None),
        getattr(getattr(runner, "alg", None), "optimizer", None),
    ]
    changed = False
    for optimizer in optimizers:
        if optimizer is None or not hasattr(optimizer, "param_groups"):
            continue
        for group in optimizer.param_groups:
            group["lr"] = float(lr)
        changed = True
    if changed:
        print(f"[INFO] 已强制设置优化器学习率 lr={float(lr):.6g}")
    else:
        print("[WARN] 未找到可设置学习率的 optimizer，继续使用配置/存档学习率。")


def reset_optimizer_state(runner, enabled: bool):
    """Drop checkpoint Adam moments for very small, local fine-tuning."""
    if not enabled:
        return
    optimizers = [
        getattr(runner, "optimizer", None),
        getattr(getattr(runner, "alg", None), "optimizer", None),
    ]
    changed = False
    for optimizer in optimizers:
        if optimizer is None or not hasattr(optimizer, "state"):
            continue
        optimizer.state.clear()
        changed = True
    if changed:
        print("[INFO] 已清空优化器状态，保护性微调将从干净 Adam 动量开始。")
    else:
        print("[WARN] 未找到可清空状态的 optimizer。")


def _actor_critic_from_runner(runner):
    candidates = [
        getattr(getattr(runner, "alg", None), "actor_critic", None),
        getattr(getattr(runner, "alg", None), "policy", None),
        getattr(runner, "policy", None),
    ]
    return next((obj for obj in candidates if obj is not None and hasattr(obj, "state_dict")), None)


def _expert_action_targets(raw_env, step_shift: int = 1):
    """Compute the expert relative action used for BC and action diagnostics."""
    if not hasattr(raw_env, "trajectory_tensor") or not hasattr(raw_env, "trajectory_length"):
        raise RuntimeError("BC warmup 需要先加载 expert_trajectory.pt。")

    robot = raw_env.scene["robot"]
    current = robot.data.joint_pos
    if hasattr(raw_env, "trajectory_progress_buf") and os.environ.get("PAINTING_ENABLE_PHASE_TRACKING", "0") == "1":
        step = raw_env.trajectory_progress_buf + step_shift
    else:
        step = raw_env.episode_length_buf - 1 + step_shift
        if hasattr(raw_env, "traj_offset_buf"):
            step = step + raw_env.traj_offset_buf
    step = step.clamp(0, raw_env.trajectory_length - 1).long()

    target = raw_env.trajectory_tensor.to(raw_env.device)[step]
    actions = torch.zeros(raw_env.num_envs, 6, device=raw_env.device)
    actions[:, :5] = torch.clamp((target - current) / 0.02, min=-1.0, max=1.0)
    if hasattr(raw_env, "expert_spray_mask"):
        spray_step = step.clamp(0, raw_env.expert_spray_mask.shape[0] - 1)
        desired_on = raw_env.expert_spray_mask.to(raw_env.device).bool()[spray_step]
        if args_cli.bc_safe_spray_targets:
            try:
                from types import SimpleNamespace
                from envs import custom_rewards

                safe_margin = (
                    float(args_cli.bc_safe_spray_margin)
                    if args_cli.bc_safe_spray_margin is not None
                    else float(os.environ.get("PAINTING_FOOTPRINT_CONTAINMENT_MARGIN", "0.0"))
                )
                _, _, _, spray_valid = custom_rewards._spray_validity(
                    raw_env,
                    SimpleNamespace(name="spray_gun_sensor"),
                    margin=safe_margin,
                )
                desired_on = desired_on & spray_valid
            except Exception as exc:
                if not getattr(raw_env, "_bc_safe_spray_warned", False):
                    print(f"[WARN] BC safe spray target unavailable, using expert spray mask only: {exc}", flush=True)
                    raw_env._bc_safe_spray_warned = True
        actions[:, 5] = torch.where(
            desired_on,
            torch.ones(raw_env.num_envs, device=raw_env.device),
            -torch.ones(raw_env.num_envs, device=raw_env.device),
        )
    return actions


def _bc_loss_weights(raw_env, target_actions, action_weights):
    weights = torch.ones(target_actions.shape[0], device=target_actions.device)
    if hasattr(raw_env, "trajectory_progress_buf") and os.environ.get("PAINTING_ENABLE_PHASE_TRACKING", "0") == "1":
        expert_step = raw_env.trajectory_progress_buf + 1
    else:
        expert_step = raw_env.episode_length_buf
        if hasattr(raw_env, "traj_offset_buf"):
            expert_step = expert_step + raw_env.traj_offset_buf
    expert_step = expert_step.clamp(0, int(getattr(raw_env, "trajectory_length", 1)) - 1).long()

    spray_weight = max(1.0, float(args_cli.bc_spray_on_sample_weight))
    if spray_weight > 1.0 and target_actions.shape[1] > 5:
        spray_on = target_actions[:, 5] > 0.0
        weights = torch.where(spray_on, weights * spray_weight, weights)

    transition_weight = max(1.0, float(args_cli.bc_spray_transition_weight))
    if transition_weight > 1.0 and hasattr(raw_env, "expert_spray_mask"):
        spray_mask = raw_env.expert_spray_mask.to(target_actions.device).bool().flatten()
        if spray_mask.numel() > 1:
            transitions = torch.zeros_like(spray_mask)
            changed = spray_mask[1:] != spray_mask[:-1]
            transitions[1:] |= changed
            transitions[:-1] |= changed
            transition_window = max(0, int(args_cli.bc_spray_transition_window))
            transition_focus = transitions.clone()
            for offset in range(1, transition_window + 1):
                transition_focus[offset:] |= transitions[:-offset]
                transition_focus[:-offset] |= transitions[offset:]
            focus = transition_focus[expert_step.clamp(0, spray_mask.numel() - 1)]
            weights = torch.where(focus, weights * transition_weight, weights)

    entry_fraction = max(0.0, min(1.0, float(args_cli.bc_entry_focus_fraction)))
    entry_weight = max(1.0, float(args_cli.bc_entry_focus_weight))
    if entry_fraction > 0.0 and entry_weight > 1.0 and hasattr(raw_env, "trajectory_progress_buf"):
        denom = max(1, int(getattr(raw_env, "trajectory_length", 1)) - 1)
        phase_fraction = raw_env.trajectory_progress_buf.to(target_actions.device).float() / float(denom)
        entry = phase_fraction <= entry_fraction
        weights = torch.where(entry, weights * entry_weight, weights)

    loss_weights = weights.unsqueeze(1) * action_weights.to(target_actions.device).unsqueeze(0)

    u_min_band = max(0.0, float(args_cli.bc_u_min_focus_band))
    u_min_weight = max(1.0, float(args_cli.bc_u_min_focus_weight))
    if u_min_band > 0.0 and u_min_weight > 1.0:
        expert_points = getattr(raw_env, "expert_surface_points", getattr(raw_env, "expert_positions", None))
        if expert_points is not None:
            expert_points = expert_points.to(target_actions.device)
            point_u = expert_points[expert_step.to(target_actions.device), 0]
            u_min = torch.min(expert_points[:, 0])
            focus = point_u <= (u_min + u_min_band)
            if target_actions.shape[1] > 5:
                focus = focus & (target_actions[:, 5] > 0.0)
            if torch.any(focus):
                loss_weights[focus, :5] = loss_weights[focus, :5] * u_min_weight

    recovery_motion_weight = max(1.0, float(args_cli.bc_recovery_motion_weight))
    if recovery_motion_weight > 1.0 and hasattr(raw_env, "expert_spray_mask"):
        try:
            from types import SimpleNamespace
            from envs import custom_rewards

            spray_step = expert_step.clamp(0, raw_env.expert_spray_mask.shape[0] - 1).long()
            expert_wants_spray = raw_env.expert_spray_mask.to(raw_env.device).bool()[spray_step].to(target_actions.device)

            safe_margin = (
                float(args_cli.bc_safe_spray_margin)
                if args_cli.bc_safe_spray_margin is not None
                else float(os.environ.get("PAINTING_FOOTPRINT_CONTAINMENT_MARGIN", "0.0"))
            )
            _, _, _, spray_valid = custom_rewards._spray_validity(
                raw_env,
                SimpleNamespace(name="spray_gun_sensor"),
                margin=safe_margin,
            )
            recovery = expert_wants_spray & (~spray_valid.to(target_actions.device).bool())
            if torch.any(recovery):
                loss_weights[recovery, :5] = loss_weights[recovery, :5] * recovery_motion_weight
        except Exception as exc:
            if not getattr(raw_env, "_bc_recovery_weight_warned", False):
                print(f"[WARN] BC recovery weighting unavailable: {exc}", flush=True)
                raw_env._bc_recovery_weight_warned = True

    return loss_weights


def _bc_weighted_loss(error, loss_weights):
    return torch.sum(error.square() * loss_weights) / torch.clamp(loss_weights.sum(), min=1e-6)


def _last_actor_linear(actor):
    linear_layers = [module for module in actor.modules() if isinstance(module, torch.nn.Linear)]
    if not linear_layers or linear_layers[-1].out_features < 6:
        raise RuntimeError("BC head-only 需要 actor 最后一层至少输出 6 维动作。")
    return linear_layers[-1]


def behavior_clone_warmup(runner, env, raw_env, log_dir: str | None):
    """Supervised actor warmup before PPO.

    The teacher-blend rollout can make rewards look good while the raw policy
    action remains wrong. This warmup directly trains the actor mean toward the
    expert relative action, then PPO can fine-tune from a policy that already
    knows the curve command shape.
    """
    steps = max(0, int(args_cli.bc_warmup_steps))
    if steps == 0:
        return

    actor_critic = _actor_critic_from_runner(runner)
    if actor_critic is None or not hasattr(actor_critic, "act_inference"):
        raise RuntimeError("找不到可用于 BC warmup 的 actor_critic。")

    actor_critic.train()
    original_requires_grad = {
        parameter: parameter.requires_grad for parameter in actor_critic.actor.parameters()
    }
    head_only = args_cli.bc_spray_head_only or args_cli.bc_motion_head_only
    if head_only:
        spray_head = _last_actor_linear(actor_critic.actor)
        for parameter in actor_critic.actor.parameters():
            parameter.requires_grad_(False)
        spray_head.weight.requires_grad_(True)
        if spray_head.bias is not None:
            spray_head.bias.requires_grad_(True)
        optimizer_parameters = list(spray_head.parameters())
    else:
        optimizer_parameters = list(actor_critic.actor.parameters())
    optimizer = torch.optim.Adam(optimizer_parameters, lr=float(args_cli.bc_warmup_lr))
    rotary_weight = float(os.environ.get("PAINTING_EXPERT_ROTARY_ACTION_WEIGHT", "2.0"))
    spray_weight = float(os.environ.get("PAINTING_EXPERT_SPRAY_ACTION_WEIGHT", "3.0"))
    action_weights = torch.tensor(
        [1.0, 1.0, 1.0, rotary_weight, rotary_weight, spray_weight],
        device=raw_env.device,
    )
    if args_cli.bc_spray_head_only:
        action_weights[:5] = 0.0
    elif args_cli.bc_motion_head_only:
        selected_motion_dims = args_cli.bc_motion_head_dims or list(range(5))
        motion_mask = torch.zeros_like(action_weights)
        motion_mask[selected_motion_dims] = action_weights[selected_motion_dims]
        action_weights = motion_mask
    log_interval = max(1, int(args_cli.bc_warmup_log_interval))
    replay_passes = max(0, int(args_cli.bc_warmup_replay_passes))
    replay_envs = max(1, int(args_cli.bc_warmup_replay_envs))
    replay_batch_size = max(1, int(args_cli.bc_warmup_replay_batch_size))
    rollin_start = int(args_cli.bc_policy_rollin_start_step)
    rollin_blend = max(0.0, min(1.0, float(args_cli.bc_policy_rollin_blend)))
    replay_obs = []
    replay_targets = []
    replay_weights = []

    print(
        "[INFO] 开始 BC warmup: "
        f"steps={steps}, lr={float(args_cli.bc_warmup_lr):.3g}, "
        f"rot_w={rotary_weight:.2f}, spray_w={spray_weight:.2f}, "
        f"num_envs={raw_env.num_envs}, replay_passes={replay_passes}, "
        f"safe_spray_margin={float(args_cli.bc_safe_spray_margin) if args_cli.bc_safe_spray_margin is not None else float(os.environ.get('PAINTING_FOOTPRINT_CONTAINMENT_MARGIN', '0.0')):.4f}, "
        f"spray_sample_w={max(1.0, float(args_cli.bc_spray_on_sample_weight)):.2f}, "
        f"spray_head_only={bool(args_cli.bc_spray_head_only)}, "
        f"motion_head_only={bool(args_cli.bc_motion_head_only)}, "
        f"motion_head_dims={args_cli.bc_motion_head_dims or list(range(5)) if args_cli.bc_motion_head_only else []}, "
        f"spray_transition=+/-{max(0, int(args_cli.bc_spray_transition_window))}x{max(1.0, float(args_cli.bc_spray_transition_weight)):.2f}, "
        f"entry_focus={max(0.0, min(1.0, float(args_cli.bc_entry_focus_fraction))):.2f}x{max(1.0, float(args_cli.bc_entry_focus_weight)):.2f}, "
        f"rollin_start={rollin_start}, rollin_blend={rollin_blend:.2f}, "
        f"recovery_motion_w={max(1.0, float(args_cli.bc_recovery_motion_weight)):.2f}, "
        f"u_min_focus={max(0.0, float(args_cli.bc_u_min_focus_band)):.3f}x{max(1.0, float(args_cli.bc_u_min_focus_weight)):.2f}"
        ,
        flush=True,
    )
    env.reset()
    print("[INFO] BC warmup 环境 reset 完成，开始监督更新。", flush=True)
    for step_i in range(steps):
        obs = env.get_observations().to(runner.device)
        target_actions = _expert_action_targets(raw_env).detach().to(runner.device)
        loss_weights = _bc_loss_weights(raw_env, target_actions, action_weights.to(runner.device)).detach().to(runner.device)
        if replay_passes > 0:
            sample_count = min(replay_envs, obs.shape[0], target_actions.shape[0])
            replay_obs.append(obs[:sample_count].detach().cpu())
            replay_targets.append(target_actions[:sample_count].detach().cpu())
            replay_weights.append(loss_weights[:sample_count].detach().cpu())
        pred_actions = actor_critic.act_inference(obs)
        error = pred_actions - target_actions
        loss = _bc_weighted_loss(error, loss_weights)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(optimizer_parameters, 1.0)
        optimizer.step()

        with torch.inference_mode():
            exec_actions = target_actions.to(env.device)
            if rollin_start >= 0 and rollin_blend > 0.0 and step_i + 1 >= rollin_start:
                policy_actions = actor_critic.act_inference(obs).detach().to(env.device)
                exec_actions = target_actions.to(env.device).clone()
                exec_actions[:, :5] = torch.clamp(
                    (1.0 - rollin_blend) * exec_actions[:, :5] + rollin_blend * policy_actions[:, :5],
                    min=-1.0,
                    max=1.0,
                )
            env.step(exec_actions)

        if step_i == 0 or (step_i + 1) % log_interval == 0 or step_i + 1 == steps:
            rmse_all = torch.sqrt(torch.mean(error.square()) + 1e-8).item()
            rmse_xyz = torch.sqrt(torch.mean(error[:, :3].square()) + 1e-8).item()
            rmse_rot = torch.sqrt(torch.mean(error[:, 3:5].square()) + 1e-8).item()
            spray_abs = torch.mean(torch.abs(error[:, 5])).item()
            print(
                "[BC] "
                f"{step_i + 1:>5}/{steps} "
                f"loss={loss.item():.5f} "
                f"rmse all/xyz/rot={rmse_all:.3f}/{rmse_xyz:.3f}/{rmse_rot:.3f} "
                f"spray_abs={spray_abs:.3f}",
                flush=True,
            )

    if replay_passes > 0 and replay_obs:
        dataset_obs = torch.cat(replay_obs, dim=0).to(runner.device)
        dataset_targets = torch.cat(replay_targets, dim=0).to(runner.device)
        dataset_weights = torch.cat(replay_weights, dim=0).to(runner.device)
        dataset_size = dataset_obs.shape[0]
        print(
            "[INFO] 开始 BC replay: "
            f"samples={dataset_size}, passes={replay_passes}, batch={replay_batch_size}",
            flush=True,
        )
        for pass_i in range(replay_passes):
            perm = torch.randperm(dataset_size, device=runner.device)
            loss_sum = 0.0
            batch_count = 0
            rmse_sum = 0.0
            spray_sum = 0.0
            for start in range(0, dataset_size, replay_batch_size):
                idx = perm[start:start + replay_batch_size]
                batch_obs = dataset_obs[idx]
                batch_targets = dataset_targets[idx]
                batch_weights = dataset_weights[idx]
                pred_actions = actor_critic.act_inference(batch_obs)
                error = pred_actions - batch_targets
                loss = _bc_weighted_loss(error, batch_weights)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(optimizer_parameters, 1.0)
                optimizer.step()

                loss_sum += float(loss.item())
                rmse_sum += float(torch.sqrt(torch.mean(error.square()) + 1e-8).item())
                spray_sum += float(torch.mean(torch.abs(error[:, 5])).item())
                batch_count += 1
            print(
                "[BC-REPLAY] "
                f"{pass_i + 1:>3}/{replay_passes} "
                f"loss={loss_sum / max(1, batch_count):.5f} "
                f"rmse={rmse_sum / max(1, batch_count):.3f} "
                f"spray_abs={spray_sum / max(1, batch_count):.3f}",
                flush=True,
            )

    for parameter, requires_grad in original_requires_grad.items():
        parameter.requires_grad_(requires_grad)

    if args_cli.bc_warmup_save and log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        save_path = os.path.join(log_dir, "model_bc_warmup.pt")
        torch.save(
            {
                "model_state_dict": runner.alg.policy.state_dict(),
                "optimizer_state_dict": runner.alg.optimizer.state_dict(),
                "iter": runner.current_learning_iteration,
                "infos": {"bc_warmup_steps": steps},
            },
            save_path,
        )
        print(f"[INFO] BC warmup checkpoint 已保存: {save_path}")


def load_checkpoint_with_observation_expansion(runner, checkpoint_path: str):
    """Load an old policy into a wider observation network.

    Matching tensors are copied exactly. First-layer actor/critic matrices with
    extra observation columns copy the old columns and zero the new columns, so
    the initial policy ignores new process parameters until fine-tuning learns
    to use them.
    """
    actor_critic = _actor_critic_from_runner(runner)
    if actor_critic is None:
        raise RuntimeError("找不到 runner 中的 actor_critic，无法执行观测维度扩展加载。")

    loaded = torch.load(checkpoint_path, map_location="cpu")
    source_state = loaded["model_state_dict"]
    target_state = actor_critic.state_dict()
    adapted = OrderedDict()
    expanded = []
    skipped = []
    for key, target_value in target_state.items():
        source_value = source_state.get(key)
        if source_value is None:
            adapted[key] = target_value
            skipped.append(key)
            continue
        if tuple(source_value.shape) == tuple(target_value.shape):
            adapted[key] = source_value.to(dtype=target_value.dtype)
            continue
        if (
            source_value.ndim == 2
            and target_value.ndim == 2
            and source_value.shape[0] == target_value.shape[0]
            and source_value.shape[1] < target_value.shape[1]
        ):
            new_value = torch.zeros_like(target_value)
            new_value[:, : source_value.shape[1]] = source_value.to(dtype=target_value.dtype)
            adapted[key] = new_value
            expanded.append((key, tuple(source_value.shape), tuple(target_value.shape)))
            continue
        adapted[key] = target_value
        skipped.append(key)

    actor_critic.load_state_dict(adapted, strict=True)
    if hasattr(runner, "current_learning_iteration"):
        runner.current_learning_iteration = int(loaded.get("iter", 0))
    print(f"[INFO] 已扩展加载旧 checkpoint: {checkpoint_path}")
    for key, old_shape, new_shape in expanded:
        print(f"       扩展 {key}: {old_shape} -> {new_shape}")
    if skipped:
        print(f"[WARN] 以下参数未从旧 checkpoint 复制，使用新初始化: {skipped}")


def choose_training_target():
    """Choose log_dir and resume_path from CLI args, optionally interactive."""
    runs = list_training_runs()
    print_training_runs(runs)

    if args_cli.resume_path:
        resume_path = os.path.abspath(args_cli.resume_path)
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"指定的续训存档不存在: {resume_path}")
        log_dir = args_cli.log_dir or os.path.dirname(os.path.dirname(resume_path))
        print(f"[INFO] 直接续训: {resume_path}")
        return log_dir, resume_path

    if args_cli.interactive:
        print("[QUESTION] 请选择训练模式：")
        if runs and runs[-1]["latest_model"]:
            print(f"   [1] 续传 — 从最新存档继续训练 ({runs[-1]['log_dir']})")
        print("   [2] 全新 — 创建新目录从头训练")
        print("   [3] 指定 — 选择某个历史存档续传")
        choice = input("请输入选项 (1/2/3，直接回车默认=2): ").strip()
        if choice == "1":
            args_cli.train_mode = "latest"
        elif choice == "3":
            args_cli.train_mode = "select"
            idx_str = input(f"请输入目录编号 (0-{len(runs)-1}): ").strip()
            args_cli.resume_index = int(idx_str) if idx_str else None
        else:
            args_cli.train_mode = "fresh"

    resume_path = None
    log_dir = args_cli.log_dir

    if args_cli.train_mode == "latest":
        candidates = [run for run in runs if run["latest_model"]]
        if not candidates:
            print("[WARN] 没有可续训的历史存档，改为全新训练。")
        else:
            chosen = candidates[-1]
            log_dir = log_dir or chosen["log_dir"]
            resume_path = chosen["latest_model"]
            print(f"[INFO] 从最新存档续训: {resume_path}")

    elif args_cli.train_mode == "select":
        if args_cli.resume_index is None:
            raise ValueError("--train_mode select 需要同时提供 --resume_index。")
        if args_cli.resume_index < 0 or args_cli.resume_index >= len(runs):
            raise IndexError(f"--resume_index 超出范围: {args_cli.resume_index}")
        chosen = runs[args_cli.resume_index]
        if not chosen["latest_model"]:
            raise FileNotFoundError(f"选择的目录没有 model_*.pt: {chosen['log_dir']}")
        log_dir = log_dir or chosen["log_dir"]
        resume_path = chosen["latest_model"]
        print(f"[INFO] 从指定目录续训: {resume_path}")

    if resume_path is None:
        if log_dir is None:
            date_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_dir = os.path.join("logs", f"painting_robot_{date_tag}")
        print(f"[INFO] 全新训练: {log_dir}")

    return log_dir, resume_path


def main():
    print("[INFO] 正在启动数字孪生厂房，初始化 AI 训练引擎...")

    log_dir, resume_path = choose_training_target()

    # 确定 block_name（优先 CLI → 环境变量 → None=静态模式）
    block_name = args_cli.block or os.environ.get("PAINTING_BLOCK_NAME", None)
    ppo_cfg = get_ppo_cfg()

    # ========== 分层多块训练 ==========
    if block_name:
        GLOBAL_META_PATH = os.path.join(PROJECT_ROOT, "data", "blocks", block_name, "global_meta.json")
        if os.path.exists(GLOBAL_META_PATH):
            import json
            with open(GLOBAL_META_PATH) as f:
                global_meta = json.load(f)
            subs = global_meta.get("sub_blocks", [])
            print(f"[INFO] 检测到 global_meta.json，共 {len(subs)} 个子模块")
            curriculum_resume_path = resume_path
            start_sub_index = max(0, args_cli.start_sub_index)
            if start_sub_index >= len(subs):
                raise IndexError(f"--start_sub_index 超出范围: {start_sub_index}，当前共有 {len(subs)} 个子模块。")

            for sub_i, sub in enumerate(subs):
                if sub_i < start_sub_index:
                    print(f"[INFO] ⏭️ 跳过已完成子模块 [{sub_i+1}/{len(subs)}]: {sub['sub_dir']}")
                    continue

                sub_dir = sub["sub_dir"]
                print(f"\n{'='*60}")
                print(f"  子模块 [{sub_i+1}/{len(subs)}]: {sub_dir} ({sub['type']})")
                print(f"{'='*60}")

                sub_log_dir = os.path.join(log_dir, sub_dir)
                os.makedirs(sub_log_dir, exist_ok=True)

                sub_block_ref = f"{block_name}/{sub_dir}"
                validate_block_training_allowed(sub_block_ref)
                env_cfg = make_env_cfg(block_ref=sub_block_ref, num_envs=args_cli.num_envs)
                env = ManagerBasedRLEnv(cfg=env_cfg)
                inject_scene_metadata(env, sub_block_ref)
                # RSI
                attach_rsi_trajectories(env, block_ref=sub_block_ref)
                # ACO
                attach_waypoints(env, block_ref=sub_block_ref)
                raw_env = env
                env = RslRlVecEnvWrapper(env)
                runner = OnPolicyRunner(env, ppo_cfg, log_dir=sub_log_dir, device=env.device)
                if curriculum_resume_path is not None and os.path.exists(curriculum_resume_path):
                    print(f"[INFO] {sub_dir}: 从上一阶段存档继续: {curriculum_resume_path}")
                    if args_cli.expand_observation_resume:
                        load_checkpoint_with_observation_expansion(runner, curriculum_resume_path)
                    else:
                        runner.load(curriculum_resume_path)
                reset_optimizer_state(runner, args_cli.reset_optimizer_state)
                force_optimizer_learning_rate(runner, args_cli.learning_rate)
                reset_action_noise_std(runner, args_cli.reset_action_noise_std)
                freeze_action_noise_std(runner, args_cli.freeze_action_noise_std)
                install_action_noise_std_guard(runner, args_cli.min_action_noise_std)
                behavior_clone_warmup(runner, env, raw_env, sub_log_dir)
                total_iters = args_cli.max_iterations if args_cli.max_iterations is not None else ppo_cfg["max_iterations"]
                print(f"[INFO] {sub_dir}: {total_iters} 代")
                if total_iters > 0:
                    runner.learn(num_learning_iterations=total_iters, init_at_random_ep_len=False)
                else:
                    print("[INFO] max_iterations=0，已跳过 PPO learn，仅保留前置 warmup/加载结果。")
                latest_sub_model = latest_model_under(sub_log_dir)
                if latest_sub_model is not None:
                    curriculum_resume_path = latest_sub_model
                    print(f"[INFO] 下一子模块将从此存档继续: {curriculum_resume_path}")
                # 保存子模块模型 (expert_block_N.pt)
                best_path = os.path.join(sub_log_dir, f"expert_block_{sub_i:02d}.pt")
                if latest_sub_model is not None:
                    shutil.copy2(latest_sub_model, best_path)
                    print(f"[SUCCESS] {sub_dir} 模型副本已保存: {best_path}")
                else:
                    print(f"[WARN] {sub_dir}: 未找到 model_*.pt，跳过 expert_block 副本保存。")

                # 给全局规划器留下统一命名的局部空间轨迹入口。
                if hasattr(raw_env, "expert_positions"):
                    traj_path = os.path.join(PROJECT_ROOT, "data", "blocks", block_name, sub_dir, "best_trajectory.pt")
                    torch.save(
                        {
                            "positions": raw_env.expert_positions.detach().cpu(),
                            "normals": getattr(raw_env, "expert_normals", torch.zeros_like(raw_env.expert_positions)).detach().cpu(),
                        },
                        traj_path,
                    )
                    print(f"[SUCCESS] 局部轨迹别名已保存: {traj_path}")

                env.close()
                del runner, env, raw_env
            print(f"  日志: {log_dir}")
            print(f"  下一步: python scripts/aco_global_planner.py --part_name {block_name}")
            return

    # ========== 单块/静态模式 (原有逻辑) ==========
    validate_block_training_allowed(block_name)
    env_cfg = make_env_cfg(block_ref=block_name, num_envs=args_cli.num_envs) if block_name else make_env_cfg(num_envs=args_cli.num_envs)
    env = ManagerBasedRLEnv(cfg=env_cfg)

    # 动态模式：注入 board_constants
    inject_scene_metadata(env, block_name)

    # ==========================================================
    # 🌟 终极暴力注入：在这里强行把你的 ACO 专家轨迹喂给 env 实体
    # ==========================================================
    attach_waypoints(env, block_ref=block_name)
    # ==========================================================

    # # 🌟 请确认你的 .pt 轨迹文件的真实保存路径！
    # # 假设它在你的项目根目录下，名字叫 aco_trajectory.pt
    # expert_path = "D:/arm_project/generate_aco_trajectory.pt"

    # if os.path.exists(expert_path):
    #     # 加载轨迹，并强制推到和环境相同的 GPU 设备上 (cuda:0)
    #     env.expert_trajectory = torch.load(expert_path).to(env.device)
    #     print(f"[SUCCESS] 🚀 成功将专家轨迹注入 GPU！路径: {expert_path}")
    #     print("Expert trajectory shape:", env.expert_trajectory.shape)
    # else:
    #     raise FileNotFoundError(f"❌ 搞毛飞啊老乡！在这里根本找不到专家轨迹文件: {expert_path}，请检查路径！")
    # # ==========================================================

    # # === 在环境初始化后，加入以下体检代码 ===
    # robot = env.scene["robot"]
    # print("\n" + "="*50)
    # print("🚨 照妖镜：真实的底层关节排列顺序 🚨")
    # print(robot.data.joint_names)
    # print("\n🚨 照妖镜：底层关节的物理滑动极限 (Lower, Upper) 🚨")
    # for i, name in enumerate(robot.data.joint_names):
    #     lower = robot.data.soft_joint_pos_limits[0, i, 0].item()
    #     upper = robot.data.soft_joint_pos_limits[0, i, 1].item()
    #     print(f"[{i}] {name}: 限位范围 ({lower:.3f} 米/弧度, {upper:.3f} 米/弧度)")
    # print("="*50 + "\n")
    # # ========================================

    # ==========================================
    # 4. 挂载外部专家知识 (多轨迹字典)
    # ==========================================
    # 尝试加载多轨迹字典 (若文件不存在则构造占位假数据)
    attach_rsi_trajectories(env, block_ref=block_name)

    # 给环境套上标准 RL 接口壳子，使其能与 RSL-RL 算法对接
    raw_env = env
    env = RslRlVecEnvWrapper(env)

    # ==========================================
    # 5. 定义 PPO 强化学习超参数 (神经网络基因)
    # ==========================================
    # ==========================================
    # 6. 初始化训练器与日志目录
    # ==========================================
    # 按日期时间创建日志目录（全新训练时），便于对比不同版本的训练结果
    # 按照用户选择，log_dir 在 main() 开头已确定
    print(f"[INFO] 训练日志与模型存档路径: {log_dir}")
    runner = OnPolicyRunner(env, ppo_cfg, log_dir=log_dir, device=env.device)

    # ==========================================
    # 7. 断点续传机制
    # ==========================================
    if resume_path is not None and os.path.exists(resume_path):
        print(f"[INFO] 正在从 {resume_path} 恢复强化学习进程...")
        if args_cli.expand_observation_resume:
            load_checkpoint_with_observation_expansion(runner, resume_path)
        else:
            runner.load(resume_path)
        reset_optimizer_state(runner, args_cli.reset_optimizer_state)
        force_optimizer_learning_rate(runner, args_cli.learning_rate)
        reset_action_noise_std(runner, args_cli.reset_action_noise_std)
    else:
        print("[INFO] 未选择续传，机器人将从第 1 代 (白板) 开始全新进化。")
    freeze_action_noise_std(runner, args_cli.freeze_action_noise_std)
    install_action_noise_std_guard(runner, args_cli.min_action_noise_std)
    behavior_clone_warmup(runner, env, raw_env, log_dir)

    # ==========================================
    # 8. 启动疯狂进化循环
    # ==========================================
    # 命令行可覆盖训练代数
    total_iters = args_cli.max_iterations if args_cli.max_iterations is not None else ppo_cfg["max_iterations"]
    print(f"[INFO] 开始训练，共 {total_iters} 代...")
    if total_iters > 0:
        runner.learn(num_learning_iterations=total_iters, init_at_random_ep_len=False)
    else:
        print("[INFO] max_iterations=0，已跳过 PPO learn，仅保留前置 warmup/加载结果。")


if __name__ == "__main__":
    main()
    simulation_app.close()
