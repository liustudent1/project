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
parser.add_argument("--spray_profile_sigma_factor", type=float, default=None,
                    help="喷幅高斯轮廓 sigma/radius。默认不覆盖；0 表示旧的均匀圆盘沉积，建议先试 0.45。")
parser.add_argument("--spray_profile_sigma_randomization", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                    help="每个 episode 随机喷幅轮廓 sigma/radius，例如 0.40 0.55。")
parser.add_argument("--enable_process_obs", action="store_true",
                    help="把喷枪工艺参数加入观测。会改变观测维度，不能直接加载旧 87 维 checkpoint。")
parser.add_argument("--expand_observation_resume", action="store_true",
                    help="当观测维度增加时，将旧 checkpoint 第一层权重复制到新网络，新增观测列置零。")
parser.add_argument("--start_sub_index", type=int, default=0,
                    help="分层训练时从第几个子模块开始，0=从第一个开始。用于崩溃后从 var_01 等位置续跑。")
parser.add_argument("--log_dir", type=str, default=None,
                    help="指定日志目录。fresh 时可指定新目录，续训时默认使用存档所在目录。")
parser.add_argument("--interactive", action="store_true",
                    help="启用旧版交互式选择训练模式。默认关闭，便于批量训练。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.paint_deposit_rate is not None:
    os.environ["PAINT_DEPOSIT_RATE"] = str(float(args_cli.paint_deposit_rate))
if args_cli.paint_deposit_rate_randomization is not None:
    lo, hi = args_cli.paint_deposit_rate_randomization
    os.environ["PAINT_DEPOSIT_RATE_MIN"] = str(float(lo))
    os.environ["PAINT_DEPOSIT_RATE_MAX"] = str(float(hi))
if args_cli.spray_profile_sigma_factor is not None:
    os.environ["SPRAY_PROFILE_SIGMA_FACTOR"] = str(float(args_cli.spray_profile_sigma_factor))
if args_cli.spray_profile_sigma_randomization is not None:
    lo, hi = args_cli.spray_profile_sigma_randomization
    os.environ["SPRAY_PROFILE_SIGMA_FACTOR_MIN"] = str(float(lo))
    os.environ["SPRAY_PROFILE_SIGMA_FACTOR_MAX"] = str(float(hi))
if args_cli.enable_process_obs:
    os.environ["PAINTING_ENABLE_PROCESS_OBS"] = "1"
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
        "save_interval": 50,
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
    print(f"[SUCCESS] ACO 专家航点已注入: {expert_path}")
    print(f"          航点数: {env.expert_positions.shape[0]}")
    return expert_path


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


def reset_action_noise_std(runner, std: float | None):
    """Best-effort reset of the loaded policy exploration noise.

    RSL-RL field names changed across versions, so this intentionally probes a
    small set of common policy holders instead of relying on one API.
    """
    if std is None:
        return
    candidates = [
        getattr(runner, "policy", None),
        getattr(getattr(runner, "alg", None), "policy", None),
        getattr(getattr(runner, "alg", None), "actor_critic", None),
    ]
    changed = False
    for obj in candidates:
        if obj is None:
            continue
        for attr in ("std", "action_std"):
            value = getattr(obj, attr, None)
            if torch.is_tensor(value):
                with torch.no_grad():
                    value.fill_(std)
                changed = True
        value = getattr(obj, "log_std", None)
        if torch.is_tensor(value):
            with torch.no_grad():
                value.fill_(math.log(std))
            changed = True
    if changed:
        print(f"[INFO] 🎲 已重置策略动作噪声 std={std:.3f}")
    else:
        print("[WARN] 未找到可重置的策略动作噪声字段，继续使用存档内噪声。")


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
    print("[INFO] 🚀 正在启动数字孪生厂房，初始化 AI 训练引擎...")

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
            print(f"[INFO] 📦 检测到 global_meta.json，共 {len(subs)} 个子模块")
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
                print(f"  🧩 子模块 [{sub_i+1}/{len(subs)}]: {sub_dir} ({sub['type']})")
                print(f"{'='*60}")

                sub_log_dir = os.path.join(log_dir, sub_dir)
                os.makedirs(sub_log_dir, exist_ok=True)

                sub_block_ref = f"{block_name}/{sub_dir}"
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
                    print(f"[INFO] 🧬 {sub_dir}: 从上一阶段存档继续: {curriculum_resume_path}")
                    if args_cli.expand_observation_resume:
                        load_checkpoint_with_observation_expansion(runner, curriculum_resume_path)
                    else:
                        runner.load(curriculum_resume_path)
                    reset_optimizer_state(runner, args_cli.reset_optimizer_state)
                    force_optimizer_learning_rate(runner, args_cli.learning_rate)
                    reset_action_noise_std(runner, args_cli.reset_action_noise_std)
                total_iters = args_cli.max_iterations or ppo_cfg["max_iterations"]
                print(f"[INFO] ⚡ {sub_dir}: {total_iters} 代")
                runner.learn(num_learning_iterations=total_iters, init_at_random_ep_len=False)
                latest_sub_model = latest_model_under(sub_log_dir)
                if latest_sub_model is not None:
                    curriculum_resume_path = latest_sub_model
                    print(f"[INFO] 🔁 下一子模块将从此存档继续: {curriculum_resume_path}")
                # 保存子模块模型 (expert_block_N.pt)
                best_path = os.path.join(sub_log_dir, f"expert_block_{sub_i:02d}.pt")
                if latest_sub_model is not None:
                    shutil.copy2(latest_sub_model, best_path)
                    print(f"[SUCCESS] ✅ {sub_dir} 模型副本已保存: {best_path}")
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
                    print(f"[SUCCESS] ✅ 局部轨迹别名已保存: {traj_path}")

                env.close()
                del runner, env, raw_env
            print(f"  日志: {log_dir}")
            print(f"  下一步: python scripts/aco_global_planner.py --part_name {block_name}")
            return

    # ========== 单块/静态模式 (原有逻辑) ==========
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
    env = RslRlVecEnvWrapper(env)

    # ==========================================
    # 5. 定义 PPO 强化学习超参数 (神经网络基因)
    # ==========================================
    # ==========================================
    # 6. 初始化训练器与日志目录
    # ==========================================
    # 按日期时间创建日志目录（全新训练时），便于对比不同版本的训练结果
    # 按照用户选择，log_dir 在 main() 开头已确定
    print(f"[INFO] 📝 训练日志与模型存档路径: {log_dir}")
    runner = OnPolicyRunner(env, ppo_cfg, log_dir=log_dir, device=env.device)

    # ==========================================
    # 7. 断点续传机制
    # ==========================================
    if resume_path is not None and os.path.exists(resume_path):
        print(f"[INFO] 🧬 正在从 {resume_path} 恢复强化学习进程...")
        if args_cli.expand_observation_resume:
            load_checkpoint_with_observation_expansion(runner, resume_path)
        else:
            runner.load(resume_path)
        reset_optimizer_state(runner, args_cli.reset_optimizer_state)
        force_optimizer_learning_rate(runner, args_cli.learning_rate)
        reset_action_noise_std(runner, args_cli.reset_action_noise_std)
    else:
        print("[INFO] 🌱 未选择续传，机器人将从第 1 代 (白板) 开始全新进化。")

    # ==========================================
    # 8. 启动疯狂进化循环
    # ==========================================
    # 命令行可覆盖训练代数
    total_iters = args_cli.max_iterations if args_cli.max_iterations is not None else ppo_cfg["max_iterations"]
    print(f"[INFO] ⚡ 发车！共 {total_iters} 代...")
    runner.learn(num_learning_iterations=total_iters, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()
    simulation_app.close()
