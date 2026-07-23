# Isaac Lab 核心环境与场景依赖
import json
import math
import os
from pathlib import Path

from isaaclab.utils import configclass
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import RewardTermCfg as RewardTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.actuators import ImplicitActuatorCfg

# Isaac Lab 物理仿真与资产依赖
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import RayCasterCfg, patterns
import isaaclab.envs.mdp as mdp
from isaaclab.envs.mdp import last_action

# 自定义模块
from envs.custom_actions import Spatial6DOFActionCfg
from envs import custom_observations, custom_rewards, custom_events
from envs.surface_metadata import DEFAULT_DYNAMIC_WORKPIECE_POS, surface_metadata_from_block_info
from envs.project_paths import PROJECT_ROOT, ROBOT_USD_PATH
from envs.tool_frames import (
    SPRAY_AXIS_TCP,
    T_LINK5_LEGACY_SENSOR_QUAT_WXYZ,
    T_LINK5_LEGACY_SENSOR_TRANSLATION_M,
    quat_wxyz_to_xyzw_numpy,
)

# ==============================================================================
# 动态工件加载模块
# ==============================================================================

# 喷枪物理前向轴（可配置，更换喷枪模型时只需改这里）
TOOL_FORWARD_AXIS = SPRAY_AXIS_TCP
_LEGACY_SENSOR_QUAT_XYZW = tuple(
    quat_wxyz_to_xyzw_numpy(T_LINK5_LEGACY_SENSOR_QUAT_WXYZ).tolist()
)

# 项目根目录
_PROJECT_ROOT = PROJECT_ROOT
_BLOCKS_DIR = _PROJECT_ROOT / "data" / "blocks"

# 默认模式：None = 使用下方硬编码的静态板材
DEFAULT_BLOCK_NAME = os.environ.get("PAINTING_BLOCK_NAME", None)


def load_block_info(block_name: str) -> dict:
    """从 data/blocks/<block_name>/block_info.json 加载工件元信息。

    Returns:
        dict with keys: bounding_box, surface_normal, transform_matrix, etc.
    """
    info_path = _BLOCKS_DIR / block_name / "block_info.json"
    if not info_path.exists():
        raise FileNotFoundError(
            f"找不到 {info_path}。请先运行:\n"
            f"  python vision/process_pointcloud.py --input <mesh> --output_name {block_name}\n"
            f"  isaaclab.bat -p vision/convert_obj_to_usd.py --block {block_name}"
        )
    with open(info_path) as f:
        return json.load(f)


def get_block_usd_path(block_name: str) -> str:
    """获取 block 对应的 USD 文件路径。"""
    return str(_BLOCKS_DIR / block_name / "block_local.usd")


def build_dynamic_board_constants(block_name: str) -> dict:
    """根据 block_info.json 构建统一表面元数据。"""
    info = load_block_info(block_name)
    return surface_metadata_from_block_info(info, workpiece_pos=DEFAULT_DYNAMIC_WORKPIECE_POS)


def compute_dynamic_env_spacing(block_name: str) -> float:
    """动态计算环境间距 = max(bbox) + 1.0m 安全冗余。"""
    board = build_dynamic_board_constants(block_name)
    max_dim = max(board["bbox_size"])
    spacing = max_dim + 1.0
    print(f"[INFO] 动态环境间距: max_dim={max_dim:.3f}m → spacing={spacing:.3f}m")
    return spacing


# ==========================================
# 1. 动作空间配置
# ==========================================
@configclass
class PaintingActionsCfg:
    spatial_control = Spatial6DOFActionCfg(
        asset_name="robot",
        joint_names=["move1", "move2", "move3", "rotate1", "rotate2"],
    )


# ==========================================
# 2. 观测空间配置
# ==========================================
@configclass
class PaintingObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_state = ObsTerm(
            func=custom_observations.current_ee_state,
            params={"asset_cfg": SceneEntityCfg("robot")}
        )
        radar_perception = ObsTerm(
            func=custom_observations.radar_depth_and_normal,
            params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")}
        )
        canvas_map = ObsTerm(func=custom_observations.unpainted_minimap)
        spray_plan = ObsTerm(func=custom_observations.spray_plan_signal)
        if os.environ.get("PAINTING_ENABLE_PROCESS_OBS", "0") == "1":
            process_params = ObsTerm(func=custom_observations.spray_process_parameters)
        tracking_error = ObsTerm(
            func=custom_observations.expert_tracking_error,
            params={"asset_cfg": SceneEntityCfg("robot")}
        )
        expert_action = ObsTerm(
            func=custom_observations.expert_action_hint,
            params={"asset_cfg": SceneEntityCfg("robot")}
        )
        look_ahead = ObsTerm(  # 前方曲率探测 + 法向量差分 (9 维)
            func=custom_observations.look_ahead_path,
            params={"asset_cfg": SceneEntityCfg("robot")}
        )
        if os.environ.get("PAINTING_ENABLE_SURFACE_GEOMETRY_OBS", "0") == "1":
            surface_geometry = ObsTerm(
                func=custom_observations.surface_geometry_state,
                params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")},
            )
        previous_action = ObsTerm(func=last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# ==========================================
# 3. 奖励函数配置
# ==========================================
@configclass
class PaintingRewardsCfg:
    # -----------------------------------------
    # 🛤️ 路径追踪 (权重 600) — 严格时间匹配，3D 统一追踪
    # 第 i 步追第 i 个航点。exp(-d × 4.0)，sigma ≈ 0.25m。
    # 不拆分 XZ/Y——当 Y 偏大时自然给予低分，不是硬设为 0。
    # -----------------------------------------
    path_tracking = RewardTerm(
        func=custom_rewards.reward_path_tracking,
        weight=4500.0,
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")},
    )
    joint_trajectory_tracking = RewardTerm(
        func=custom_rewards.reward_joint_trajectory_tracking,
        weight=4500.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    rotary_trajectory_tracking = RewardTerm(
        func=custom_rewards.reward_rotary_trajectory_tracking,
        weight=3000.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    expert_action_imitation = RewardTerm(
        func=custom_rewards.reward_expert_action_imitation,
        weight=float(os.environ.get("PAINTING_EXPERT_ACTION_WEIGHT", "1200.0")),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # -----------------------------------------
    # 🎨 漆膜覆盖 (权重 200) — 核心任务奖励
    # 双门控：① 喷枪开启 + ② 枪在板前 0.02~1.50m
    # 朝向加成：RayCaster 命中板材（正对）→ 4 倍质量分；背对 → 1 倍
    # 靶距质量因子 (核心 0.35m, sigma=0.20)
    # -----------------------------------------
    paint_coverage = RewardTerm(
        func=custom_rewards.reward_paint_coverage,
        weight=150.0,
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")}
    )
    process_execution = RewardTerm(
        func=custom_rewards.reward_process_execution,
        weight=1000.0,
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")},
    )
    # -----------------------------------------
    # 📏 靶距热墙 (权重 400) — 靶距奖励+热墙驱动
    # 高斯奖励中心 0.35m (sigma=0.10)，<0.35m 指数惩罚驱离
    # -----------------------------------------
    standoff_stability = RewardTerm(
        func=custom_rewards.reward_standoff,
        weight=120.0,
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")}
    )
    # -----------------------------------------
    # 🎯 法向量对齐 (权重 100) — 喷枪+轴指向 +Y 朝向板面
    # cos(θ)=1 → 完美正对 (+1分)；cos(θ)=-1 → 背对 (重罚 ×10)
    # -----------------------------------------
    spray_alignment = RewardTerm(
        func=custom_rewards.reward_spray_alignment,
        weight=float(os.environ.get("PAINTING_SPRAY_ALIGNMENT_WEIGHT", "250.0")),
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")},
    )
    tcp_speed_tracking = RewardTerm(
        func=custom_rewards.reward_tcp_speed_tracking,
        weight=float(os.environ.get("PAINTING_TCP_SPEED_WEIGHT", "0.0")),
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")},
    )
    film_uniformity = RewardTerm(
        func=custom_rewards.reward_film_uniformity,
        weight=180.0,
    )
    spray_trigger_guidance = RewardTerm(
        func=custom_rewards.reward_spray_trigger_guidance,
        weight=1600.0,
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")},
    )
    # -----------------------------------------
    # ⚡ 节能 (权重 -0.5) — 抑制关节速度
    # 关节速度 L2 范数惩罚，鼓励平滑低能耗轨迹
    # -----------------------------------------
    energy_penalty = RewardTerm(
        func=custom_rewards.penalty_energy,
        weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # -----------------------------------------
    # 💀 碰撞致命 (权重 -2000) — 最终安全防线
    # 喷枪距板面 <0.02m 时直接扣 2000 分
    # ⚠️ 注：碰撞终止阈值为 0.02m（在 PaintingTerminationsCfg 中配置）
    # -----------------------------------------
    collision_death = RewardTerm(
        func=custom_rewards.penalty_collision_death,
        weight=1.0,
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")},
    )
    invalid_spray = RewardTerm(
        func=custom_rewards.penalty_invalid_spray,
        weight=1.0,
        params={"sensor_cfg": SceneEntityCfg("spray_gun_sensor")},
    )
    # -----------------------------------------
    # 🧈 动作平滑 (权重 -0.02) — 抑制动作抖动
    # -----------------------------------------
    action_smoothing = RewardTerm(func=mdp.action_rate_l2, weight=-0.02)


# ==========================================
# 3.5. 事件配置 (降落伞 RSI 机制)
# ==========================================
@configclass
class PaintingEventsCfg:
    reset_to_trajectory = EventTerm(
        func=custom_events.reset_to_trajectory,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


# ==========================================
# 4. 物理场景配置
# ==========================================
@configclass
class PaintingSceneCfg(InteractiveSceneCfg):
    """喷涂场景配置 - 支持静态板材（默认）和动态 block 加载。

    静态模式 (DEFAULT_BLOCK_NAME is None):
      使用下方硬编码的 MeshCuboidCfg 工件。

    动态模式 (block_name 被设置):
      使用 build_dynamic(block_name) 构造，加载 data/blocks/<name>/block_local.usd。
      工件在原点，环境间距根据边界框自动计算。
    """

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            visible=True,
            physics_material=None,
        ),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0), intensity=800.0),
    )

    # ---- 工件 (默认：静态板材) ----
    # 动态模式通过 build_dynamic() 类方法覆盖此字段
    workpiece: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Workpiece",
        spawn=sim_utils.MeshCuboidCfg(
            size=(2.5, 0.05, 1.5),  # X长, Y厚, Z高
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(1.5, 2.0, 1.24),
        ),
    )

    @classmethod
    def build_dynamic(cls, block_name: str, num_envs: int = 4096, **kwargs):
        """为指定 block 构建动态场景配置。

        Args:
            block_name: data/blocks/<name> 下的 block 名称。
            num_envs: 并行环境数。
            **kwargs: 透传给 InteractiveSceneCfg。
        """
        # 加载 block info
        info = load_block_info(block_name)
        bbox = info["bounding_box"]
        size = bbox["size"]
        usd_path = get_block_usd_path(block_name)

        if not os.path.exists(usd_path):
            raise FileNotFoundError(
                f"找不到 {usd_path}。请先运行:\n"
                f"  isaaclab.bat -p vision/convert_obj_to_usd.py --block {block_name}"
            )

        # 动态间距
        env_spacing = max(size) + 1.0
        print(f"[INFO] 动态工件: {block_name}")
        print(f"       边界框: {size[0]:.3f} × {size[1]:.3f} × {size[2]:.3f}")
        print(f"       环境间距: {env_spacing:.3f}m")
        print(f"       USD: {usd_path}")

        # 构造实例（继承 ground/dome_light/robot 等其余配置）
        cfg = cls(num_envs=num_envs, env_spacing=env_spacing, **kwargs)
        # 覆盖 workpiece 为动态 USD 工件
        cfg.workpiece = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Workpiece",
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd_path,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True,
                    kinematic_enabled=True,
                    max_depenetration_velocity=1.0,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DEFAULT_DYNAMIC_WORKPIECE_POS,  # 归一化 block 放入机器人可达工作区
            ),
        )
        return cfg

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ROBOT_USD_PATH),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 2.48),
            # Isaac Sim 6 / Isaac Lab 3 runtime configuration uses xyzw.
            rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos={
                "move1": 0.0,
                "move2": 0.0,
                "move3": 0.0,
                "rotate1": 0.0,
                "rotate2": 0.0,
            },
        ),
        actuators={
            "gantry_arm": ImplicitActuatorCfg(
                joint_names_expr=["move.*", "rotate.*"],
                effort_limit_sim=400.0,
                velocity_limit_sim=2.0,
                stiffness=1e5,
                damping=1e3,
            ),
        },
    )

    # ==========================================
    # RayCaster 距离采样
    # ==========================================
    spray_gun_sensor: RayCasterCfg = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Link_5",
        offset=RayCasterCfg.OffsetCfg(
            pos=T_LINK5_LEGACY_SENSOR_TRANSLATION_M,
            # GridPattern 只作为距离/命中诊断传感器使用。
            # 真正的漆膜覆盖在 custom_rewards.py 中按喷枪物理 +X 投影为圆形喷幅计算。
            # Separately-versioned legacy RayCaster/GridPattern frame.  It is
            # never used as the physical spray TCP.
            # wxyz is converted explicitly to Isaac's xyzw boundary here.
            rot=_LEGACY_SENSOR_QUAT_XYZW,
        ),
        # RayCaster 只需要一个合法 prim 来提取网格几何数据用于 Warp 初始化
        mesh_prim_paths=["/World/envs/env_0/Workpiece"],
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.5, 0.5]),
        max_distance=2.0,
        # 默认关闭，避免射线未命中时 Isaac Lab debug marker 对 0 个点抛异常。
        # 需要可视化时用 scripts/diagnose_coordinates.py --debug_ray 打开。
        debug_vis=False,
    )


# ==========================================
# 5. 总指挥塔
# ==========================================
@configclass
class PaintingTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    collision = DoneTerm(
        func=custom_events.collision_detected,
        params={
            "sensor_cfg": SceneEntityCfg("spray_gun_sensor"),
            "min_clearance": 0.08,
        },
    )
    if os.environ.get("PAINTING_DISABLE_INVALID_SPRAY_TERMINATION", "0") != "1":
        invalid_spray = DoneTerm(
            func=custom_events.invalid_spray_detected,
            params={
                "sensor_cfg": SceneEntityCfg("spray_gun_sensor"),
                "margin": 0.10,
                "min_standoff": 0.28,
                "max_standoff": 0.70,
                "min_alignment_cos": math.cos(
                    math.radians(float(os.environ.get("PAINTING_INVALID_SPRAY_TERMINATION_ALIGNMENT_DEG", "10.0")))
                ),
                "grace_steps": int(os.environ.get("PAINTING_INVALID_SPRAY_GRACE_STEPS", "18")),
            },
        )


@configclass
class PaintingEnvCfg(ManagerBasedRLEnvCfg):
    scene: PaintingSceneCfg = PaintingSceneCfg(num_envs=4096, env_spacing=5.0)

    actions: PaintingActionsCfg = PaintingActionsCfg()
    observations: PaintingObservationsCfg = PaintingObservationsCfg()
    events: PaintingEventsCfg = PaintingEventsCfg()
    rewards: PaintingRewardsCfg = PaintingRewardsCfg()
    terminations: PaintingTerminationsCfg = PaintingTerminationsCfg()

    episode_length_s = 36.0

    def __post_init__(self):
        self.decimation = 2
        self.sim.dt = 0.01
