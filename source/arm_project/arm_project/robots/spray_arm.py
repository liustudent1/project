import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

from envs.project_paths import ROBOT_USD_PATH

# 1) 你的 moxing2 机械臂的 USD 路径（请根据实际情况修改）
MOXING2_USD_PATH = str(ROBOT_USD_PATH)

# 2) 喷涂机械臂的 Articulation 配置
SPRAY_ARM_CFG = ArticulationCfg(
    # 在多环境场景中，每个 env 的机械臂 prim 路径模式
    prim_path="{ENV_REGEX_NS}/SprayArm",
    # 从 USD 文件生成这个 articulation
    spawn=sim_utils.UsdFileCfg(
        usd_path=MOXING2_USD_PATH,
        # 如需调整缩放或初始姿态，可加 scale/orientation
        # scale=(1.0, 1.0, 1.0),
        # orientation=sim_utils.YawPitchRollCfg(yaw=0.0, pitch=0.0, roll=0.0),
    ),
    # 执行器配置
    actuators={
        # 这里用一个隐式执行器组控制所有关节：
        # move1, move2, move3 (prismatic) + rotate1, rotate2 (revolute)
        "arm_acts": ImplicitActuatorCfg(
            # 根据 URDF 中的关节名字写正则匹配
            joint_names_expr=[r"move1", r"move2", r"move3", r"rotate1", r"rotate2"],
            effort_limit_sim=400.0,
            velocity_limit_sim=2.0,
            damping=1.0e3,
            stiffness=1.0e5,
        )
    },
)
