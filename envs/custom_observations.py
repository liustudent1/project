import os

import torch
import torch.nn.functional as F
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from envs import surface_metadata
from envs.gantry_kinematics import spray_tcp_from_robot_data
from envs.isaaclab3_compat import torch_view

ACTION_SCALE = 0.02
NOMINAL_DEPOSIT_RATE = 0.075
NOMINAL_CONE_HALF_ANGLE_DEG = 12.0
NOMINAL_STANDOFF = 0.35


def _expert_step(env: ManagerBasedRLEnv, length: int, step_shift: int = 0) -> torch.Tensor:
    if hasattr(env, "trajectory_progress_buf") and os.environ.get("PAINTING_ENABLE_PHASE_TRACKING", "0") == "1":
        step = env.trajectory_progress_buf + step_shift
    else:
        step = env.episode_length_buf + step_shift
        if hasattr(env, "traj_offset_buf"):
            step = step + env.traj_offset_buf
    return step.clamp(0, length - 1).long()


def current_ee_state(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """观测 1：自身 5 关节状态感知"""
    robot = env.scene[asset_cfg.name]
    return torch_view(robot.data.joint_pos, name="robot.data.joint_pos")


def unpainted_minimap(env: ManagerBasedRLEnv) -> torch.Tensor:
    """观测 2：微缩漆膜热力图 (5x5)，让 AI 看到哪里厚、哪里薄"""
    if not hasattr(env, "paint_grid"):
        GRID_RES = 40
        env.paint_grid = torch.zeros((env.num_envs, GRID_RES, GRID_RES), device=env.device)
    grid_unsqueeze = env.paint_grid.unsqueeze(1)
    minimap = F.adaptive_avg_pool2d(grid_unsqueeze, (5, 5))
    return minimap.view(env.num_envs, -1)


def spray_plan_signal(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Current and near-future expert spray switch plan.

    This makes the logical gun switch learnable instead of asking the policy to
    infer on/off timing only from sparse rewards.
    """
    if not hasattr(env, "expert_spray_mask"):
        return torch.zeros(env.num_envs, 3, device=env.device)
    mask = env.expert_spray_mask.to(env.device).float()
    n = mask.shape[0]
    now = _expert_step(env, n)
    soon = _expert_step(env, n, step_shift=5)
    later = _expert_step(env, n, step_shift=15)
    return torch.stack([mask[now], mask[soon], mask[later]], dim=1)


def spray_process_parameters(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Spray-process parameters for adaptive policies.

    This is intentionally optional because enabling it changes observation
    dimensionality and therefore requires a matching policy checkpoint.
    """
    if hasattr(env, "paint_deposit_rate"):
        deposit_rate = env.paint_deposit_rate.to(env.device)
    else:
        deposit_rate = torch.full(
            (env.num_envs,),
            float(os.environ.get("PAINT_DEPOSIT_RATE", str(NOMINAL_DEPOSIT_RATE))),
            device=env.device,
        )
    cone_half_angle = torch.full(
        (env.num_envs,),
        float(os.environ.get("SPRAY_CONE_HALF_ANGLE_DEG", str(NOMINAL_CONE_HALF_ANGLE_DEG))),
        device=env.device,
    )
    if hasattr(env, "spray_profile_sigma_factor"):
        profile_sigma = env.spray_profile_sigma_factor.to(env.device)
    else:
        profile_sigma = torch.full(
            (env.num_envs,),
            float(os.environ.get("SPRAY_PROFILE_SIGMA_FACTOR", "0.0")),
            device=env.device,
        )
    target_standoff = torch.full((env.num_envs,), NOMINAL_STANDOFF, device=env.device)
    return torch.stack(
        [
            deposit_rate / NOMINAL_DEPOSIT_RATE,
            cone_half_angle / NOMINAL_CONE_HALF_ANGLE_DEG,
            target_standoff / NOMINAL_STANDOFF,
            profile_sigma,
        ],
        dim=1,
    )


def expert_action_hint(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Expert relative action hint for the 5 joints plus spray switch."""
    hint = torch.zeros(env.num_envs, 6, device=env.device)
    if not hasattr(env, "trajectory_tensor") or not hasattr(env, "trajectory_length"):
        return hint

    robot = env.scene[asset_cfg.name]
    current = torch_view(robot.data.joint_pos, name="robot.data.joint_pos")
    next_step = _expert_step(env, env.trajectory_length, step_shift=1)
    next_target = env.trajectory_tensor[next_step].to(env.device)
    hint[:, :5] = torch.clamp((next_target - current) / ACTION_SCALE, min=-1.0, max=1.0)

    if hasattr(env, "expert_spray_mask"):
        spray_step = _expert_step(env, env.expert_spray_mask.shape[0])
        desired_on = env.expert_spray_mask.to(env.device).bool()[spray_step]
        hint[:, 5] = torch.where(
            desired_on,
            torch.ones(env.num_envs, device=env.device),
            -torch.ones(env.num_envs, device=env.device),
        )
    return hint


def radar_depth_and_normal(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """观测 3：喷枪到表面的法向距离 + 表面局部 u/v 偏移。"""
    pos_local, _ = spray_tcp_from_robot_data(
        env.scene["robot"], env.scene.env_origins
    )  # [N, 3]

    surface_center = surface_metadata.surface_center(env)
    u_axis, v_axis = surface_metadata.surface_frame(env)
    dist_to_board = surface_metadata.signed_distance_to_surface(env, pos_local)
    num_rays = 25
    dist_encoded = dist_to_board.unsqueeze(1).repeat(1, num_rays)
    clamped_dist = torch.clamp(dist_encoded, max=2.0)

    rel = pos_local - surface_center.unsqueeze(0)
    u_offset = torch.sum(rel * u_axis.unsqueeze(0), dim=1)
    v_offset = torch.sum(rel * v_axis.unsqueeze(0), dim=1)
    pos_info = torch.stack([u_offset, v_offset, dist_to_board], dim=1)  # [N, 3]

    return torch.cat([clamped_dist, pos_info], dim=-1)  # 25+3=28


def surface_geometry_state(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Nine-dimensional local geometry state for plane-to-curve transfer.

    Layout: local spray normal (3), principal curvature magnitudes (2),
    future normal change per metre (1), normalized boundary distance (1),
    normalized target speed (1), and region code (plane=0/curved=1) (1).
    """
    nozzle_pos, _ = spray_tcp_from_robot_data(
        env.scene["robot"], env.scene.env_origins
    )
    props = surface_metadata.surface_properties_at(env, nozzle_pos)
    local_normal = props[1]
    curvatures = props[-1]
    extent_u, extent_v = surface_metadata.surface_extents(env)
    boundary_scale = max(0.5 * min(extent_u, extent_v), 1e-4)
    boundary = torch.clamp(surface_metadata.boundary_distance_at(env, nozzle_pos) / boundary_scale, -1.0, 1.0)

    normal_change_rate = torch.zeros(env.num_envs, device=env.device)
    target_speed = torch.full((env.num_envs,), 0.35, device=env.device)
    if hasattr(env, "expert_positions") and hasattr(env, "expert_normals") and env.expert_normals is not None:
        length = env.expert_positions.shape[0]
        now = _expert_step(env, length)
        ahead = _expert_step(env, length, step_shift=5)
        ds = torch.linalg.norm(env.expert_positions[ahead] - env.expert_positions[now], dim=1)
        dn = torch.linalg.norm(env.expert_normals[ahead] - env.expert_normals[now], dim=1)
        normal_change_rate = dn / torch.clamp(ds, min=1e-3)
        if hasattr(env, "expert_target_speed"):
            target_speed = env.expert_target_speed[ahead].to(env.device)

    region_code = torch.full(
        (env.num_envs,),
        1.0 if surface_metadata.is_curved_surface(env) else 0.0,
        device=env.device,
    )
    return torch.cat(
        [
            local_normal,
            curvatures,
            normal_change_rate.unsqueeze(1),
            boundary.unsqueeze(1),
            (target_speed / 0.35).unsqueeze(1),
            region_code.unsqueeze(1),
        ],
        dim=1,
    )


def look_ahead_path(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """观测 3.5：前方路径曲率探测 (Look-ahead)。

    从 expert_positions 中提取当前步 t→t+5→t+10 的方向变化，全 GPU 张量计算。
    返回 9 维：当前方向(3) + 快照方向(3) + 法向量差分(3)。
    """
    if not hasattr(env, "expert_positions"):
        return torch.zeros(env.num_envs, 9, device=env.device)

    N = env.expert_positions.shape[0]
    t_now = _expert_step(env, N, step_shift=-1)
    t_ahead = _expert_step(env, N, step_shift=5)
    t_further = _expert_step(env, N, step_shift=10)

    pos_now = env.expert_positions[t_now]  # [N, 3]
    pos_ahead = env.expert_positions[t_ahead]  # [N, 3]
    pos_further = env.expert_positions[t_further]  # [N, 3]

    # 方向向量
    dir_now = pos_ahead - pos_now
    dir_now = dir_now / (torch.norm(dir_now, dim=1, keepdim=True) + 1e-8)

    dir_ahead = pos_further - pos_ahead
    dir_ahead = dir_ahead / (torch.norm(dir_ahead, dim=1, keepdim=True) + 1e-8)

    # ===== 提前量法向量差分 (Task 2) =====
    # 喷枪前进方向归一化 → 沿方向延展 0.05 m (全 GPU 张量计算)
    if hasattr(env, "expert_normals") and env.expert_normals is not None:
        normal_now = env.expert_normals[t_now]  # [N, 3]
        # 在时间轴上取 t_ahead 处的法向量 (代表"未来"表面)
        normal_ahead = env.expert_normals[t_ahead]  # [N, 3]
        normal_diff = normal_ahead - normal_now  # [N, 3]
    else:
        normal_diff = torch.zeros(env.num_envs, 3, device=env.device)

    return torch.cat([dir_now, dir_ahead, normal_diff], dim=1)  # 9 维


def expert_tracking_error(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """观测 4：抄作业误差 (用于第一阶段模仿学习)"""
    robot = env.scene[asset_cfg.name]
    current_joints = torch_view(
        robot.data.joint_pos,
        name="robot.data.joint_pos",
    )

    if hasattr(env, "trajectory_tensor") and hasattr(env, "trajectory_length"):
        current_steps = _expert_step(env, env.trajectory_length)
        expert_joints = env.trajectory_tensor[current_steps]
        return current_joints - expert_joints

    if not hasattr(env, "expert_trajectory_tensor"):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        traj_path = os.path.join(project_root, "data", "expert_trajectory.pt")
        env.expert_trajectory_tensor = torch.load(traj_path, map_location=env.device)
        env.expert_trajectory_length = env.expert_trajectory_tensor.shape[0]

    current_steps = env.episode_length_buf.clamp(min=0, max=env.expert_trajectory_length - 1)
    expert_joints = env.expert_trajectory_tensor[current_steps]

    return current_joints - expert_joints
