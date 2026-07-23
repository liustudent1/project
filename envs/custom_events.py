# ==============================================================================
# 自定义事件机制 (Custom Events)
# 负责在回合结束或开始时，对环境和机器人状态进行干预
# ==============================================================================

import os

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from envs import surface_metadata
from envs.gantry_kinematics import spray_tcp_from_robot_data, quat_rotate
from envs.tool_frames import SPRAY_AXIS_TCP
from envs.isaaclab3_compat import torch_view


def collision_detected(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, min_clearance: float = 0.05) -> torch.Tensor:
    """碰撞终止：仅当喷枪在板面前方且距离 < min_clearance 时触发。

    板面Y坐标动态读取（静态=1.975，动态优先 board_constants["board_surface_y"]）。
    """
    pos_local, _ = spray_tcp_from_robot_data(
        env.scene["robot"], env.scene.env_origins
    )

    # 喷枪在表面法向反侧时为正距离。
    dist_to_board = surface_metadata.signed_distance_to_surface(env, pos_local)
    return (dist_to_board >= 0) & (dist_to_board < min_clearance)


def invalid_spray_detected(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    margin: float = 0.10,
    min_standoff: float = 0.28,
    max_standoff: float = 0.70,
    min_alignment_cos: float = 0.985,
    grace_steps: int = 12,
) -> torch.Tensor:
    """Terminate only after sustained invalid active spraying.

    A single noisy on/off action should be punished by reward terms, not end
    the episode before the policy can learn the planned spray rhythm.
    """
    if not hasattr(env, "spray_trigger") and not hasattr(env, "spray_command"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    nozzle_pos, quat = spray_tcp_from_robot_data(
        env.scene["robot"], env.scene.env_origins
    )
    spray_dir = quat_rotate(quat, SPRAY_AXIS_TCP)
    spray_dir = spray_dir / (torch.linalg.norm(spray_dir, dim=1, keepdim=True) + 1e-8)

    t, hit, hit_u, hit_v, denom = surface_metadata.project_ray_to_surface(env, nozzle_pos, spray_dir)
    extent_u, extent_v = surface_metadata.surface_extents(env)
    inside = (
        (hit_u >= -extent_u / 2 - margin)
        & (hit_u <= extent_u / 2 + margin)
        & (hit_v >= -extent_v / 2 - margin)
        & (hit_v <= extent_v / 2 + margin)
    )
    valid = (denom > 1e-4) & (t > min_standoff) & (t < max_standoff) & inside
    local_normal = surface_metadata.surface_normal_at(env, hit)
    align_cos = torch.sum(spray_dir * local_normal, dim=1)
    valid = valid & (align_cos > min_alignment_cos)
    planned_on = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if hasattr(env, "expert_spray_mask"):
        if hasattr(env, "trajectory_progress_buf") and os.environ.get("PAINTING_ENABLE_PHASE_TRACKING", "0") == "1":
            step = env.trajectory_progress_buf
        else:
            step = env.episode_length_buf - 1
            if hasattr(env, "traj_offset_buf"):
                step = step + env.traj_offset_buf
        step = step.clamp(0, env.expert_spray_mask.shape[0] - 1).long()
        planned_on = env.expert_spray_mask.to(env.device).bool()[step]

    command_on = env.spray_command if hasattr(env, "spray_command") else env.spray_trigger
    invalid_active = command_on & planned_on & (~valid)

    if not hasattr(env, "invalid_spray_count"):
        env.invalid_spray_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env.invalid_spray_count = torch.where(
        invalid_active,
        env.invalid_spray_count + 1,
        torch.zeros_like(env.invalid_spray_count),
    )
    return env.invalid_spray_count >= int(grace_steps)


def reset_to_trajectory(env: ManagerBasedEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """多轨迹降落伞机制：重置时从轨迹字典中随机选取一条轨迹，
    随机选起始点，将机器人空降到对应关节状态。
    """
    robot = env.scene[asset_cfg.name]

    # 洗净虚拟板材
    if hasattr(env, "paint_grid"):
        env.paint_grid[env_ids] = 0.0
    if hasattr(env, "invalid_spray_count"):
        env.invalid_spray_count[env_ids] = 0
    if hasattr(env, "_paint_speed_initialized"):
        env._paint_speed_initialized[env_ids] = False
    if hasattr(env, "_tcp_speed_reward_initialized"):
        env._tcp_speed_reward_initialized[env_ids] = False

    deposit_min = float(os.environ.get("PAINT_DEPOSIT_RATE_MIN", os.environ.get("PAINT_DEPOSIT_RATE", "0.075")))
    deposit_max = float(os.environ.get("PAINT_DEPOSIT_RATE_MAX", os.environ.get("PAINT_DEPOSIT_RATE", "0.075")))
    if not hasattr(env, "paint_deposit_rate"):
        env.paint_deposit_rate = torch.full((env.num_envs,), deposit_min, device=env.device)
    if abs(deposit_max - deposit_min) < 1e-9:
        env.paint_deposit_rate[env_ids] = deposit_min
    else:
        lo = min(deposit_min, deposit_max)
        hi = max(deposit_min, deposit_max)
        env.paint_deposit_rate[env_ids] = torch.empty(len(env_ids), device=env.device).uniform_(lo, hi)

    profile_min = float(os.environ.get("SPRAY_PROFILE_SIGMA_FACTOR_MIN", os.environ.get("SPRAY_PROFILE_SIGMA_FACTOR", "0.0")))
    profile_max = float(os.environ.get("SPRAY_PROFILE_SIGMA_FACTOR_MAX", os.environ.get("SPRAY_PROFILE_SIGMA_FACTOR", "0.0")))
    if not hasattr(env, "spray_profile_sigma_factor"):
        env.spray_profile_sigma_factor = torch.full((env.num_envs,), profile_min, device=env.device)
    if abs(profile_max - profile_min) < 1e-9:
        env.spray_profile_sigma_factor[env_ids] = profile_min
    else:
        lo = min(profile_min, profile_max)
        hi = max(profile_min, profile_max)
        env.spray_profile_sigma_factor[env_ids] = torch.empty(len(env_ids), device=env.device).uniform_(lo, hi)

    # ---- 多轨迹随机选取 ----
    if hasattr(env, "expert_trajectories") and env.expert_trajectories:
        keys = list(env.expert_trajectories.keys())
        chosen = keys[torch.randint(0, len(keys), (1,), device=env.device).item()]
        env.trajectory_tensor = env.expert_trajectories[chosen].to(env.device)
        env.trajectory_length = env.trajectory_tensor.shape[0]
        if hasattr(env, "active_expert"):
            env.active_expert = chosen
    # ----

    if not hasattr(env, "trajectory_length") or not hasattr(env, "trajectory_tensor"):
        default_pos = torch_view(
            robot.data.default_joint_pos,
            name="robot.data.default_joint_pos",
        )[env_ids].detach().clone()
        default_vel = torch.zeros_like(default_pos)
        robot.write_joint_position_to_sim_index(
            position=default_pos,
            env_ids=env_ids,
        )
        robot.write_joint_velocity_to_sim_index(
            velocity=default_vel,
            env_ids=env_ids,
        )
        return

    episode_steps = int(getattr(env, "max_episode_length", env.trajectory_length))
    rollout_window = min(env.trajectory_length, episode_steps)
    max_start_step = max(1, env.trajectory_length - rollout_window + 1)
    random_starts = torch.randint(0, max_start_step, (len(env_ids),), device=env.device)
    target_joint_pos = env.trajectory_tensor[random_starts]

    if hasattr(env, "traj_offset_buf"):
        env.traj_offset_buf[env_ids] = random_starts
    if hasattr(env, "trajectory_progress_buf"):
        env.trajectory_progress_buf[env_ids] = random_starts
    if hasattr(env, "trajectory_phase_stall_buf"):
        env.trajectory_phase_stall_buf[env_ids] = 0

    zero_velocity = torch.zeros_like(target_joint_pos)
    robot.write_joint_position_to_sim_index(
        position=target_joint_pos,
        env_ids=env_ids,
    )
    robot.write_joint_velocity_to_sim_index(
        velocity=zero_velocity,
        env_ids=env_ids,
    )
