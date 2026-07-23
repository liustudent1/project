from __future__ import annotations

import torch
import torch.nn.functional as functional

from isaaclab.managers import SceneEntityCfg

from envs.gantry_kinematics import (
    JOINT_LIMITS,
    joint_positions_to_spray_tcp_pose,
    quat_rotate,
)
from envs.isaaclab3_compat import torch_snapshot, torch_view
from envs.tool_frames import SPRAY_AXIS_TCP
from envs.region_autonomous.first_task import RectangularRegionTaskSpec


GRID_SCALES = (16, 8, 4)
GRID_CHANNELS = 6
GRID_OBSERVATION_DIM = GRID_CHANNELS * sum(scale * scale for scale in GRID_SCALES)
ROBOT_OBSERVATION_DIM = 38
TOTAL_OBSERVATION_DIM = GRID_OBSERVATION_DIM + ROBOT_OBSERVATION_DIM


def _runtime_task(env) -> RectangularRegionTaskSpec:
    task = getattr(env, "autonomous_region_task", None)
    if task is None:
        raise RuntimeError("region autonomous task was not loaded from RegionTaskLoader")
    return task


def autonomous_multiscale_grid(env) -> torch.Tensor:
    if not hasattr(env, "autonomous_paint_grid"):
        return torch.zeros(
            (env.num_envs, GRID_OBSERVATION_DIM),
            device=env.device,
        )
    grid = env.autonomous_paint_grid
    target = env.autonomous_target_mask.float().unsqueeze(0).expand(env.num_envs, -1, -1)
    forbidden = env.autonomous_forbidden_mask.float().unsqueeze(0).expand(env.num_envs, -1, -1)
    paint_config = env.autonomous_paint_updater.config
    thickness = torch.clamp(grid / paint_config.h_max, min=0.0, max=2.0)
    deficit = torch.clamp(
        (paint_config.h_min - grid) / paint_config.h_min,
        min=0.0,
        max=1.0,
    )
    boundary = env.autonomous_boundary_distance
    boundary = boundary / torch.clamp(boundary.max(), min=1.0e-8)
    boundary = boundary.unsqueeze(0).expand(env.num_envs, -1, -1)
    reachability = env.autonomous_reachability.unsqueeze(0).expand(
        env.num_envs, -1, -1
    )
    channels = torch.stack(
        (target, forbidden, thickness, deficit, boundary, reachability),
        dim=1,
    )
    pooled = [
        functional.adaptive_avg_pool2d(channels, (scale, scale)).flatten(start_dim=1)
        for scale in GRID_SCALES
    ]
    return torch.cat(pooled, dim=1)


def autonomous_robot_vector(
    env,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    task = _runtime_task(env)
    robot = env.scene[asset_cfg.name]
    joint = torch_view(robot.data.joint_pos, name="robot.data.joint_pos")[:, :5]
    lower = torch.tensor(
        [JOINT_LIMITS[name][0] for name in JOINT_LIMITS],
        device=env.device,
    )
    upper = torch.tensor(
        [JOINT_LIMITS[name][1] for name in JOINT_LIMITS],
        device=env.device,
    )
    joint_norm = 2.0 * (joint - lower) / (upper - lower) - 1.0
    tcp, _ = joint_positions_to_spray_tcp_pose(joint)
    center = torch.tensor(task.surface_center, device=env.device)
    axis_u = torch.tensor(task.surface_u, device=env.device)
    axis_v = torch.tensor(task.surface_v, device=env.device)
    normal = torch.tensor(task.surface_normal, device=env.device)
    relative = tcp - center
    tcp_local = torch.stack(
        (
            relative @ axis_u,
            relative @ axis_v,
            -(relative @ normal),
        ),
        dim=1,
    )
    desired_rotary = task.entry_joints()[3:5].to(env.device)
    orientation_error = joint[:, 3:5] - desired_rotary.unsqueeze(0)
    scan_direction = torch.tensor(task.scan_direction, device=env.device).expand(
        env.num_envs,
        -1,
    )
    exits = task.exit_tcp_positions().to(env.device)
    exit_relative = exits - center
    exit_local = torch.stack(
        (
            exit_relative @ axis_u,
            exit_relative @ axis_v,
            -(exit_relative @ normal),
            torch.zeros(2, device=env.device),
            torch.zeros(2, device=env.device),
        ),
        dim=1,
    ).reshape(1, 10).expand(env.num_envs, -1)
    exit_mask = torch.ones((env.num_envs, 2), device=env.device)
    conditions = task.task_conditions
    process = torch.tensor(
        [
            conditions["target_thickness"],
            conditions["h_min"],
            conditions["h_max"],
        ],
        device=env.device,
    ) / float(conditions["h_max"])
    process = process.expand(env.num_envs, -1)
    remaining = (
        1.0
        - env.episode_length_buf.float().unsqueeze(1)
        / max(1, env.max_episode_length)
    ).clamp(0.0, 1.0)
    previous_action = getattr(
        env,
        "policy_actions",
        torch.zeros((env.num_envs, 6), device=env.device),
    )
    spray = getattr(
        env,
        "spray_effective_trigger",
        torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
    ).float().unsqueeze(1)
    if hasattr(env, "autonomous_paint_grid"):
        core = env.autonomous_core_mask.unsqueeze(0)
        core_count = torch.clamp(core.sum(), min=1)
        coverage = (
            ((env.autonomous_paint_grid >= conditions["h_min"]) & core).sum(dim=(1, 2))
            / core_count
        )
        underpaint = (
            ((env.autonomous_paint_grid < conditions["h_min"]) & core).sum(dim=(1, 2))
            / core_count
        )
        overpaint = (
            ((env.autonomous_paint_grid > conditions["h_max"]) & core).sum(dim=(1, 2))
            / core_count
        )
        statistics = torch.stack((coverage, underpaint, overpaint), dim=1)
    else:
        statistics = torch.zeros((env.num_envs, 3), device=env.device)
    result = torch.cat(
        (
            joint_norm,
            tcp_local,
            orientation_error,
            scan_direction,
            exit_local,
            exit_mask,
            process,
            remaining,
            previous_action,
            spray,
            statistics,
        ),
        dim=1,
    )
    if result.shape[1] != ROBOT_OBSERVATION_DIM:
        raise RuntimeError(
            f"autonomous robot observation changed: {result.shape[1]} != {ROBOT_OBSERVATION_DIM}"
        )
    return result


def reward_deficit_reduction(env) -> torch.Tensor:
    return env.autonomous_deficit_reduction


def reward_useful_deposit(env) -> torch.Tensor:
    return env.autonomous_useful_deposit


def penalty_new_overpaint(env) -> torch.Tensor:
    return env.autonomous_new_overpaint


def penalty_forbidden_deposition_ratio(env) -> torch.Tensor:
    return env.autonomous_forbidden_deposition_ratio


def penalty_cross_region_deposition_ratio(env) -> torch.Tensor:
    return env.autonomous_cross_region_deposition_ratio


def reward_process_validity(env) -> torch.Tensor:
    command = getattr(
        env,
        "spray_command",
        torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
    )
    valid = env.autonomous_last_valid_spray
    return torch.where(
        command,
        torch.where(valid, torch.ones_like(command, dtype=torch.float32), -torch.ones_like(command, dtype=torch.float32)),
        torch.zeros_like(command, dtype=torch.float32),
    )


def reward_exit_progress(
    env,
) -> torch.Tensor:
    distance = _minimum_exit_distance(env)
    if not hasattr(env, "autonomous_previous_exit_distance"):
        env.autonomous_previous_exit_distance = distance.detach().clone()
        return torch.zeros_like(distance)
    previous = env.autonomous_previous_exit_distance
    initialized = torch.isfinite(previous)
    progress = torch.where(initialized, previous - distance, torch.zeros_like(distance))
    env.autonomous_previous_exit_distance = distance.detach().clone()
    return progress * autonomous_coating_qualified(env).float()


def reward_success(env) -> torch.Tensor:
    return autonomous_success(env).float()


def constant_time_penalty(env) -> torch.Tensor:
    return torch.ones(env.num_envs, device=env.device)


def autonomous_coating_qualified(env) -> torch.Tensor:
    paint_config = env.autonomous_paint_updater.config
    conditions = _runtime_task(env).task_conditions
    core = env.autonomous_core_mask.unsqueeze(0)
    core_count = torch.clamp(core.sum(), min=1)
    coverage = (
        ((env.autonomous_paint_grid >= paint_config.h_min) & core).sum(dim=(1, 2))
        / core_count
    )
    underpaint = (
        ((env.autonomous_paint_grid < paint_config.h_min) & core).sum(dim=(1, 2))
        / core_count
    )
    overpaint = (
        ((env.autonomous_paint_grid > paint_config.h_max) & core).sum(dim=(1, 2))
        / core_count
    )
    forbidden_mask = env.autonomous_forbidden_mask.unsqueeze(0)
    forbidden_deposition = (
        env.autonomous_paint_grid * forbidden_mask
    ).sum(dim=(1, 2))
    target_deposition = (
        env.autonomous_paint_grid
        * env.autonomous_target_mask.unsqueeze(0)
    ).sum(dim=(1, 2))
    forbidden_ratio = forbidden_deposition / torch.clamp(
        target_deposition, min=1.0e-8
    )
    forbidden_count = torch.clamp(forbidden_mask.sum(), min=1)
    forbidden_affected_area = (
        (env.autonomous_paint_grid >= paint_config.forbidden_cell_threshold)
        & forbidden_mask
    ).sum(dim=(1, 2)) / forbidden_count
    curriculum_stage = int(getattr(env, "autonomous_curriculum_stage", 0))
    stage_name = {
        0: "smoke_0",
        1: "smoke_1",
        2: "smoke_2",
    }.get(curriculum_stage, "stable")
    overpaint_setting = conditions["overpaint_curriculum"][stage_name]
    overpaint_limit = overpaint_setting["limit"]
    overpaint_ok = (
        torch.ones_like(coverage, dtype=torch.bool)
        if overpaint_limit is None
        else overpaint <= float(overpaint_limit)
    )
    return (
        (coverage >= float(conditions["core_coverage_success"]))
        & (underpaint <= float(conditions["core_underpaint_success"]))
        & overpaint_ok
        & (
            forbidden_affected_area
            <= float(conditions["forbidden_affected_area_ratio_limit"])
        )
        & (
            forbidden_ratio
            <= float(conditions["forbidden_deposition_ratio_limit"])
        )
    )


def autonomous_success(
    env,
) -> torch.Tensor:
    streak = getattr(
        env,
        "autonomous_success_streak",
        torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
    )
    required = int(getattr(env, "autonomous_required_success_steps", 3))
    return streak >= required


def update_autonomous_success_streak(env) -> None:
    if not hasattr(env, "autonomous_success_streak"):
        env.autonomous_success_streak = torch.zeros(
            env.num_envs,
            dtype=torch.long,
            device=env.device,
        )
    task = _runtime_task(env)
    joint = torch_view(
        env.scene["robot"].data.joint_pos,
        name="robot.data.joint_pos",
    )[:, :5]
    tcp, quat = joint_positions_to_spray_tcp_pose(joint)
    exits = task.exit_tcp_positions().to(env.device)
    position_tolerance = task.exit_position_tolerances.to(env.device)
    position_ok = torch.linalg.norm(
        tcp.unsqueeze(1) - exits.unsqueeze(0), dim=2
    ) <= position_tolerance.unsqueeze(0)
    spray_axis = quat_rotate(quat, SPRAY_AXIS_TCP)
    spray_axis = spray_axis / (
        torch.linalg.norm(spray_axis, dim=1, keepdim=True) + 1.0e-8
    )
    allowed_axis = torch.tensor(task.surface_normal, device=env.device)
    direction_error = torch.rad2deg(
        torch.acos(torch.clamp(spray_axis @ allowed_axis, min=-1.0, max=1.0))
    )
    pose_ok = position_ok.any(dim=1) & (
        direction_error <= task.exit_direction_tolerance_deg
    )
    spray_off = ~getattr(
        env,
        "spray_command",
        torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
    )
    lower = torch.tensor(
        [JOINT_LIMITS[name][0] for name in JOINT_LIMITS], device=env.device
    )
    upper = torch.tensor(
        [JOINT_LIMITS[name][1] for name in JOINT_LIMITS], device=env.device
    )
    within_limits = ((joint >= lower) & (joint <= upper)).all(dim=1)
    qualified = (
        autonomous_coating_qualified(env)
        & spray_off
        & pose_ok
        & within_limits
        & ~autonomous_collision(env)
    )
    env.autonomous_success_streak = torch.where(
        qualified,
        env.autonomous_success_streak + 1,
        torch.zeros_like(env.autonomous_success_streak),
    )


def autonomous_collision(
    env,
) -> torch.Tensor:
    joint = torch_view(
        env.scene["robot"].data.joint_pos,
        name="robot.data.joint_pos",
    )[:, :5]
    tcp, _ = joint_positions_to_spray_tcp_pose(joint)
    task = _runtime_task(env)
    normal = torch.tensor(task.surface_normal, device=env.device)
    center = torch.tensor(task.surface_center, device=env.device)
    distance = -((tcp - center) @ normal)
    return (distance >= 0.0) & (distance < 0.02)


def reset_autonomous_episode(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
) -> None:
    task = _runtime_task(env)
    robot = env.scene[asset_cfg.name]
    joint = task.entry_joints().to(env.device).unsqueeze(0).expand(len(env_ids), -1)
    robot.write_joint_position_to_sim_index(
        position=joint,
        env_ids=env_ids,
    )
    robot.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(joint),
        env_ids=env_ids,
    )
    if hasattr(env, "autonomous_paint_updater"):
        env.autonomous_paint_updater.reset(env, env_ids)
    if hasattr(env, "autonomous_previous_exit_distance"):
        env.autonomous_previous_exit_distance[env_ids] = float("nan")
    if not hasattr(env, "autonomous_success_streak"):
        env.autonomous_success_streak = torch.zeros(
            env.num_envs,
            dtype=torch.long,
            device=env.device,
        )
    env.autonomous_success_streak[env_ids] = 0
    if not hasattr(env, "spray_command"):
        env.spray_command = torch.zeros(
            env.num_envs,
            dtype=torch.bool,
            device=env.device,
        )
    if not hasattr(env, "spray_trigger"):
        env.spray_trigger = torch.zeros_like(env.spray_command)
    env.spray_command[env_ids] = False
    if not hasattr(env, "spray_request"):
        env.spray_request = torch.zeros_like(env.spray_command)
    env.spray_request[env_ids] = False
    env.spray_trigger[env_ids] = False
    if not hasattr(env, "spray_effective_trigger"):
        env.spray_effective_trigger = torch.zeros_like(env.spray_command)
    env.spray_effective_trigger[env_ids] = False
    if not hasattr(env, "spray_enabled"):
        env.spray_enabled = torch.zeros_like(env.spray_command)
    if not hasattr(env, "spray_effective"):
        env.spray_effective = torch.zeros_like(env.spray_command)
    env.spray_enabled[env_ids] = False
    env.spray_effective[env_ids] = False

    action_shape = (env.num_envs, 6)
    if not hasattr(env, "policy_actions"):
        env.policy_actions = torch.zeros(action_shape, device=env.device)
    if not hasattr(env, "raw_policy_action"):
        env.raw_policy_action = torch.zeros(action_shape, device=env.device)
    env.policy_actions[env_ids] = 0.0
    env.raw_policy_action[env_ids] = 0.0
    if not hasattr(env, "autonomous_action_valid"):
        env.autonomous_action_valid = torch.ones(
            env.num_envs,
            dtype=torch.bool,
            device=env.device,
        )
    env.autonomous_action_valid[env_ids] = True
    if not hasattr(env, "command_joint_target"):
        env.command_joint_target = torch_snapshot(
            robot.data.joint_pos,
            name="robot.data.joint_pos",
        )[:, :5]
    env.command_joint_target[env_ids] = joint


def _minimum_exit_distance(env) -> torch.Tensor:
    task = _runtime_task(env)
    joint = torch_view(
        env.scene["robot"].data.joint_pos,
        name="robot.data.joint_pos",
    )[:, :5]
    tcp, _ = joint_positions_to_spray_tcp_pose(joint)
    exits = task.exit_tcp_positions().to(env.device)
    return torch.linalg.norm(
        tcp.unsqueeze(1) - exits.unsqueeze(0),
        dim=2,
    ).min(dim=1).values
