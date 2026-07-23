import os
import math

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs import ManagerBasedRLEnv

from envs import surface_metadata
from envs.gantry_kinematics import spray_tcp_from_robot_data
from envs.tool_frames import SPRAY_AXIS_TCP
from envs.isaaclab3_compat import torch_view

# 静态板常量 (动态模式覆盖)
BOARD_Y = 1.975
BOARD_X = 1.5
BOARD_Z = 1.24
BOARD_W = 2.5
BOARD_H = 1.5
STANDOFF = 0.35
GRID_RES = 40
SPRAY_CONE_HALF_ANGLE_DEG = float(os.environ.get("SPRAY_CONE_HALF_ANGLE_DEG", "12.0"))
TARGET_PAINT_THICKNESS = 1.0
OVERPAINT_START = 0.85
PAINT_DEPOSIT_RATE = float(os.environ.get("PAINT_DEPOSIT_RATE", "0.075"))
PAINT_DEPOSIT_RATE_MIN = float(os.environ.get("PAINT_DEPOSIT_RATE_MIN", str(PAINT_DEPOSIT_RATE)))
PAINT_DEPOSIT_RATE_MAX = float(os.environ.get("PAINT_DEPOSIT_RATE_MAX", str(PAINT_DEPOSIT_RATE)))
SPRAY_PROFILE_SIGMA_FACTOR = float(os.environ.get("SPRAY_PROFILE_SIGMA_FACTOR", "0.0"))
TOOL_FORWARD_AXIS = torch.tensor(SPRAY_AXIS_TCP)  # 喷枪物理前向轴 +X
ACTION_SCALE = 0.02
EDGE_LOW_REWARD_BAND_FRACTION = float(os.environ.get("PAINTING_EDGE_LOW_REWARD_BAND_FRACTION", "0.5"))
EDGE_REWARD_SCALE = float(os.environ.get("PAINTING_EDGE_REWARD_SCALE", "1.0"))
FORBIDDEN_OVERSPRAY_PENALTY = float(os.environ.get("PAINTING_FORBIDDEN_OVERSPRAY_PENALTY", "0.0"))
REQUIRE_CONTAINED_FOOTPRINT = os.environ.get("PAINTING_REQUIRE_CONTAINED_FOOTPRINT", "0") == "1"
FOOTPRINT_CONTAINMENT_MARGIN = float(os.environ.get("PAINTING_FOOTPRINT_CONTAINMENT_MARGIN", "0.0"))
SPEED_COMPENSATED_DEPOSIT = os.environ.get("PAINTING_SPEED_COMPENSATED_DEPOSIT", "0") == "1"
CELL_CENTERED_PAINT_GRID = os.environ.get("PAINTING_CELL_CENTERED_GRID", "0") == "1"
MIN_EFFECTIVE_ALIGNMENT_DEG = float(os.environ.get("PAINTING_MIN_EFFECTIVE_ALIGNMENT_DEG", "10.0"))
GOOD_ALIGNMENT_DEG = float(os.environ.get("PAINTING_GOOD_ALIGNMENT_DEG", "7.0"))
MIN_EFFECTIVE_ALIGNMENT_COS = math.cos(math.radians(MIN_EFFECTIVE_ALIGNMENT_DEG))
GOOD_ALIGNMENT_COS = math.cos(math.radians(GOOD_ALIGNMENT_DEG))
MIN_EFFECTIVE_STANDOFF = 0.28
MAX_EFFECTIVE_STANDOFF = 0.70
MIN_GOOD_STANDOFF = 0.30
MAX_GOOD_STANDOFF = 0.48


def _board_params(env):
    center = surface_metadata.surface_center(env)
    width, height = surface_metadata.surface_extents(env)
    return center[1].item(), center[0].item(), center[2].item(), width, height


def _board_center(env):
    return surface_metadata.surface_center(env)


def _board_normal(env):
    """喷涂方向法向量。静态板为 +Y，动态块读取 block_info.json。"""
    return surface_metadata.surface_normal(env)


def _board_frame(env):
    """Return two tangent axes for mapping paint hits onto a 2D coverage grid."""
    return surface_metadata.surface_frame(env)


def paint_deposit_rate(env) -> torch.Tensor:
    if hasattr(env, "paint_deposit_rate"):
        return env.paint_deposit_rate.to(env.device)
    return torch.full((env.num_envs,), PAINT_DEPOSIT_RATE, device=env.device)


def spray_profile_sigma_factor(env) -> torch.Tensor:
    if hasattr(env, "spray_profile_sigma_factor"):
        return env.spray_profile_sigma_factor.to(env.device)
    return torch.full((env.num_envs,), SPRAY_PROFILE_SIGMA_FACTOR, device=env.device)


def _grid_res(env):
    _, _, _, bw, bh = _board_params(env)
    # Paint reward is evaluated for thousands of envs every RL step. A 4 cm
    # grid is still fine for the current 2 m flat panel, and is much cheaper
    # than rebuilding a dense 3 cm footprint tensor for every active env.
    return max(24, min(56, int(max(bw, bh) / 0.04)))


def _coverage_grid_axes(env, res: int, u_min: float, u_max: float, v_min: float, v_max: float):
    cache_key = (
        res,
        round(u_min, 6),
        round(u_max, 6),
        round(v_min, 6),
        round(v_max, 6),
        CELL_CENTERED_PAINT_GRID,
        str(env.device),
    )
    if getattr(env, "_paint_axis_cache_key", None) != cache_key:
        if CELL_CENTERED_PAINT_GRID:
            step_u = (u_max - u_min) / res
            step_v = (v_max - v_min) / res
            cell_u = torch.linspace(u_min + step_u / 2, u_max - step_u / 2, res, device=env.device)
            cell_v = torch.linspace(v_min + step_v / 2, v_max - step_v / 2, res, device=env.device)
        else:
            cell_u = torch.linspace(u_min, u_max, res, device=env.device)
            cell_v = torch.linspace(v_min, v_max, res, device=env.device)
        env._paint_grid_u, env._paint_grid_v = torch.meshgrid(cell_u, cell_v, indexing="ij")
        env._paint_axis_cache_key = cache_key
    return env._paint_grid_u, env._paint_grid_v


def get_state(env, sensor_cfg):
    rc = env.scene.sensors[sensor_cfg.name]
    pos, quat = spray_tcp_from_robot_data(env.scene["robot"], env.scene.env_origins)
    dist = surface_metadata.signed_distance_to_surface(env, pos)
    if hasattr(rc.data, "ray_hits_w"):
        ray_hits_w = torch_view(rc.data.ray_hits_w, name="raycaster.ray_hits_w")
        ray_origin_w = torch_view(rc.data.pos_w, name="raycaster.pos_w").unsqueeze(1)
        hits = torch.linalg.norm(ray_hits_w - ray_origin_w, dim=-1)
    else:
        hits = torch.ones((env.num_envs, 25), device=env.device) * 99.0
    hits = torch.nan_to_num(hits, nan=99.0, posinf=99.0)
    facing = torch.mean(hits, dim=1) < 1.0
    return pos, dist, facing, quat


def _spray_direction_from_sensor(env, sensor_cfg):
    """Return the physical spray direction: nozzle local +X in world/env axes."""
    _, _, _, quat = get_state(env, sensor_cfg)
    axis = TOOL_FORWARD_AXIS.to(env.device)
    direction = _quat_rotate(quat, axis)
    return direction / (torch.linalg.norm(direction, dim=1, keepdim=True) + 1e-8)


def _spray_alignment_cos(env, sensor_cfg):
    """Cosine between nozzle +X spray direction and desired surface spray normal."""
    spray_dir = _spray_direction_from_sensor(env, sensor_cfg)
    pos, _, _, _ = get_state(env, sensor_cfg)
    _, hit, _, _, _ = surface_metadata.project_ray_to_surface(env, pos, spray_dir)
    target = surface_metadata.surface_normal_at(env, hit)
    return torch.sum(spray_dir * target, dim=1), spray_dir


def _project_spray_to_board(env, sensor_cfg):
    """Project the nozzle +X ray onto the local surface plane and estimate footprint."""
    pos, dist, _, _ = get_state(env, sensor_cfg)
    spray_dir = _spray_direction_from_sensor(env, sensor_cfg)
    _, _, _, bW, bH = _board_params(env)
    t, _, hit_u, hit_v, denom = surface_metadata.project_ray_to_surface(env, pos, spray_dir)
    valid_direction = denom > 1e-4

    half_angle = torch.tensor(SPRAY_CONE_HALF_ANGLE_DEG * 3.141592653589793 / 180.0, device=env.device)
    radius = torch.clamp(t * torch.tan(half_angle), min=0.03, max=0.20)

    u_min = -bW / 2
    u_max = bW / 2
    v_min = -bH / 2
    v_max = bH / 2
    inside = (hit_u >= u_min) & (hit_u <= u_max) & (hit_v >= v_min) & (hit_v <= v_max)
    valid = valid_direction & (t > 0.02) & (t < 1.50) & inside
    return pos, spray_dir, t, hit_u, hit_v, radius, valid


def _spray_validity(
    env,
    sensor_cfg,
    margin: float = 0.05,
    min_standoff: float = MIN_EFFECTIVE_STANDOFF,
    max_standoff: float = MAX_EFFECTIVE_STANDOFF,
    min_alignment_cos: float = MIN_EFFECTIVE_ALIGNMENT_COS,
):
    pos, spray_dir, t, hit_u, hit_v, radius, valid = _project_spray_to_board(env, sensor_cfg)
    _, _, _, bW, bH = _board_params(env)
    u_min = -bW / 2 - margin
    u_max = bW / 2 + margin
    v_min = -bH / 2 - margin
    v_max = bH / 2 + margin
    bounded = (hit_u >= u_min) & (hit_u <= u_max) & (hit_v >= v_min) & (hit_v <= v_max)
    align_cos, _ = _spray_alignment_cos(env, sensor_cfg)
    distance_to_edge = torch.minimum(bW / 2 - torch.abs(hit_u), bH / 2 - torch.abs(hit_v))
    footprint_contained = distance_to_edge >= (radius + FOOTPRINT_CONTAINMENT_MARGIN)
    env.spray_footprint_outside = distance_to_edge < radius
    env.spray_footprint_contained = footprint_contained
    if REQUIRE_CONTAINED_FOOTPRINT:
        bounded = bounded & footprint_contained
    valid = valid & bounded & (t > min_standoff) & (t < max_standoff) & (align_cos > min_alignment_cos)
    return t, hit_u, hit_v, valid


def _spray_command(env):
    if hasattr(env, "spray_command"):
        return env.spray_command
    if hasattr(env, "spray_trigger"):
        return env.spray_trigger
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _effective_spray_state(
    env,
    sensor_cfg,
    margin: float = 0.05,
    min_standoff: float = MIN_EFFECTIVE_STANDOFF,
    max_standoff: float = MAX_EFFECTIVE_STANDOFF,
):
    """Return raw gun command and safety-interlocked effective spray state."""
    t, hit_u, hit_v, valid = _spray_validity(
        env,
        sensor_cfg,
        margin=margin,
        min_standoff=min_standoff,
        max_standoff=max_standoff,
    )
    command_on = _spray_command(env)
    effective_on = command_on & valid
    env.spray_valid = valid
    env.spray_effective_trigger = effective_on
    # Downstream paint/visualization should treat this as the real gun state.
    env.spray_trigger = effective_on
    return command_on, effective_on, valid, t, hit_u, hit_v


def _quat_rotate(q, v):
    """q=[w,x,y,z], v=[x,y,z] → 旋转后的向量。"""
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    vx, vy, vz = v[0], v[1], v[2]
    tx = 2 * (qy * vz - qz * vy)
    ty = 2 * (qz * vx - qx * vz)
    tz = 2 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return torch.stack([rx, ry, rz], dim=1)


def _expert_step(env, length: int, step_shift: int = 0):
    if hasattr(env, "trajectory_progress_buf") and os.environ.get("PAINTING_ENABLE_PHASE_TRACKING", "0") == "1":
        step = env.trajectory_progress_buf + step_shift
    else:
        step = env.episode_length_buf - 1 + step_shift
        if hasattr(env, "traj_offset_buf"):
            step = step + env.traj_offset_buf
    return step.clamp(0, length - 1).long()


def _planned_path_state(env, pos: torch.Tensor, sensor_cfg: SceneEntityCfg | None = None):
    """Return desired spray state and path proximity for the current expert step."""
    desired_on = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    near_path = torch.ones(env.num_envs, device=env.device)
    pos_error = torch.zeros(env.num_envs, device=env.device)

    if hasattr(env, "expert_positions"):
        n_pos = env.expert_positions.shape[0]
        t_pos = _expert_step(env, n_pos)
        target_pos = env.expert_positions[t_pos].to(env.device)
        pos_error = torch.norm(pos - target_pos, dim=-1)
        near_path = torch.exp(-pos_error * 12.0)

    if hasattr(env, "expert_spray_mask"):
        n_mask = env.expert_spray_mask.shape[0]
        t_mask = _expert_step(env, n_mask)
        desired_on = env.expert_spray_mask[t_mask].to(env.device).bool()

    return desired_on, near_path, pos_error


def _paint_zone_state(env, sensor_cfg: SceneEntityCfg, edge_margin: float = 0.02):
    """Return exact in-panel and near-edge state for spray switch timing."""
    _, _, t, hit_u, hit_v, _, footprint_valid = _project_spray_to_board(env, sensor_cfg)
    _, _, _, bW, bH = _board_params(env)
    u_half = bW / 2
    v_half = bH / 2
    center_inside = (
        (hit_u >= -u_half + edge_margin)
        & (hit_u <= u_half - edge_margin)
        & (hit_v >= -v_half + edge_margin)
        & (hit_v <= v_half - edge_margin)
    )
    distance_to_edge = torch.minimum(u_half - torch.abs(hit_u), v_half - torch.abs(hit_v))
    near_edge = center_inside & (distance_to_edge < 0.10)
    outside_panel = ~(
        (hit_u >= -u_half)
        & (hit_u <= u_half)
        & (hit_v >= -v_half)
        & (hit_v <= v_half)
    )
    return t, hit_u, hit_v, footprint_valid, center_inside, near_edge, outside_panel


def _episode_progress(env, length: int) -> torch.Tensor:
    step = _expert_step(env, length).float()
    return torch.clamp(step / max(1, length - 1), min=0.0, max=1.0)


def _tail_phase(env, length: int, start: float = 0.65) -> torch.Tensor:
    progress = _episode_progress(env, length)
    return torch.clamp((progress - start) / max(1e-6, 1.0 - start), min=0.0, max=1.0)


# ======================================================================
# 奖励 1：路径追踪
# ======================================================================
def reward_path_tracking(env: ManagerBasedRLEnv,
                         sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    if not hasattr(env, "expert_positions"):
        return torch.zeros(env.num_envs, device=env.device)
    cur, _ = spray_tcp_from_robot_data(env.scene["robot"], env.scene.env_origins)
    N = env.expert_positions.shape[0]
    t = _expert_step(env, N)
    d = torch.norm(cur - env.expert_positions[t], dim=-1)
    progress = _episode_progress(env, N)
    tail = _tail_phase(env, N)
    late_weight = 1.0 + 0.8 * progress + 1.6 * tail.square()
    reward = torch.exp(-d * 8.0) * late_weight
    reward -= tail * torch.relu(d - 0.14) * 1.2
    return torch.nan_to_num(reward, nan=0.0)


def reward_joint_trajectory_tracking(env: ManagerBasedRLEnv,
                                     asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Dense imitation reward for the 5-DOF expert joint trajectory."""
    if not hasattr(env, "trajectory_tensor") or not hasattr(env, "trajectory_length"):
        return torch.zeros(env.num_envs, device=env.device)

    robot = env.scene[asset_cfg.name]
    current = torch_view(robot.data.joint_pos, name="robot.data.joint_pos")
    t = _expert_step(env, env.trajectory_length)
    target = env.trajectory_tensor[t].to(env.device)

    tolerances = torch.tensor([0.06, 0.06, 0.04, 0.12, 0.12], device=env.device)
    normalized_error = (current - target) / tolerances.unsqueeze(0)
    rms_error = torch.sqrt(torch.mean(normalized_error.square(), dim=1) + 1e-8)
    mse = torch.mean(normalized_error.square(), dim=1)
    progress = _episode_progress(env, env.trajectory_length)
    tail = _tail_phase(env, env.trajectory_length)
    late_weight = 1.0 + 0.8 * progress + 1.4 * tail.square()
    score = torch.exp(-mse) * late_weight
    score -= tail * torch.relu(torch.sqrt(mse + 1e-8) - 1.0) * 0.35
    return torch.nan_to_num(score, nan=0.0)


def reward_rotary_trajectory_tracking(env: ManagerBasedRLEnv,
                                      asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Track wrist orientation explicitly so position tracking cannot ignore spray angle."""
    if not hasattr(env, "trajectory_tensor") or not hasattr(env, "trajectory_length"):
        return torch.zeros(env.num_envs, device=env.device)

    robot = env.scene[asset_cfg.name]
    current_rotary = torch_view(
        robot.data.joint_pos,
        name="robot.data.joint_pos",
    )[:, 3:5]
    t = _expert_step(env, env.trajectory_length)
    target_rotary = env.trajectory_tensor[t, 3:5].to(env.device)

    tolerances = torch.tensor([0.04, 0.04], device=env.device)
    normalized_error = (current_rotary - target_rotary) / tolerances.unsqueeze(0)
    mse = torch.mean(normalized_error.square(), dim=1)
    progress = _episode_progress(env, env.trajectory_length)
    tail = _tail_phase(env, env.trajectory_length)
    late_weight = 1.0 + 0.8 * progress + 2.2 * tail.square()
    score = torch.exp(-mse) * late_weight
    score -= tail * torch.relu(torch.sqrt(mse + 1e-8) - 0.8) * 0.55
    return torch.nan_to_num(score, nan=0.0)


def reward_expert_action_imitation(env: ManagerBasedRLEnv,
                                   asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Imitate the expert relative joint command and planned spray switch."""
    if not hasattr(env, "policy_actions") or not hasattr(env, "trajectory_tensor") or not hasattr(env, "trajectory_length"):
        return torch.zeros(env.num_envs, device=env.device)

    robot = env.scene[asset_cfg.name]
    current = torch_view(robot.data.joint_pos, name="robot.data.joint_pos")
    next_step = _expert_step(env, env.trajectory_length, step_shift=1)
    next_target = env.trajectory_tensor[next_step].to(env.device)
    desired = torch.zeros(env.num_envs, 6, device=env.device)
    desired[:, :5] = torch.clamp((next_target - current) / ACTION_SCALE, min=-1.0, max=1.0)

    if hasattr(env, "expert_spray_mask"):
        spray_step = _expert_step(env, env.expert_spray_mask.shape[0])
        desired_on = env.expert_spray_mask.to(env.device).bool()[spray_step]
        desired[:, 5] = torch.where(desired_on, torch.ones(env.num_envs, device=env.device), -torch.ones(env.num_envs, device=env.device))

    action = torch.clamp(env.policy_actions, min=-1.5, max=1.5)
    rotary_weight = float(os.environ.get("PAINTING_EXPERT_ROTARY_ACTION_WEIGHT", "2.0"))
    spray_weight = float(os.environ.get("PAINTING_EXPERT_SPRAY_ACTION_WEIGHT", "3.0"))
    error_penalty = float(os.environ.get("PAINTING_EXPERT_ACTION_ERROR_PENALTY", "0.35"))
    action_weights = torch.tensor(
        [1.0, 1.0, 1.0, rotary_weight, rotary_weight, spray_weight],
        device=env.device,
        dtype=action.dtype,
    )
    action_error = (action - desired).square() * action_weights.unsqueeze(0)
    joint_error = torch.mean(action_error[:, :5], dim=1)
    spray_error = action_error[:, 5]
    joint_score = torch.exp(-joint_error)
    spray_score = torch.exp(-spray_error)
    late_weight = 1.0 + 0.5 * _episode_progress(env, env.trajectory_length)
    penalty = error_penalty * torch.sqrt(torch.mean(action_error, dim=1) + 1e-8)
    score = (0.70 * joint_score + 0.30 * spray_score) * late_weight - penalty
    return torch.nan_to_num(torch.clamp(score, min=-2.0, max=1.8), nan=0.0)


def reward_process_execution(env: ManagerBasedRLEnv,
                             sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward executing the planned paint process, not merely looking safe."""
    if not hasattr(env, "expert_positions") or not hasattr(env, "expert_spray_mask") or not hasattr(env, "spray_trigger"):
        return torch.zeros(env.num_envs, device=env.device)

    cur, _ = spray_tcp_from_robot_data(env.scene["robot"], env.scene.env_origins)
    desired_on, near_path, pos_error = _planned_path_state(env, cur, sensor_cfg)
    command_on, effective_on, valid, standoff, _, _ = _effective_spray_state(
        env,
        sensor_cfg,
        margin=0.04,
        min_standoff=MIN_EFFECTIVE_STANDOFF,
        max_standoff=MAX_EFFECTIVE_STANDOFF,
    )
    safe_standoff = (standoff > MIN_GOOD_STANDOFF) & (standoff < MAX_GOOD_STANDOFF)
    align_cos, _ = _spray_alignment_cos(env, sensor_cfg)
    aligned = align_cos > GOOD_ALIGNMENT_COS

    reward = torch.zeros(env.num_envs, device=env.device)
    progress = _episode_progress(env, env.expert_positions.shape[0])
    tail = _tail_phase(env, env.expert_positions.shape[0])
    late_weight = 1.0 + 0.6 * progress + 1.8 * tail.square()
    reward += desired_on.float() * near_path * 1.5 * late_weight
    reward += (desired_on & command_on).float() * 0.8
    reward += (desired_on & effective_on & safe_standoff & aligned).float() * (3.0 * near_path)
    reward += ((~desired_on) & (~command_on)).float() * 0.8
    reward -= ((~desired_on) & command_on).float() * 1.5
    reward -= (command_on & (~valid)).float() * (2.0 + 3.0 * tail)
    reward -= (desired_on & command_on & (~safe_standoff)).float() * (1.5 + 2.0 * tail)
    reward -= (desired_on & command_on).float() * torch.relu(GOOD_ALIGNMENT_COS - align_cos) * (8.0 + 18.0 * tail)
    reward -= (desired_on & command_on).float() * torch.relu(standoff - MAX_GOOD_STANDOFF) * (12.0 + 18.0 * tail)
    reward -= tail * torch.relu(pos_error - 0.16) * 2.5
    reward -= torch.relu(0.22 - standoff) * 25.0
    return torch.nan_to_num(reward, nan=0.0)


# ======================================================================
# 奖励 2：漆膜覆盖
# ======================================================================
def reward_paint_coverage(env: ManagerBasedRLEnv,
                          sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    reward = torch.zeros(env.num_envs, device=env.device)
    if not hasattr(env, "spray_trigger") and not hasattr(env, "spray_command"):
        return reward

    _, _, _, bW, bH = _board_params(env)
    X_MIN = -bW / 2
    X_MAX = bW / 2
    Z_MIN = -bH / 2
    Z_MAX = bH / 2
    RES = _grid_res(env)

    if not hasattr(env, "paint_grid") or env.paint_grid.shape[1] != RES:
        env.paint_grid = torch.zeros((env.num_envs, RES, RES), device=env.device)

    pos, spray_dir, standoff, hit_u, hit_v, radius, footprint_valid = _project_spray_to_board(env, sensor_cfg)
    if not hasattr(env, "_previous_paint_nozzle_pos"):
        env._previous_paint_nozzle_pos = pos.detach().clone()
        env._paint_speed_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    actual_step_distance = torch.linalg.norm(pos - env._previous_paint_nozzle_pos, dim=1)
    actual_step_distance = torch.where(
        env._paint_speed_initialized,
        actual_step_distance,
        torch.full_like(actual_step_distance, 0.0135),
    )
    env._previous_paint_nozzle_pos = pos.detach().clone()
    env._paint_speed_initialized[:] = True
    command_on, effective_on, spray_valid, _, _, _ = _effective_spray_state(
        env,
        sensor_cfg,
        margin=0.05,
        min_standoff=MIN_EFFECTIVE_STANDOFF,
        max_standoff=MAX_EFFECTIVE_STANDOFF,
    )
    desired_on, near_path, pos_error = _planned_path_state(env, pos, sensor_cfg)
    align_cos, _ = _spray_alignment_cos(env, sensor_cfg)
    align = torch.clamp(align_cos, min=0.0, max=1.0)
    safe_standoff = (standoff > MIN_GOOD_STANDOFF) & (standoff < MAX_GOOD_STANDOFF)
    on_path = pos_error < 0.22
    aligned = align_cos > GOOD_ALIGNMENT_COS
    distance_to_edge = torch.minimum(bW / 2 - torch.abs(hit_u), bH / 2 - torch.abs(hit_v))
    footprint_outside = distance_to_edge < radius
    reward -= (command_on & (~spray_valid)).float() * 1.0
    reward -= (command_on & footprint_outside).float() * FORBIDDEN_OVERSPRAY_PENALTY
    reward_active = effective_on & footprint_valid & desired_on & safe_standoff & on_path & aligned
    reward -= (command_on & (standoff <= MIN_EFFECTIVE_STANDOFF)).float() * (
        8.0 + torch.relu(MIN_EFFECTIVE_STANDOFF - standoff) * 80.0
    )
    deposit_active = effective_on & footprint_valid & safe_standoff & (align > MIN_EFFECTIVE_ALIGNMENT_COS)

    act_idx = deposit_active.nonzero(as_tuple=True)[0]
    if act_idx.numel() == 0:
        return reward

    quality = torch.exp(-((standoff[act_idx] - STANDOFF) ** 2) / (2 * 0.20 ** 2))
    # 工业喷涂更重视近似垂直入射。85deg 以下仍可探索，但收益会快速变低。
    perpendicular_quality = torch.clamp(
        (align[act_idx] - MIN_EFFECTIVE_ALIGNMENT_COS) / (1.0 - MIN_EFFECTIVE_ALIGNMENT_COS),
        min=0.0,
        max=1.0,
    )
    quality = quality * (0.10 + 0.90 * perpendicular_quality.square())

    grid_u, grid_v = _coverage_grid_axes(env, RES, X_MIN, X_MAX, Z_MIN, Z_MAX)

    dx = grid_u.unsqueeze(0) - hit_u[act_idx].view(-1, 1, 1)
    dz = grid_v.unsqueeze(0) - hit_v[act_idx].view(-1, 1, 1)
    r = radius[act_idx].view(-1, 1, 1)
    dist2 = dx.square() + dz.square()
    sigma2 = torch.clamp((r * 0.5).square(), min=1e-6)
    footprint = (dist2 <= r.square()).float()
    sigma_factor = spray_profile_sigma_factor(env)[act_idx].view(-1, 1, 1)
    flat_profile = footprint
    gaussian_sigma2 = torch.clamp((r * torch.clamp(sigma_factor, min=0.20)).square(), min=1e-6)
    raw_gaussian = torch.exp(-dist2 / (2.0 * gaussian_sigma2)) * footprint
    normalized_sigma = torch.clamp(sigma_factor, min=0.20)
    disk_mean = 2.0 * normalized_sigma.square() * (
        1.0 - torch.exp(-1.0 / (2.0 * normalized_sigma.square()))
    )
    gaussian_profile = raw_gaussian / torch.clamp(disk_mean, min=1e-4)
    profile = torch.where(sigma_factor > 0.0, gaussian_profile, flat_profile)
    edge_band = torch.clamp(r * EDGE_LOW_REWARD_BAND_FRACTION, min=0.0)
    grid_edge_distance = torch.minimum(X_MAX - torch.abs(grid_u), Z_MAX - torch.abs(grid_v)).unsqueeze(0)
    edge_weight = torch.where(
        grid_edge_distance < edge_band,
        torch.full_like(profile, max(0.0, min(1.0, EDGE_REWARD_SCALE))),
        torch.ones_like(profile),
    )
    deposit_rate = paint_deposit_rate(env)[act_idx].view(-1, 1, 1)
    if SPEED_COMPENSATED_DEPOSIT:
        reference_step_distance = torch.full_like(actual_step_distance[act_idx], 0.0135)
        if hasattr(env, "expert_positions"):
            n_expert = env.expert_positions.shape[0]
            phase_now = _expert_step(env, n_expert)
            phase_prev = torch.clamp(phase_now - 1, min=0)
            reference_step_distance = torch.linalg.norm(
                env.expert_positions[phase_now] - env.expert_positions[phase_prev], dim=1
            )[act_idx]
        speed_scale = torch.clamp(
            actual_step_distance[act_idx] / torch.clamp(reference_step_distance, min=0.003),
            min=0.0,
            max=1.25,
        ).view(-1, 1, 1)
        deposit_rate = deposit_rate * speed_scale
    deposit = profile * quality.view(-1, 1, 1) * deposit_rate

    old_thick = env.paint_grid[act_idx]
    fresh_gain = torch.exp(-old_thick * 1.6) * deposit
    overpaint = torch.relu(old_thick + deposit - TARGET_PAINT_THICKNESS)
    hotspot = torch.relu(old_thick - OVERPAINT_START) * footprint
    plan_quality = (reward_active[act_idx].float() * near_path[act_idx]).view(-1, 1, 1)
    repaint_ratio = ((old_thick > OVERPAINT_START).float() * footprint).sum(dim=(1, 2)) / (footprint.sum(dim=(1, 2)) + 1e-6)
    tail = torch.zeros(env.num_envs, device=env.device)
    if hasattr(env, "expert_positions"):
        tail = _tail_phase(env, env.expert_positions.shape[0])
    tail_act = tail[act_idx]
    local_reward = (
        (fresh_gain * plan_quality * edge_weight).sum(dim=(1, 2)) * 5.0
        - (overpaint * plan_quality).sum(dim=(1, 2)) * (0.42 + 0.26 * tail_act)
        - (hotspot * plan_quality).sum(dim=(1, 2)) * (0.18 + 0.16 * tail_act)
        - repaint_ratio * reward_active[act_idx].float() * (3.0 + 3.0 * tail_act)
    )
    reward[act_idx] = torch.clamp(local_reward, min=-6.0, max=18.0)
    env.paint_grid[act_idx] = torch.clamp(old_thick + deposit, max=2.0)
    return torch.nan_to_num(reward, nan=0.0)


# ======================================================================
# 奖励 3：喷枪-表面法向量对齐
# ======================================================================
def reward_spray_alignment(env: ManagerBasedRLEnv,
                           sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward near-normal spray direction; biased spray is strongly discouraged."""
    cos_sim, _ = _spray_alignment_cos(env, sensor_cfg)
    length = getattr(env, "trajectory_length", 1)
    if hasattr(env, "expert_positions"):
        length = env.expert_positions.shape[0]
    tail = _tail_phase(env, int(length)) if int(length) > 1 else torch.zeros(env.num_envs, device=env.device)
    perpendicular_bonus = torch.clamp(
        (cos_sim - GOOD_ALIGNMENT_COS) / (1.0 - GOOD_ALIGNMENT_COS),
        min=0.0,
        max=1.0,
    )
    angle_error = torch.relu(GOOD_ALIGNMENT_COS - cos_sim)
    severe_angle_error = torch.relu(MIN_EFFECTIVE_ALIGNMENT_COS - cos_sim)
    back = torch.clamp(-cos_sim, 0.0) * 10.0
    return torch.nan_to_num(
        perpendicular_bonus * (1.0 + 1.5 * tail)
        - (30.0 + 70.0 * tail) * angle_error.square()
        - (10.0 + 25.0 * tail) * severe_angle_error
        - back,
        nan=-10.0,
    )


def reward_film_uniformity(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Encourage broad, even film thickness instead of repeatedly painting one spot."""
    if not hasattr(env, "paint_grid"):
        return torch.zeros(env.num_envs, device=env.device)
    grid = env.paint_grid
    normalized = grid / TARGET_PAINT_THICKNESS
    useful_film = torch.clamp(normalized, min=0.0, max=1.0)
    coverage = useful_film.mean(dim=(1, 2))
    unevenness = torch.clamp(useful_film.std(dim=(1, 2)), max=1.0)
    underpaint = torch.relu(0.75 - normalized).mean(dim=(1, 2))
    overpaint = torch.relu(normalized - 1.25).mean(dim=(1, 2))
    heavy_overpaint = torch.relu(normalized - 1.55).mean(dim=(1, 2))
    score = coverage - 0.28 * unevenness - 0.12 * underpaint - 0.75 * overpaint - 0.55 * heavy_overpaint
    return torch.nan_to_num(torch.clamp(score, min=-0.5, max=1.0), nan=0.0)


def reward_spray_trigger_guidance(env: ManagerBasedRLEnv,
                                  sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Guide the spray switch with the raster process mask.

    Paint passes should stay on; return/shift moves should stay off. This keeps
    the policy from discovering high-scoring but discontinuous spray bursts.
    """
    if not hasattr(env, "expert_spray_mask") or (not hasattr(env, "spray_trigger") and not hasattr(env, "spray_command")):
        return torch.zeros(env.num_envs, device=env.device)
    N = env.expert_spray_mask.shape[0]
    t = _expert_step(env, N)
    tail = _tail_phase(env, N)
    desired_on = env.expert_spray_mask[t].to(env.device).bool()
    command_on, effective_on, valid, standoff, _, _ = _effective_spray_state(
        env,
        sensor_cfg,
        margin=0.03,
        min_standoff=MIN_EFFECTIVE_STANDOFF,
        max_standoff=MAX_EFFECTIVE_STANDOFF,
    )
    keep_off = ~desired_on

    on_command = desired_on & command_on
    on_effective = desired_on & effective_on
    on_invalid = command_on & (~valid)
    off_when_should_on = desired_on & (~command_on)

    reward = torch.zeros(env.num_envs, device=env.device)
    reward += on_command.float() * 1.2
    reward += on_effective.float() * 1.0
    reward -= off_when_should_on.float() * 1.5
    reward -= on_invalid.float() * (2.0 + 3.5 * tail)
    reward -= (command_on & (standoff <= MIN_EFFECTIVE_STANDOFF)).float() * (2.5 + 2.0 * tail)
    reward += (keep_off & (~command_on)).float() * 1.2
    reward -= (keep_off & command_on).float() * (1.5 + 3.0 * tail)
    return reward


# ======================================================================
# 奖励 4：靶距热墙
# ======================================================================
def reward_standoff(env: ManagerBasedRLEnv,
                    sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """靶距热墙 + 靶距奖励。

    高斯奖励中心=0.35m (sigma=0.10)，同时 <0.35m 开始指数惩罚。
    既拉向 0.35m 舒适区，又从 0.35m 开始驱离。
    """
    _, dist, _, _ = get_state(env, sensor_cfg)

    # 高斯靶距奖励 (中心 0.35)
    rew = torch.exp(-((dist - STANDOFF) ** 2) / (2 * 0.10 ** 2))

    # 热墙：板前 <0.35m 开始惩罚 (贴合→驱离)
    in_front = dist >= 0
    hot_wall = torch.where(in_front,
                           torch.exp(torch.clamp(0.35 - dist, 0.0) * 8.0) - 1.0,
                           torch.zeros_like(dist))
    hot_wall = torch.clamp(hot_wall, max=200.0)
    danger_wall = torch.where(
        in_front,
        torch.relu(0.28 - dist).square() * 1600.0
        + torch.relu(0.18 - dist) * 600.0
        + torch.relu(0.10 - dist) * 1200.0,
        torch.zeros_like(dist),
    )

    behind = torch.clamp(-dist, 0.0) * 2.0
    return torch.nan_to_num(rew - hot_wall - danger_wall - behind, nan=-400.0)


def reward_tcp_speed_tracking(env: ManagerBasedRLEnv,
                              sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Encourage spray-on motion to keep the planned surface speed.

    Curve transfer can otherwise discover a local optimum: keep the gun valid,
    move very slowly, and accumulate film on a short strip. This term uses the
    expert target speed when available and only evaluates planned spray-on
    phases, so it does not punish entry/exit or turn-off moves.
    """
    if not hasattr(env, "expert_positions"):
        return torch.zeros(env.num_envs, device=env.device)

    pos, _ = spray_tcp_from_robot_data(env.scene["robot"], env.scene.env_origins)
    if not hasattr(env, "_tcp_speed_reward_prev_nozzle_pos"):
        env._tcp_speed_reward_prev_nozzle_pos = pos.detach().clone()
        env._tcp_speed_reward_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        return torch.zeros(env.num_envs, device=env.device)

    actual_speed = torch.linalg.norm(pos - env._tcp_speed_reward_prev_nozzle_pos, dim=1) / 0.02
    actual_speed = torch.where(
        env._tcp_speed_reward_initialized,
        actual_speed,
        torch.zeros_like(actual_speed),
    )
    env._tcp_speed_reward_prev_nozzle_pos = pos.detach().clone()
    env._tcp_speed_reward_initialized[:] = True

    desired_on, near_path, pos_error = _planned_path_state(env, pos, sensor_cfg)
    target_speed = torch.full((env.num_envs,), 0.35, device=env.device)
    if hasattr(env, "expert_target_speed"):
        step = _expert_step(env, env.expert_target_speed.shape[0])
        target_speed = env.expert_target_speed[step].to(env.device)
    target_speed = torch.clamp(target_speed, min=0.05)

    relative_error = torch.abs(actual_speed - target_speed) / target_speed
    score = torch.exp(-relative_error.square() / (2.0 * 0.35 ** 2))
    slow_penalty = torch.relu(0.55 * target_speed - actual_speed) / target_speed
    fast_penalty = 0.4 * torch.relu(actual_speed - 1.65 * target_speed) / target_speed
    on_path = pos_error < 0.22
    active = desired_on & on_path
    return torch.nan_to_num(active.float() * near_path * (score - slow_penalty - fast_penalty), nan=0.0)


# ======================================================================
# 奖励 5：节能
# ======================================================================
def penalty_energy(env: ManagerBasedRLEnv,
                   asset_cfg: SceneEntityCfg) -> torch.Tensor:
    vel = torch_view(
        env.scene[asset_cfg.name].data.joint_vel,
        name="robot.data.joint_vel",
    )
    return -torch.sum(vel.square(), dim=1)


# ======================================================================
# 奖励 6：碰撞致命
# ======================================================================
def penalty_collision_death(env: ManagerBasedRLEnv,
                            sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    _, dist, _, _ = get_state(env, sensor_cfg)
    death = (dist >= 0) & (dist < 0.02)
    near = (dist >= 0) & (dist < 0.18)
    near_penalty = torch.relu(0.18 - dist) * 3000.0 + torch.relu(0.08 - dist) * 12000.0
    return -death.float() * 50000.0 - near.float() * near_penalty


def penalty_invalid_spray(env: ManagerBasedRLEnv,
                          sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize spraying when the projected cone does not land on the workpiece."""
    if not hasattr(env, "spray_trigger") and not hasattr(env, "spray_command"):
        return torch.zeros(env.num_envs, device=env.device)
    t, hit_u, hit_v, valid = _spray_validity(
        env,
        sensor_cfg,
        margin=0.05,
        min_standoff=MIN_EFFECTIVE_STANDOFF,
        max_standoff=MAX_EFFECTIVE_STANDOFF,
    )
    command_on = _spray_command(env)
    invalid_active = command_on & (~valid)
    # Strong enough to teach "turn the gun off outside the patch", but not so
    # strong that early exploration collapses before reaching the surface.
    far_factor = torch.clamp(torch.abs(t - STANDOFF), max=2.0)
    return -invalid_active.float() * (80.0 + 30.0 * far_factor)
