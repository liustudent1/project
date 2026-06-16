"""Coordinate diagnostics for the painting robot environment.

This script does not train. It starts one Isaac Lab environment, refreshes the
RayCaster once, and prints the numeric coordinate facts that matter for the
spray task:

- env origin
- spray RayCaster position and orientation
- RayCaster local +X/+Y/+Z axes in world/env coordinates
- workpiece position and configured board constants
- RayCaster hit distance summary
- reward-side assumptions for board normal and standoff direction
"""

import argparse
import math
import os
import sys
import traceback


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Diagnose painting robot coordinate frames.")
parser.add_argument(
    "--block",
    type=str,
    default=None,
    help="Optional dynamic block name, e.g. test_part/sub_00_flat. Omit for static board.",
)
parser.add_argument("--num_steps", type=int, default=2, help="Number of zero-action steps before printing.")
parser.add_argument("--move1", type=float, default=None, help="Override initial move1 joint position.")
parser.add_argument("--move2", type=float, default=None, help="Override initial move2 joint position.")
parser.add_argument("--move3", type=float, default=None, help="Override initial move3 joint position.")
parser.add_argument("--rotate1", type=float, default=None, help="Override initial rotate1 joint position.")
parser.add_argument("--rotate2", type=float, default=None, help="Override initial rotate2 joint position.")
parser.add_argument(
    "--sensor_roll_deg",
    type=float,
    default=None,
    help="Temporarily roll the RayCaster grid around its local ray axis for footprint testing.",
)
parser.add_argument("--debug_ray", action="store_true", help="Enable Isaac Lab RayCaster hit-point debug visualization.")
parser.add_argument("--hold", action="store_true", help="Keep simulation running after printing for visual inspection.")
parser.add_argument("--hold_seconds", type=float, default=0.0, help="Keep simulation running for N seconds after printing.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

from envs.env_cfg import PaintingEnvCfg, PaintingSceneCfg, build_dynamic_board_constants
from envs import surface_metadata
from envs.gantry_kinematics import DEFAULT_KINEMATICS, nozzle_tcp_from_sensor_data
from isaaclab.envs import ManagerBasedRLEnv


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by quaternion q. q is [w, x, y, z]."""
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    vx, vy, vz = v[0], v[1], v[2]
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return torch.stack([rx, ry, rz], dim=1)


def fmt_vec(tensor: torch.Tensor, env_id: int = 0) -> str:
    values = tensor[env_id].detach().cpu().tolist()
    return "[" + ", ".join(f"{v:+.6f}" for v in values) + "]"


def get_ray_distances(ray_data):
    """Return the first available RayCaster distance tensor."""
    for name in ("ray_hits_w_distance", "distance"):
        if hasattr(ray_data, name):
            return getattr(ray_data, name)
    if hasattr(ray_data, "ray_hits_w") and hasattr(ray_data, "pos_w"):
        hits = ray_data.ray_hits_w
        pos = ray_data.pos_w.unsqueeze(1)
        return torch.linalg.norm(hits - pos, dim=-1)
    return None


def infer_hit_direction(ray_data, max_distance: float):
    """Infer actual cast direction from RayCaster hit points."""
    if not hasattr(ray_data, "ray_hits_w"):
        return None
    hits = ray_data.ray_hits_w
    origin = ray_data.pos_w.unsqueeze(1)
    vec = hits - origin
    length = torch.linalg.norm(vec, dim=-1)
    valid = torch.isfinite(vec).all(dim=-1) & (length > 1e-6) & (length < max_distance)
    if not valid.any():
        return None
    safe_vec = torch.where(valid.unsqueeze(-1), vec, torch.zeros_like(vec))
    direction = safe_vec.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp(min=1)
    return direction / (torch.linalg.norm(direction, dim=1, keepdim=True) + 1e-8)


def get_board_constants(block_name=None):
    if block_name:
        return build_dynamic_board_constants(block_name)
    return surface_metadata.static_surface_metadata()


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def quat_from_axis_angle(axis, angle_rad):
    half = 0.5 * angle_rad
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def main():
    env_cfg = PaintingEnvCfg()
    if args_cli.block:
        env_cfg.scene = PaintingSceneCfg.build_dynamic(block_name=args_cli.block, num_envs=1)
    env_cfg.scene.num_envs = 1
    env_cfg.scene.spray_gun_sensor.debug_vis = args_cli.debug_ray
    if args_cli.sensor_roll_deg is not None:
        base_rot = env_cfg.scene.spray_gun_sensor.offset.rot
        # RayCaster casts along local -Z. Rolling around local Z preserves the
        # cast direction and only rotates the sampling grid footprint.
        roll = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(args_cli.sensor_roll_deg))
        env_cfg.scene.spray_gun_sensor.offset.rot = quat_mul(base_rot, roll)

    joint_overrides = {
        "move1": args_cli.move1,
        "move2": args_cli.move2,
        "move3": args_cli.move3,
        "rotate1": args_cli.rotate1,
        "rotate2": args_cli.rotate2,
    }
    for joint_name, value in joint_overrides.items():
        if value is not None:
            env_cfg.scene.robot.init_state.joint_pos[joint_name] = value

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env.board_constants = get_board_constants(args_cli.block)

    try:
        env.reset()
        zero_actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(max(1, args_cli.num_steps)):
            env.step(zero_actions)

        robot = env.scene["robot"]
        sensor = env.scene.sensors["spray_gun_sensor"]
        ray_data = sensor.data

        env_origin = env.scene.env_origins[0]
        frame6_pos_w = ray_data.pos_w
        sensor_quat_w = ray_data.quat_w
        frame6_pos_env = frame6_pos_w - env.scene.env_origins
        nozzle_pos_env, _ = nozzle_tcp_from_sensor_data(ray_data, env.scene.env_origins)
        nozzle_pos_w = nozzle_pos_env + env.scene.env_origins

        x_axis_w = quat_rotate(sensor_quat_w, torch.tensor([1.0, 0.0, 0.0], device=env.device))
        y_axis_w = quat_rotate(sensor_quat_w, torch.tensor([0.0, 1.0, 0.0], device=env.device))
        z_axis_w = quat_rotate(sensor_quat_w, torch.tensor([0.0, 0.0, 1.0], device=env.device))
        ray_forward_w = -z_axis_w

        board = env.board_constants
        board_center = surface_metadata.surface_center(env).unsqueeze(0)
        board_normal = surface_metadata.surface_normal(env)
        board_u_axis, board_v_axis = surface_metadata.surface_frame(env)
        extent_u, extent_v = surface_metadata.surface_extents(env)

        board_surface_y = board.get("board_surface_y", board["board_y"])
        dist_reward_side = surface_metadata.signed_distance_to_surface(env, nozzle_pos_env)
        vector_nozzle_to_board = board_center - nozzle_pos_env
        ray_dist = get_ray_distances(ray_data)
        inferred_ray_dir = infer_hit_direction(ray_data, sensor.cfg.max_distance)
        physical_nozzle_dir = x_axis_w
        active_ray_dir = inferred_ray_dir if inferred_ray_dir is not None else physical_nozzle_dir
        nozzle_t, footprint_point, footprint_u, footprint_v, nozzle_den = surface_metadata.project_ray_to_surface(
            env, nozzle_pos_env, physical_nozzle_dir
        )
        footprint_radius = torch.clamp(
            nozzle_t * math.tan(math.radians(12.0)),
            min=0.03,
            max=0.20,
        )
        u_min = -extent_u / 2
        u_max = extent_u / 2
        v_min = -extent_v / 2
        v_max = extent_v / 2
        footprint_valid = (
            (nozzle_den > 1e-4)
            & (nozzle_t > 0.02)
            & (nozzle_t < 1.50)
            & (footprint_u >= u_min)
            & (footprint_u <= u_max)
            & (footprint_v >= v_min)
            & (footprint_v <= v_max)
        )

        ray_dot_board_normal = torch.sum(active_ray_dir * board_normal.unsqueeze(0), dim=1)
        ray_dot_sensor_to_board = torch.sum(
            active_ray_dir * vector_nozzle_to_board / (torch.linalg.norm(vector_nozzle_to_board, dim=1, keepdim=True) + 1e-8),
            dim=1,
        )

        print("\n" + "=" * 78)
        print("Painting Coordinate Diagnostic")
        print("=" * 78)
        print(f"Mode: {'dynamic block ' + args_cli.block if args_cli.block else 'static board'}")
        print(f"Device: {env.device}")
        print(f"Action dim: {env.action_manager.total_action_dim}")
        print(f"Sensor offset rot: {env_cfg.scene.spray_gun_sensor.offset.rot}")
        print(f"Sensor offset pos: {env_cfg.scene.spray_gun_sensor.offset.pos}")
        zero_nozzle_offset = DEFAULT_KINEMATICS.zero_nozzle_offset.tolist()
        print(
            "Configured zero nozzle offset [x,y,z] = "
            f"[{zero_nozzle_offset[0]:+.6f}, {zero_nozzle_offset[1]:+.6f}, {zero_nozzle_offset[2]:+.6f}]"
        )
        print(f"RayCaster offset to frame6    = {DEFAULT_KINEMATICS.raycaster_offset_from_link5_prim}")
        print(f"TCP offset frame6 -> nozzle   = {DEFAULT_KINEMATICS.tcp_offset_from_frame6}")
        print(f"Robot joints: {robot.data.joint_names}")
        print(f"Joint positions: {robot.data.joint_pos[0].detach().cpu().tolist()}")
        print("-" * 78)
        print(f"env_origin_world             = {fmt_vec(env.scene.env_origins)}")
        print(f"frame6_pos_world             = {fmt_vec(frame6_pos_w)}")
        print(f"frame6_pos_env               = {fmt_vec(frame6_pos_env)}")
        print(f"nozzle_tcp_pos_world         = {fmt_vec(nozzle_pos_w)}")
        print(f"nozzle_tcp_pos_env           = {fmt_vec(nozzle_pos_env)}")
        print(f"sensor_quat_world [w,x,y,z]  = {fmt_vec(sensor_quat_w)}")
        print("-" * 78)
        print("RayCaster local axes expressed in world/env coordinates:")
        print(f"local +X axis                = {fmt_vec(x_axis_w)}")
        print(f"local +Y axis                = {fmt_vec(y_axis_w)}")
        print(f"local +Z axis                = {fmt_vec(z_axis_w)}")
        print(f"physical nozzle forward +X   = {fmt_vec(physical_nozzle_dir)}")
        print(f"raw RayCaster -Z from quat   = {fmt_vec(ray_forward_w)}")
        if inferred_ray_dir is not None:
            print(f"inferred hit direction       = {fmt_vec(inferred_ray_dir)}")
        else:
            print("inferred hit direction       = unavailable")
        print("-" * 78)
        print("Board constants used by observations/rewards:")
        print(f"surface center env [x,y,z]   = [{board_center[0,0].item():+.6f}, {board_center[0,1].item():+.6f}, {board_center[0,2].item():+.6f}]")
        print(f"legacy board center [x,y,z]  = [{board['board_x']:+.6f}, {board['board_y']:+.6f}, {board['board_z']:+.6f}]")
        print(f"board spray surface y        = {board_surface_y:+.6f}")
        print(f"surface extent [u,v]         = [{extent_u:+.6f}, {extent_v:+.6f}]")
        print(f"board normal                 = [{board_normal[0]:+.6f}, {board_normal[1]:+.6f}, {board_normal[2]:+.6f}]")
        print(f"board tangent u axis         = [{board_u_axis[0]:+.6f}, {board_u_axis[1]:+.6f}, {board_u_axis[2]:+.6f}]")
        print(f"board tangent v axis         = [{board_v_axis[0]:+.6f}, {board_v_axis[1]:+.6f}, {board_v_axis[2]:+.6f}]")
        print(f"reward dist along normal     = {dist_reward_side[0].item():+.6f}")
        print(f"vector nozzle -> board       = {fmt_vec(vector_nozzle_to_board)}")
        print("-" * 78)
        print("Alignment checks:")
        print(f"dot(active/nozzle, board normal)= {ray_dot_board_normal[0].item():+.6f}")
        print(f"dot(active/nozzle, sensor->board)= {ray_dot_sensor_to_board[0].item():+.6f}")
        print("Interpretation: +1 means the nozzle or actual hit direction points along that target direction.")
        print("-" * 78)
        print("Predicted paint footprint from physical nozzle +X:")
        print(f"nozzle +X plane distance t   = {nozzle_t[0].item():+.6f}")
        print(f"footprint center env [x,y,z] = [{footprint_point[0,0].item():+.6f}, {footprint_point[0,1].item():+.6f}, {footprint_point[0,2].item():+.6f}]")
        print(f"footprint center [u,v]       = [{footprint_u[0].item():+.6f}, {footprint_v[0].item():+.6f}]")
        print(f"footprint radius             = {footprint_radius[0].item():+.6f}")
        print(f"footprint valid              = {bool(footprint_valid[0].item())}")
        print("-" * 78)
        if ray_dist is None:
            print("Ray distances: unavailable on this Isaac Lab RayCaster data object.")
            print(f"Available ray_data fields: {[name for name in dir(ray_data) if not name.startswith('_')]}")
        else:
            ray0 = torch.nan_to_num(ray_dist[0], nan=999.0, posinf=999.0, neginf=999.0)
            print(f"ray distance min/mean/max    = {ray0.min().item():+.6f} / {ray0.mean().item():+.6f} / {ray0.max().item():+.6f}")
            print(f"ray hit count (< max range)  = {(ray0 < sensor.cfg.max_distance).sum().item()} / {ray0.numel()}")
            if hasattr(ray_data, "ray_hits_w"):
                valid = ray0 < sensor.cfg.max_distance
                if valid.any():
                    hit_env = ray_data.ray_hits_w[0, valid] - env.scene.env_origins[0]
                    hit_min = hit_env.min(dim=0).values
                    hit_max = hit_env.max(dim=0).values
                    hit_span = hit_max - hit_min
                    print(f"hit bbox min env             = [{hit_min[0]:+.6f}, {hit_min[1]:+.6f}, {hit_min[2]:+.6f}]")
                    print(f"hit bbox max env             = [{hit_max[0]:+.6f}, {hit_max[1]:+.6f}, {hit_max[2]:+.6f}]")
                    print(f"hit bbox span                = [{hit_span[0]:+.6f}, {hit_span[1]:+.6f}, {hit_span[2]:+.6f}]")
        print("=" * 78 + "\n")
        sys.stdout.flush()

        if args_cli.hold or args_cli.hold_seconds > 0.0:
            print("[INFO] Holding simulation open. Close the Isaac Sim window or press Ctrl+C to stop.")
            held_time = 0.0
            while simulation_app.is_running():
                env.step(zero_actions)
                if args_cli.hold_seconds > 0.0 and not args_cli.hold:
                    held_time += env.step_dt
                    if held_time >= args_cli.hold_seconds:
                        break

    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
    finally:
        sys.stdout.flush()
        simulation_app.close()
