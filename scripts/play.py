"""Play/inference entry point for the 5-DOF spray robot.

This script is intentionally visualization-friendly. Training stays lean in
scripts/train.py; paint debug drawing lives here only.
"""

import argparse
import csv
import glob
import hashlib
import math
import os
import sys


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Play a trained 5-DOF painting policy.")
parser.add_argument("--block", type=str, default=None, help="Dynamic block name, e.g. test_part/sub_00_flat.")
parser.add_argument("--static", action="store_true", help="Force the built-in static board instead of auto-loading the latest block.")
parser.add_argument("--checkpoint", type=str, default=None, help="Direct path to model_*.pt.")
parser.add_argument("--log_dir", type=str, default=None, help="Training log directory to search for model_*.pt.")
parser.add_argument(
    "--region_parameter_schedule",
    type=str,
    default=None,
    help="Optional region companion path. Use 'auto' for <block>/region_parameter_schedule.pt.",
)
parser.add_argument("--no_paint_vis", action="store_true", help="Disable play-only paint debug visualization.")
parser.add_argument("--metrics_only", action="store_true", help="Export replay metrics without debug drawing or the live metrics UI.")
parser.add_argument("--fast_paint_vis", action="store_true", help="Use a lightweight visualization preset for faster replay while keeping the scene visible.")
parser.add_argument("--smooth_paint_vis", action="store_true", help="Use a smoother review preset: live cone every frame, slower heatmap refresh.")
parser.add_argument("--paint_vis_interval", type=int, default=1, help="Draw live spray cone every N sim steps.")
parser.add_argument("--paint_heatmap_interval", type=int, default=4, help="Refresh accumulated heatmap points every N sim steps.")
parser.add_argument("--paint_vis_max_points", type=int, default=4000, help="Max accumulated debug paint points.")
parser.add_argument("--paint_vis_samples", type=int, default=24, help="Number of points per circular footprint.")
parser.add_argument("--edge_metric_band_fraction", type=float, default=0.08, help="Fraction of the paint grid treated as the edge band for replay metrics.")
parser.add_argument("--paint_deposit_rate", type=float, default=None, help="Override paint deposit rate for process-flow experiments.")
parser.add_argument("--spray_cone_half_angle_deg", type=float, default=None, help="Override the physical spray cone half angle used by deposition and containment.")
parser.add_argument("--spray_profile_sigma_factor", type=float, default=None, help="Override spray Gaussian profile sigma/radius. Use 0 for the old flat footprint.")
parser.add_argument("--require_contained_footprint", action="store_true", help="Treat spray as invalid unless the full spray footprint stays inside the current patch.")
parser.add_argument("--footprint_containment_margin", type=float, default=None, help="Extra safety margin in meters for full-footprint containment.")
parser.add_argument("--cell_centered_paint_grid", action="store_true", help="Evaluate paint on finite-area cell centers instead of including exact boundary endpoints.")
parser.add_argument("--enable_process_obs", action="store_true", help="Enable process-parameter observations for matching adaptive-policy checkpoints.")
parser.add_argument("--enable_phase_tracking", action="store_true", help="Advance expert trajectory by reached waypoint phase instead of episode time.")
parser.add_argument("--phase_max_stall_steps", type=int, default=None, help="Force phase to advance after this many stalled environment steps.")
parser.add_argument("--speed_compensated_deposit", action="store_true", help="Scale paint deposition by actual TCP distance traveled per step.")
parser.add_argument("--enable_surface_geometry_obs", action="store_true", help="Enable the 9-D local surface geometry observation used by curved-surface policies.")
parser.add_argument("--disable_invalid_spray_termination", action="store_true", help="Disable invalid-spray episode termination during replay.")
parser.add_argument("--invalid_spray_grace_steps", type=int, default=None, help="Override invalid-spray termination grace steps during replay.")
parser.add_argument("--invalid_spray_termination_alignment_deg", type=float, default=None, help="Override invalid-spray termination alignment angle in degrees during replay.")
parser.add_argument("--tcp_speed_weight", type=float, default=None, help="Match training observation/reward config when using TCP speed reward checkpoints.")
parser.add_argument("--expert_action_blend", type=float, default=None, help="Replay with the same expert-action blend used during teacher-forced curve stages.")
parser.add_argument("--expert_action_weight", type=float, default=None, help="Match training reward config when loading matching checkpoints.")
parser.add_argument("--expert_rotary_action_weight", type=float, default=None, help="Match training expert-action rotary error weight.")
parser.add_argument("--expert_spray_action_weight", type=float, default=None, help="Match training expert-action spray error weight.")
parser.add_argument("--expert_action_error_penalty", type=float, default=None, help="Match training expert-action direct error penalty.")
parser.add_argument("--spray_cone_rays", type=int, default=12, help="Number of wireframe rays used to draw the live spray cone.")
parser.add_argument("--spray_cone_rings", type=int, default=2, help="Number of footprint rings used to draw the live spray cone.")
parser.add_argument("--show_footprint_history", action="store_true", help="Show accumulated red footprint history points in footprints/both modes.")
parser.add_argument("--show_tool_axes", action="store_true", help="Draw the tool local +Y axis for wrist-orientation debugging.")
parser.add_argument("--show_spray_metrics", action="store_true", default=True, help="Show live spray angle/standoff metrics in a small UI window.")
parser.add_argument("--no_spray_metrics", action="store_false", dest="show_spray_metrics", help="Hide the live spray metrics UI window.")
parser.add_argument("--no_action_diagnostics", action="store_true", help="Hide policy-vs-expert action error diagnostics in the metrics UI.")
parser.add_argument("--metrics_export_path", type=str, default=None, help="Optional CSV path for replay metrics export.")
parser.add_argument("--metrics_export_interval", type=int, default=25, help="Export one metrics row every N visualizer updates.")
parser.add_argument("--progress_interval", type=int, default=100, help="Print replay progress every N environment steps.")
parser.add_argument("--play_max_steps", type=int, default=0, help="If positive, stop replay after this many environment steps.")
parser.add_argument("--stop_on_phase_complete", action="store_true", help="Stop replay only after trajectory phase reaches the end.")
parser.add_argument("--phase_complete_hold_steps", type=int, default=80, help="Extra steps to keep replay running after phase completion.")
parser.add_argument("--hold_final_frame", action="store_true", help="Keep the final rendered frame open after replay completion until the window is closed or Ctrl+C is pressed.")
parser.add_argument("--final_hold_steps", type=int, default=0, help="Render-update steps to hold the final frame. 0 means hold indefinitely.")
parser.add_argument(
    "--force_policy_load",
    action="store_true",
    help="Load the checkpoint even in PURE_TEACHER replay. By default pure-teacher uses zero policy actions.",
)
parser.add_argument(
    "--paint_vis_mode",
    choices=["heatmap", "footprints", "both"],
    default="heatmap",
    help="Paint debug style. heatmap shows accumulated film on the workpiece.",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help="Override play episode length. Default keeps the training horizon so the task resets instead of spraying forever.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.fast_paint_vis and args_cli.smooth_paint_vis:
    raise ValueError("--fast_paint_vis and --smooth_paint_vis cannot be used together.")
if args_cli.fast_paint_vis:
    args_cli.paint_vis_interval = max(args_cli.paint_vis_interval, 20)
    args_cli.paint_heatmap_interval = max(args_cli.paint_heatmap_interval, 40)
    args_cli.paint_vis_max_points = min(args_cli.paint_vis_max_points, 600)
    args_cli.paint_vis_samples = min(args_cli.paint_vis_samples, 8)
    args_cli.spray_cone_rays = min(args_cli.spray_cone_rays, 6)
    args_cli.spray_cone_rings = min(args_cli.spray_cone_rings, 1)
if args_cli.smooth_paint_vis:
    args_cli.paint_vis_interval = 1
    args_cli.paint_heatmap_interval = max(args_cli.paint_heatmap_interval, 24)
    args_cli.paint_vis_max_points = min(args_cli.paint_vis_max_points, 1200)
    args_cli.paint_vis_samples = min(args_cli.paint_vis_samples, 12)
    args_cli.spray_cone_rays = min(args_cli.spray_cone_rays, 8)
    args_cli.spray_cone_rings = min(args_cli.spray_cone_rings, 1)
if args_cli.paint_deposit_rate is not None:
    os.environ["PAINT_DEPOSIT_RATE"] = str(float(args_cli.paint_deposit_rate))
if args_cli.spray_cone_half_angle_deg is not None:
    os.environ["SPRAY_CONE_HALF_ANGLE_DEG"] = str(float(args_cli.spray_cone_half_angle_deg))
if args_cli.spray_profile_sigma_factor is not None:
    os.environ["SPRAY_PROFILE_SIGMA_FACTOR"] = str(float(args_cli.spray_profile_sigma_factor))
if args_cli.require_contained_footprint:
    os.environ["PAINTING_REQUIRE_CONTAINED_FOOTPRINT"] = "1"
if args_cli.footprint_containment_margin is not None:
    os.environ["PAINTING_FOOTPRINT_CONTAINMENT_MARGIN"] = str(float(args_cli.footprint_containment_margin))
if args_cli.cell_centered_paint_grid:
    os.environ["PAINTING_CELL_CENTERED_GRID"] = "1"
if args_cli.enable_process_obs:
    os.environ["PAINTING_ENABLE_PROCESS_OBS"] = "1"
if args_cli.enable_phase_tracking:
    os.environ["PAINTING_ENABLE_PHASE_TRACKING"] = "1"
if args_cli.phase_max_stall_steps is not None:
    os.environ["PAINTING_PHASE_MAX_STALL_STEPS"] = str(max(1, int(args_cli.phase_max_stall_steps)))
if args_cli.speed_compensated_deposit:
    os.environ["PAINTING_SPEED_COMPENSATED_DEPOSIT"] = "1"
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


import torch

from envs import surface_metadata
from envs.env_cfg import PaintingEnvCfg, PaintingSceneCfg, build_dynamic_board_constants
from envs.gantry_kinematics import SPRAY_AXIS_LOCAL, spray_tcp_from_sensor_data, quat_rotate
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner


def get_ppo_cfg():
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
            "clip_param": 0.2,
            "entropy_coef": 0.001,
            "num_learning_epochs": 5,
            "num_mini_batches": 8,
            "learning_rate": 2e-4,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }


def make_env_cfg(block_ref: str | None) -> PaintingEnvCfg:
    env_cfg = PaintingEnvCfg()
    if block_ref:
        env_cfg.scene = PaintingSceneCfg.build_dynamic(block_name=block_ref, num_envs=1)
    env_cfg.scene.num_envs = 1
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    return env_cfg


def discover_latest_block() -> str | None:
    blocks_root = os.path.join(PROJECT_ROOT, "data", "blocks")
    if not os.path.isdir(blocks_root):
        return None

    candidates = []
    for info_path in glob.glob(os.path.join(blocks_root, "**", "block_info.json"), recursive=True):
        block_dir = os.path.dirname(info_path)
        required = [
            os.path.join(block_dir, "block_local.usd"),
            os.path.join(block_dir, "optimized_aco_waypoints.pt"),
            os.path.join(block_dir, "expert_trajectory.pt"),
        ]
        if not all(os.path.exists(path) for path in required):
            continue
        score_paths = [info_path, *required]
        score = max(os.path.getmtime(path) for path in score_paths)
        block_ref = os.path.relpath(block_dir, blocks_root).replace("\\", "/")
        candidates.append((score, block_ref))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def inject_scene_metadata(env, block_ref: str | None):
    if block_ref:
        env.board_constants = build_dynamic_board_constants(block_ref)
        print(
            "[INFO] Dynamic surface metadata: "
            f"center={env.board_constants['surface_center']}, "
            f"normal={env.board_constants['surface_normal']}, "
            f"extent=({env.board_constants['extent_u']:.3f}, {env.board_constants['extent_v']:.3f})"
        )
        if env.board_constants.get("diagnostic_only", False):
            reason = env.board_constants.get("diagnostic_reason", "")
            print(
                "[WARN] This block is marked diagnostic_only and should not be used for BC/PPO training. "
                f"{reason}",
                flush=True,
            )


def resolve_checkpoint() -> tuple[str, str]:
    if args_cli.checkpoint:
        checkpoint = os.path.abspath(args_cli.checkpoint)
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return os.path.dirname(os.path.dirname(checkpoint)), checkpoint

    if args_cli.log_dir:
        log_dir = os.path.abspath(args_cli.log_dir)
        model_files = glob.glob(os.path.join(log_dir, "**", "model_*.pt"), recursive=True)
        if not model_files:
            raise FileNotFoundError(f"No model_*.pt found under: {log_dir}")
        return log_dir, max(model_files, key=os.path.getmtime)

    log_dirs = sorted(glob.glob(os.path.join("logs", "painting_robot_*")), reverse=True)
    for log_dir in log_dirs:
        model_files = glob.glob(os.path.join(log_dir, "**", "model_*.pt"), recursive=True)
        if model_files:
            return log_dir, max(model_files, key=os.path.getmtime)
    raise FileNotFoundError("No training checkpoint found under logs/painting_robot_*.")


def attach_play_data(env, block_ref: str | None):
    candidates = []
    if block_ref:
        candidates.append(os.path.join(PROJECT_ROOT, "data", "blocks", block_ref, "expert_trajectory.pt"))
    candidates.append(os.path.join(PROJECT_ROOT, "data", "expert_trajectory.pt"))
    traj_path = next((path for path in candidates if os.path.exists(path)), None)
    if traj_path:
        env.trajectory_tensor = torch.load(traj_path, map_location=env.device)
    else:
        env.trajectory_tensor = torch.zeros(300, 5, device=env.device)
        print("[WARN] No expert_trajectory.pt found; using zero RSI placeholder.")
    env.trajectory_length = env.trajectory_tensor.shape[0]
    env.traj_offset_buf = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    waypoint_candidates = []
    if block_ref:
        waypoint_candidates.append(os.path.join(PROJECT_ROOT, "data", "blocks", block_ref, "optimized_aco_waypoints.pt"))
    waypoint_candidates.append(os.path.join(PROJECT_ROOT, "data", "optimized_aco_waypoints.pt"))
    waypoint_path = next((path for path in waypoint_candidates if os.path.exists(path)), None)
    if waypoint_path:
        waypoints = torch.load(waypoint_path, map_location=env.device)
        env.expert_positions = waypoints["positions"]
        if "normals" in waypoints:
            env.expert_normals = waypoints["normals"]
        if "spray_mask" in waypoints:
            env.expert_spray_mask = waypoints["spray_mask"].to(env.device).bool()
        optional_fields = {
            "surface_points": "expert_surface_points",
            "principal_curvatures": "expert_principal_curvatures",
            "boundary_distance": "expert_boundary_distance",
            "target_speed": "expert_target_speed",
            "region_type": "expert_region_type",
        }
        for source_name, env_name in optional_fields.items():
            if source_name in waypoints:
                setattr(env, env_name, waypoints[source_name].to(env.device))
        print(f"[INFO] Loaded waypoints: {waypoint_path}")
        if args_cli.region_parameter_schedule:
            schedule_arg = args_cli.region_parameter_schedule
            if schedule_arg.lower() == "auto":
                if not block_ref:
                    raise ValueError("--region_parameter_schedule auto requires --block.")
                schedule_path = os.path.join(
                    PROJECT_ROOT,
                    "data",
                    "blocks",
                    block_ref,
                    "region_parameter_schedule.pt",
                )
            elif os.path.isabs(schedule_arg):
                schedule_path = schedule_arg
            else:
                block_candidate = (
                    os.path.join(PROJECT_ROOT, "data", "blocks", block_ref, schedule_arg)
                    if block_ref
                    else None
                )
                project_candidate = os.path.join(PROJECT_ROOT, schedule_arg)
                schedule_path = (
                    block_candidate
                    if block_candidate and os.path.exists(block_candidate)
                    else project_candidate
                )
            if not os.path.exists(schedule_path):
                raise FileNotFoundError(f"Region parameter schedule not found: {schedule_path}")

            schedule = torch.load(schedule_path, map_location=env.device)
            if schedule.get("path_geometry_modified") or schedule.get("spray_mask_modified"):
                raise RuntimeError("Region schedule violates frozen path/spray-mask invariants.")
            if len(schedule["region_id"]) != len(waypoints["positions"]):
                raise RuntimeError("Region schedule length does not match the loaded course.")

            def tensor_hash(value):
                array = value.detach().cpu().contiguous().numpy()
                return hashlib.sha256(array.tobytes()).hexdigest()

            if tensor_hash(waypoints["positions"]) != schedule.get("positions_sha256"):
                raise RuntimeError("Region schedule positions hash does not match the loaded course.")
            if "spray_mask" not in waypoints:
                raise RuntimeError("Region schedule validation requires a course spray_mask.")
            if tensor_hash(waypoints["spray_mask"]) != schedule.get("spray_mask_sha256"):
                raise RuntimeError("Region schedule spray_mask hash does not match the loaded course.")

            parameters = schedule["region_parameters"].to(env.device)
            noop = torch.tensor([[1.0, 0.0, 1.0]], device=env.device).expand_as(parameters)
            if not torch.allclose(parameters, noop, atol=1e-7, rtol=0.0):
                raise RuntimeError(
                    "This replay path currently accepts only the no-op region schedule; "
                    "region-specific process parameters are not enabled yet."
                )
            env.expert_region_id = schedule["region_id"].to(env.device)
            env.expert_region_blend = schedule["region_blend"].to(env.device)
            env.expert_region_boundary_distance = schedule["signed_boundary_distance_m"].to(env.device)
            print(
                f"[INFO] Region schedule verified: {schedule_path} "
                f"(waypoints={len(schedule['region_id'])}, no-op parameters, path/spray hashes match)"
            )
    else:
        print("[WARN] No optimized_aco_waypoints.pt found for play.")


def replay_mode_label() -> str:
    blend = 0.0 if args_cli.expert_action_blend is None else max(0.0, min(1.0, float(args_cli.expert_action_blend)))
    if blend >= 0.999:
        return "PURE_TEACHER"
    if blend > 0.0:
        return f"TEACHER_ASSISTED({blend:.2f})"
    return "POLICY_ONLY"


class PaintDebugVisualizer:
    def __init__(
        self,
        env,
        interval: int,
        heatmap_interval: int,
        max_points: int,
        samples: int,
        mode: str,
        cone_rays: int,
        cone_rings: int,
        show_footprint_history: bool,
        show_tool_axes: bool,
        show_metrics: bool,
    ):
        self.env = env
        self.interval = max(1, interval)
        self.heatmap_interval = max(1, heatmap_interval)
        self.max_points = max(0, max_points)
        self.samples = max(8, samples)
        self.mode = mode
        self.cone_rays = max(6, cone_rays)
        self.cone_rings = max(1, cone_rings)
        self.show_footprint_history = show_footprint_history
        self.show_tool_axes = show_tool_axes
        self.show_metrics = show_metrics
        self.metrics_label = None
        self.run_mode = replay_mode_label()
        self.last_metrics = {
            "angle_deg": 0.0,
            "standoff": 0.0,
            "valid": False,
            "trigger": False,
            "painted": 0.0,
            "overpaint": 0.0,
            "mean_film": 0.0,
            "max_film": 0.0,
            "tcp_speed": 0.0,
            "curvature": 0.0,
            "action_rmse": 0.0,
            "action_xyz_rmse": 0.0,
            "action_rot_rmse": 0.0,
            "action_spray_abs": 0.0,
            "policy_spray_action": 0.0,
            "expert_spray_action": 0.0,
            "target_u_m": 0.0,
            "target_v_m": 0.0,
            "hit_u_m": 0.0,
            "hit_v_m": 0.0,
            "track_u_error_m": 0.0,
            "track_v_error_m": 0.0,
            "track_uv_error_m": 0.0,
        }
        self.previous_nozzle_pos = None
        self.step_count = 0
        self.prev_episode_step = 0
        self.history = []
        self.cached_points = []
        self.cached_colors = []
        self.cached_sizes = []
        self._heatmap_downsample_warned = False
        self.export_update_count = 0
        self.metrics_csv_file = None
        self.metrics_writer = None
        self.metrics_export_interval = max(1, int(args_cli.metrics_export_interval))
        if args_cli.metrics_export_path:
            export_path = os.path.abspath(args_cli.metrics_export_path)
            os.makedirs(os.path.dirname(export_path), exist_ok=True)
            self.metrics_csv_file = open(export_path, "w", newline="", encoding="utf-8")
            fieldnames = [
                "step",
                "mode",
                "phase",
                "phase_total",
                "angle_deg",
                "standoff",
                "tcp_speed",
                "spray",
                "painted",
                "overpaint",
                "footprint_outside",
                "mean_film",
                "max_film",
                "missed",
                "thin",
                "edge_missed",
                "edge_u_min_missed",
                "edge_u_max_missed",
                "edge_v_min_missed",
                "edge_v_max_missed",
                "edge_u_min_overpaint",
                "edge_u_max_overpaint",
                "edge_v_min_overpaint",
                "edge_v_max_overpaint",
                "edge_u_min_high",
                "edge_u_max_high",
                "edge_v_min_high",
                "edge_v_max_high",
                "edge_u_min_mean",
                "edge_u_max_mean",
                "edge_v_min_mean",
                "edge_v_max_mean",
                "edge_u_min_max",
                "edge_u_max_max",
                "edge_v_min_max",
                "edge_v_max_max",
                "edge_u_min_core_missed",
                "edge_u_max_core_missed",
                "edge_v_min_core_missed",
                "edge_v_max_core_missed",
                "edge_u_min_core_mean",
                "edge_u_max_core_mean",
                "edge_v_min_core_mean",
                "edge_v_max_core_mean",
                "edge_u_min_core_high",
                "edge_u_max_core_high",
                "edge_v_min_core_high",
                "edge_v_max_core_high",
                "edge_u_min_core_overpaint",
                "edge_u_max_core_overpaint",
                "edge_v_min_core_overpaint",
                "edge_v_max_core_overpaint",
                "corner_missed",
                "corner_high",
                "corner_mean",
                "corner_max",
                "seam0_missed",
                "seam0_high",
                "seam0_overpaint",
                "seam0_mean",
                "seam0_max",
                "seam0_cells",
                "seam0_overpaint_cells",
                "painted_cv",
                "p90_p10",
                "median_band",
                "film_p10",
                "film_p50",
                "film_p90",
                "action_rmse",
                "action_xyz_rmse",
                "action_rot_rmse",
                "action_move1_error",
                "action_move2_error",
                "action_move3_error",
                "action_rot1_error",
                "action_rot2_error",
                "policy_spray_action",
                "expert_spray_action",
                "action_spray_abs",
                "target_u_m",
                "target_v_m",
                "hit_u_m",
                "hit_v_m",
                "track_u_error_m",
                "track_v_error_m",
                "track_uv_error_m",
            ]
            self.metrics_writer = csv.DictWriter(self.metrics_csv_file, fieldnames=fieldnames)
            self.metrics_writer.writeheader()
            self.metrics_csv_file.flush()
            print(f"[INFO] Replay metrics export enabled: {export_path}")
        self.enabled = False
        self.draw = None
        if args_cli.metrics_only:
            self.show_metrics = False
            print("[INFO] Metrics-only replay enabled: debug drawing and metrics UI are disabled.")
            return
        try:
            from isaacsim.core.utils.extensions import enable_extension

            enable_extension("isaacsim.util.debug_draw")
            from isaacsim.util.debug_draw import _debug_draw

            self.draw = _debug_draw.acquire_debug_draw_interface()
            self.enabled = True
            print("[INFO] Play paint visualization enabled.")
        except Exception as exc:
            print(f"[WARN] Paint visualization unavailable: {exc}")

        if self.show_metrics:
            try:
                import omni.ui as ui

                self.metrics_window = ui.Window("Spray Metrics", width=420, height=460)
                with self.metrics_window.frame:
                    with ui.VStack(spacing=4):
                        self.metrics_label = ui.Label(
                            "Angle to normal: -- deg\nStandoff: -- m\nSpray: --\nPainted: -- %\nOverpaint: -- %",
                            word_wrap=True,
                        )
            except Exception as exc:
                print(f"[WARN] Spray metrics UI unavailable: {exc}")

    def _color_from_thickness(self, value: float):
        value = max(0.0, min(1.5, value))
        if value < 0.5:
            a = value / 0.5
            return (0.1, 0.25 + 0.55 * a, 1.0 - 0.6 * a, 0.75)
        if value < 1.0:
            a = (value - 0.5) / 0.5
            return (0.1 + 0.9 * a, 0.8 + 0.15 * a, 0.4 * (1.0 - a), 0.80)
        a = min(1.0, value - 1.0)
        return (1.0, 0.95 * (1.0 - a), 0.05, 0.90)

    def _heatmap_points(self):
        if not hasattr(self.env, "paint_grid"):
            return [], [], []
        grid = self.env.paint_grid[0].detach().cpu()
        if grid.numel() == 0:
            return [], [], []

        extent_u, extent_v = surface_metadata.surface_extents(self.env)
        origin_w = self.env.scene.env_origins[0]
        res_u, res_v = grid.shape
        stride = max(1, int(max(res_u, res_v) / 64))

        points = []
        colors = []
        sizes = []
        for i in range(0, res_u, stride):
            if args_cli.cell_centered_paint_grid:
                u = -extent_u / 2.0 + extent_u * (i + 0.5) / res_u
            else:
                u = -extent_u / 2.0 + extent_u * i / max(1, res_u - 1)
            for j in range(0, res_v, stride):
                thickness = float(grid[i, j].item())
                if thickness <= 0.01:
                    continue
                if args_cli.cell_centered_paint_grid:
                    v = -extent_v / 2.0 + extent_v * (j + 0.5) / res_v
                else:
                    v = -extent_v / 2.0 + extent_v * j / max(1, res_v - 1)
                point_surface = surface_metadata.surface_point_from_uv(self.env, u, v)
                point_normal = surface_metadata.surface_normal_at(self.env, point_surface.unsqueeze(0))[0]
                point = point_surface - point_normal * 0.001 + origin_w
                points.append(point.detach().cpu().tolist())
                colors.append(self._color_from_thickness(thickness))
                sizes.append(5.0)
        return points, colors, sizes

    def _footprint_points(self):
        sensor = self.env.scene.sensors["spray_gun_sensor"]
        nozzle_pos, quat = spray_tcp_from_sensor_data(sensor.data, self.env.scene.env_origins)
        tcp_speed = 0.0
        if self.previous_nozzle_pos is not None:
            elapsed = max(0.02, self.interval * 0.02)
            tcp_speed = float(torch.linalg.norm(nozzle_pos[0] - self.previous_nozzle_pos).item() / elapsed)
        self.previous_nozzle_pos = nozzle_pos[0].detach().clone()
        spray_dir = quat_rotate(quat, SPRAY_AXIS_LOCAL)
        spray_dir = spray_dir / (torch.linalg.norm(spray_dir, dim=1, keepdim=True) + 1e-8)

        t, hit, hit_u, hit_v, denom = surface_metadata.project_ray_to_surface(self.env, nozzle_pos, spray_dir)
        extent_u, extent_v = surface_metadata.surface_extents(self.env)
        raw_trigger_tensor = getattr(self.env, "spray_command", getattr(self.env, "spray_trigger", torch.zeros(1, device=self.env.device)))
        effective_trigger_tensor = getattr(self.env, "spray_effective_trigger", getattr(self.env, "spray_trigger", raw_trigger_tensor))
        command_on = bool(raw_trigger_tensor[0].item())
        effective_on = bool(effective_trigger_tensor[0].item())
        cone_half_angle_deg = float(os.environ.get("SPRAY_CONE_HALF_ANGLE_DEG", "12.0"))
        radius = float(torch.clamp(t[0] * math.tan(math.radians(cone_half_angle_deg)), min=0.03, max=0.20).item())
        outside_samples = 0
        outside_total = max(16, self.cone_rays * 2)
        for i in range(outside_total):
            angle = 2.0 * math.pi * i / outside_total
            sample_u = hit_u[0].item() + math.cos(angle) * radius
            sample_v = hit_v[0].item() + math.sin(angle) * radius
            if sample_u < -extent_u / 2.0 or sample_u > extent_u / 2.0 or sample_v < -extent_v / 2.0 or sample_v > extent_v / 2.0:
                outside_samples += 1
        footprint_outside = 100.0 * outside_samples / max(1, outside_total)
        valid = (
            effective_on
            and denom[0].item() > 1e-4
            and 0.02 < t[0].item() < 1.50
            and -extent_u / 2 <= hit_u[0].item() <= extent_u / 2
            and -extent_v / 2 <= hit_v[0].item() <= extent_v / 2
        )

        normal = surface_metadata.surface_normal_at(self.env, hit)[0]
        u_axes, v_axes = surface_metadata.surface_frame_at(self.env, hit)
        u_axis, v_axis = u_axes[0], v_axes[0]
        curvature = float(surface_metadata.surface_curvatures_at(self.env, hit)[0].max().item())
        origin_w = self.env.scene.env_origins[0]
        nozzle_w = nozzle_pos[0] + origin_w
        ray_end_w = nozzle_w + spray_dir[0] * 0.45
        cos_align = torch.clamp(torch.sum(spray_dir[0] * normal), min=-1.0, max=1.0)
        angle_deg = float(torch.rad2deg(torch.acos(cos_align)).item())

        if not valid:
            self.last_metrics = {
                "angle_deg": angle_deg,
                "standoff": float(t[0].item()),
                "valid": False,
                "trigger": command_on,
                "painted": self.last_metrics.get("painted", 0.0),
                "overpaint": self.last_metrics.get("overpaint", 0.0),
                "mean_film": self.last_metrics.get("mean_film", 0.0),
                "max_film": self.last_metrics.get("max_film", 0.0),
                "footprint_outside": footprint_outside,
                "tcp_speed": tcp_speed,
                "curvature": curvature,
            }
            return [], [], []

        line_starts = [nozzle_w.detach().cpu().tolist()]
        line_ends = [ray_end_w.detach().cpu().tolist()]

        # surface_normal is the spray direction; the visible surface side is
        # the opposite direction, so lift debug paint just outside the part.
        center = hit[0] - normal * 0.0008
        normal_start = center + origin_w
        normal_end = center + normal * 0.30 + origin_w
        line_starts.append(normal_start.detach().cpu().tolist())
        line_ends.append(normal_end.detach().cpu().tolist())
        tool_y_line_index = None
        if self.show_tool_axes:
            tool_y_dir = quat_rotate(quat, (0.0, 1.0, 0.0))
            tool_y_dir = tool_y_dir / (torch.linalg.norm(tool_y_dir, dim=1, keepdim=True) + 1e-8)
            tool_y_end_w = nozzle_w + tool_y_dir[0] * 0.28
            tool_y_line_index = len(line_starts)
            line_starts.append(nozzle_w.detach().cpu().tolist())
            line_ends.append(tool_y_end_w.detach().cpu().tolist())
        ring_points = []
        for i in range(self.cone_rays):
            angle = 2.0 * math.pi * i / self.cone_rays
            sample_u = hit_u[0] + math.cos(angle) * radius
            sample_v = hit_v[0] + math.sin(angle) * radius
            point = surface_metadata.surface_point_from_uv(self.env, sample_u, sample_v) - normal * 0.0008 + origin_w
            ring_points.append(point)

        for point in ring_points:
            line_starts.append(nozzle_w.detach().cpu().tolist())
            line_ends.append(point.detach().cpu().tolist())
        for ring in range(1, self.cone_rings + 1):
            ring_radius_scale = ring / self.cone_rings
            prev = None
            first = None
            for i in range(self.cone_rays + 1):
                angle = 2.0 * math.pi * (i % self.cone_rays) / self.cone_rays
                sample_u = hit_u[0] + math.cos(angle) * radius * ring_radius_scale
                sample_v = hit_v[0] + math.sin(angle) * radius * ring_radius_scale
                point = surface_metadata.surface_point_from_uv(self.env, sample_u, sample_v) - normal * 0.0008 + origin_w
                if i == 0:
                    first = point
                else:
                    line_starts.append(prev.detach().cpu().tolist())
                    line_ends.append(point.detach().cpu().tolist())
                prev = point

        points = [center + origin_w]
        rings = max(1, self.samples // 8)
        for ring in range(1, rings + 1):
            r = radius * ring / rings
            count = max(8, self.samples // rings)
            for i in range(count):
                angle = 2.0 * math.pi * i / count
                sample_u = hit_u[0] + math.cos(angle) * r
                sample_v = hit_v[0] + math.sin(angle) * r
                point = surface_metadata.surface_point_from_uv(self.env, sample_u, sample_v) - normal * 0.0008 + origin_w
                points.append(point)
        self.last_metrics = {
            "angle_deg": angle_deg,
            "standoff": float(t[0].item()),
            "valid": valid,
            "trigger": command_on,
            "painted": self.last_metrics.get("painted", 0.0),
            "overpaint": self.last_metrics.get("overpaint", 0.0),
            "mean_film": self.last_metrics.get("mean_film", 0.0),
            "max_film": self.last_metrics.get("max_film", 0.0),
            "footprint_outside": footprint_outside,
            "tcp_speed": tcp_speed,
            "curvature": curvature,
        }
        return [p.detach().cpu().tolist() for p in points], line_starts, line_ends

    def _update_paint_stats(self):
        if not hasattr(self.env, "paint_grid"):
            return
        grid = self.env.paint_grid[0].detach()
        if grid.numel() == 0:
            return
        self.last_metrics["painted"] = float((grid > 0.25).float().mean().item() * 100.0)
        self.last_metrics["overpaint"] = float((grid > 1.25).float().mean().item() * 100.0)
        self.last_metrics["mean_film"] = float(grid.mean().item())
        self.last_metrics["max_film"] = float(grid.max().item())
        self.last_metrics["uncovered"] = float((grid <= 0.01).float().mean().item() * 100.0)
        self.last_metrics["missed"] = float((grid < 0.25).float().mean().item() * 100.0)
        self.last_metrics["thin"] = float(((grid > 0.01) & (grid < 0.25)).float().mean().item() * 100.0)
        self.last_metrics["target_band"] = float(((grid >= 0.75) & (grid <= 1.25)).float().mean().item() * 100.0)
        res_u, res_v = grid.shape
        border_fraction = max(0.01, min(0.20, float(args_cli.edge_metric_band_fraction)))
        border = max(1, int(min(res_u, res_v) * border_fraction))
        border_mask = torch.zeros_like(grid, dtype=torch.bool)
        border_mask[:border, :] = True
        border_mask[-border:, :] = True
        border_mask[:, :border] = True
        border_mask[:, -border:] = True
        self.last_metrics["edge_missed"] = float((grid[border_mask] < 0.25).float().mean().item() * 100.0)
        edge_bands = {
            "edge_u_min": grid[:border, :],
            "edge_u_max": grid[-border:, :],
            "edge_v_min": grid[:, :border],
            "edge_v_max": grid[:, -border:],
        }
        for name, band in edge_bands.items():
            self.last_metrics[f"{name}_missed"] = float((band < 0.25).float().mean().item() * 100.0)
            self.last_metrics[f"{name}_high"] = float((band > 1.0).float().mean().item() * 100.0)
            self.last_metrics[f"{name}_overpaint"] = float((band > 1.25).float().mean().item() * 100.0)
            self.last_metrics[f"{name}_mean"] = float(band.mean().item())
            self.last_metrics[f"{name}_max"] = float(band.max().item())
        if res_u > 2 * border and res_v > 2 * border:
            core_bands = {
                "edge_u_min_core": grid[:border, border:-border],
                "edge_u_max_core": grid[-border:, border:-border],
                "edge_v_min_core": grid[border:-border, :border],
                "edge_v_max_core": grid[border:-border, -border:],
            }
            corner_band = torch.cat(
                [
                    grid[:border, :border].reshape(-1),
                    grid[:border, -border:].reshape(-1),
                    grid[-border:, :border].reshape(-1),
                    grid[-border:, -border:].reshape(-1),
                ]
            )
        else:
            core_bands = {
                "edge_u_min_core": grid[:border, :],
                "edge_u_max_core": grid[-border:, :],
                "edge_v_min_core": grid[:, :border],
                "edge_v_max_core": grid[:, -border:],
            }
            corner_band = torch.empty(0, device=grid.device, dtype=grid.dtype)
        for name, band in core_bands.items():
            self.last_metrics[f"{name}_missed"] = float((band < 0.25).float().mean().item() * 100.0)
            self.last_metrics[f"{name}_high"] = float((band > 1.0).float().mean().item() * 100.0)
            self.last_metrics[f"{name}_overpaint"] = float((band > 1.25).float().mean().item() * 100.0)
            self.last_metrics[f"{name}_mean"] = float(band.mean().item())
        if corner_band.numel() > 0:
            self.last_metrics["corner_missed"] = float((corner_band < 0.25).float().mean().item() * 100.0)
            self.last_metrics["corner_high"] = float((corner_band > 1.0).float().mean().item() * 100.0)
            self.last_metrics["corner_mean"] = float(corner_band.mean().item())
            self.last_metrics["corner_max"] = float(corner_band.max().item())
        self._update_internal_seam_stats(grid, border)
        painted_cells = grid[grid > 0.25]
        if painted_cells.numel() > 0:
            mean = painted_cells.mean()
            std = painted_cells.std(unbiased=False)
            quantiles = torch.quantile(painted_cells, torch.tensor([0.10, 0.50, 0.90], device=painted_cells.device))
            self.last_metrics["painted_cv"] = float((std / (mean + 1e-8)).item())
            self.last_metrics["film_p10"] = float(quantiles[0].item())
            self.last_metrics["film_p50"] = float(quantiles[1].item())
            self.last_metrics["film_p90"] = float(quantiles[2].item())
            median = quantiles[1]
            band_lo = median * 0.80
            band_hi = median * 1.20
            self.last_metrics["median_band"] = float(
                ((painted_cells >= band_lo) & (painted_cells <= band_hi)).float().mean().item() * 100.0
            )
            self.last_metrics["p90_p10"] = float((quantiles[2] / (quantiles[0] + 1e-8)).item())
        else:
            self.last_metrics["painted_cv"] = 0.0
            self.last_metrics["film_p10"] = 0.0
            self.last_metrics["film_p50"] = 0.0
            self.last_metrics["film_p90"] = 0.0
            self.last_metrics["median_band"] = 0.0
            self.last_metrics["p90_p10"] = 0.0

    def _update_internal_seam_stats(self, grid, band_half_width: int):
        meta = surface_metadata.get_surface_metadata(self.env)
        seams = meta.get("internal_seams", [])
        for key in ("missed", "high", "overpaint", "mean", "max"):
            self.last_metrics[f"seam0_{key}"] = 0.0
        self.last_metrics["seam0_cells"] = 0
        self.last_metrics["seam0_overpaint_cells"] = 0
        if not seams:
            return

        seam = seams[0]
        axis = str(seam.get("axis", "u")).lower()
        coord = float(seam.get("coord", 0.0))
        extent_u, extent_v = surface_metadata.surface_extents(self.env)
        res_u, res_v = grid.shape
        if axis == "u":
            center = int(round((coord / extent_u + 0.5) * (res_u - 1)))
            lo = max(0, center - band_half_width)
            hi = min(res_u, center + band_half_width + 1)
            band = grid[lo:hi, :]
        elif axis == "v":
            center = int(round((coord / extent_v + 0.5) * (res_v - 1)))
            lo = max(0, center - band_half_width)
            hi = min(res_v, center + band_half_width + 1)
            band = grid[:, lo:hi]
        else:
            return
        if band.numel() == 0:
            return
        overpaint_mask = band > 1.25
        self.last_metrics["seam0_missed"] = float((band < 0.25).float().mean().item() * 100.0)
        self.last_metrics["seam0_high"] = float((band > 1.0).float().mean().item() * 100.0)
        self.last_metrics["seam0_overpaint"] = float(overpaint_mask.float().mean().item() * 100.0)
        self.last_metrics["seam0_mean"] = float(band.mean().item())
        self.last_metrics["seam0_max"] = float(band.max().item())
        self.last_metrics["seam0_cells"] = int(band.numel())
        self.last_metrics["seam0_overpaint_cells"] = int(overpaint_mask.sum().item())

    def _update_action_diagnostics(self):
        if args_cli.no_action_diagnostics:
            return
        if not (
            hasattr(self.env, "policy_actions")
            and hasattr(self.env, "trajectory_tensor")
            and hasattr(self.env, "trajectory_length")
        ):
            return

        try:
            robot = self.env.scene["robot"]
            current = robot.data.joint_pos
            if os.environ.get("PAINTING_ENABLE_PHASE_TRACKING", "0") == "1" and hasattr(self.env, "trajectory_progress_buf"):
                step = self.env.trajectory_progress_buf + 1
            else:
                step = self.env.episode_length_buf
                if hasattr(self.env, "traj_offset_buf"):
                    step = step + self.env.traj_offset_buf
            step = step.clamp(0, self.env.trajectory_length - 1).long()

            target = self.env.trajectory_tensor.to(self.env.device)[step]
            dof = min(5, target.shape[1], current.shape[1])
            desired = torch.zeros_like(self.env.policy_actions)
            desired[:, :dof] = torch.clamp((target[:, :dof] - current[:, :dof]) / 0.02, min=-1.0, max=1.0)
            if hasattr(self.env, "expert_spray_mask") and desired.shape[1] > 5:
                spray_step = step.clamp(0, self.env.expert_spray_mask.shape[0] - 1)
                desired_on = self.env.expert_spray_mask.to(self.env.device).bool()[spray_step]
                desired[:, 5] = torch.where(
                    desired_on,
                    torch.ones(self.env.num_envs, device=self.env.device),
                    -torch.ones(self.env.num_envs, device=self.env.device),
                )

            action = torch.clamp(self.env.policy_actions, min=-1.5, max=1.5)
            error = action - desired
            self.last_metrics["action_rmse"] = float(torch.sqrt(torch.mean(error[0].square()) + 1e-8).item())
            self.last_metrics["action_xyz_rmse"] = float(torch.sqrt(torch.mean(error[0, :3].square()) + 1e-8).item())
            self.last_metrics["action_rot_rmse"] = float(torch.sqrt(torch.mean(error[0, 3:5].square()) + 1e-8).item())
            action_error_names = (
                "action_move1_error",
                "action_move2_error",
                "action_move3_error",
                "action_rot1_error",
                "action_rot2_error",
            )
            for dim, name in enumerate(action_error_names[:dof]):
                self.last_metrics[name] = float(error[0, dim].item())
            self.last_metrics["action_spray_abs"] = float(torch.abs(error[0, 5]).item()) if error.shape[1] > 5 else 0.0
            self.last_metrics["policy_spray_action"] = float(action[0, 5].item()) if action.shape[1] > 5 else 0.0
            self.last_metrics["expert_spray_action"] = float(desired[0, 5].item()) if desired.shape[1] > 5 else 0.0

            if hasattr(self.env, "expert_surface_points"):
                sensor = self.env.scene.sensors["spray_gun_sensor"]
                nozzle_pos, quat = spray_tcp_from_sensor_data(sensor.data, self.env.scene.env_origins)
                spray_dir = quat_rotate(quat, SPRAY_AXIS_LOCAL)
                spray_dir = spray_dir / (torch.linalg.norm(spray_dir, dim=1, keepdim=True) + 1e-8)
                _, _, hit_u, hit_v, _ = surface_metadata.project_ray_to_surface(
                    self.env, nozzle_pos, spray_dir
                )
                expert_points = self.env.expert_surface_points.to(self.env.device)
                target_surface = expert_points[step]
                target_properties = surface_metadata.surface_properties_at(self.env, target_surface)
                target_u = target_properties[4]
                target_v = target_properties[5]
                track_u_error = hit_u - target_u
                track_v_error = hit_v - target_v
                self.last_metrics["target_u_m"] = float(target_u[0].item())
                self.last_metrics["target_v_m"] = float(target_v[0].item())
                self.last_metrics["hit_u_m"] = float(hit_u[0].item())
                self.last_metrics["hit_v_m"] = float(hit_v[0].item())
                self.last_metrics["track_u_error_m"] = float(track_u_error[0].item())
                self.last_metrics["track_v_error_m"] = float(track_v_error[0].item())
                self.last_metrics["track_uv_error_m"] = float(
                    torch.sqrt(track_u_error[0].square() + track_v_error[0].square()).item()
                )
        except Exception as exc:
            if not getattr(self, "_action_diag_warned", False):
                print(f"[WARN] Action diagnostics unavailable: {exc}")
                self._action_diag_warned = True

    def _phase_state(self):
        if hasattr(self.env, "trajectory_progress_buf") and hasattr(self.env, "trajectory_length"):
            phase = int(self.env.trajectory_progress_buf[0].item())
            total = int(self.env.trajectory_length) - 1
            return phase, total
        return -1, -1

    def _write_metrics_row(self, force: bool = False):
        if self.metrics_writer is None:
            return
        self.export_update_count += 1
        if not force and self.export_update_count % self.metrics_export_interval != 0:
            return
        phase, phase_total = self._phase_state()
        status = "ON" if self.last_metrics["valid"] else ("CMD_INVALID" if self.last_metrics["trigger"] else "OFF")
        row = {
            "step": int(self.env.episode_length_buf[0].item()),
            "mode": self.run_mode,
            "phase": phase,
            "phase_total": phase_total,
            "angle_deg": self.last_metrics.get("angle_deg", 0.0),
            "standoff": self.last_metrics.get("standoff", 0.0),
            "tcp_speed": self.last_metrics.get("tcp_speed", 0.0),
            "spray": status,
            "painted": self.last_metrics.get("painted", 0.0),
            "overpaint": self.last_metrics.get("overpaint", 0.0),
            "footprint_outside": self.last_metrics.get("footprint_outside", 0.0),
            "mean_film": self.last_metrics.get("mean_film", 0.0),
            "max_film": self.last_metrics.get("max_film", 0.0),
            "missed": self.last_metrics.get("missed", 0.0),
            "thin": self.last_metrics.get("thin", 0.0),
            "edge_missed": self.last_metrics.get("edge_missed", 0.0),
            "edge_u_min_missed": self.last_metrics.get("edge_u_min_missed", 0.0),
            "edge_u_max_missed": self.last_metrics.get("edge_u_max_missed", 0.0),
            "edge_v_min_missed": self.last_metrics.get("edge_v_min_missed", 0.0),
            "edge_v_max_missed": self.last_metrics.get("edge_v_max_missed", 0.0),
            "edge_u_min_overpaint": self.last_metrics.get("edge_u_min_overpaint", 0.0),
            "edge_u_max_overpaint": self.last_metrics.get("edge_u_max_overpaint", 0.0),
            "edge_v_min_overpaint": self.last_metrics.get("edge_v_min_overpaint", 0.0),
            "edge_v_max_overpaint": self.last_metrics.get("edge_v_max_overpaint", 0.0),
            "edge_u_min_high": self.last_metrics.get("edge_u_min_high", 0.0),
            "edge_u_max_high": self.last_metrics.get("edge_u_max_high", 0.0),
            "edge_v_min_high": self.last_metrics.get("edge_v_min_high", 0.0),
            "edge_v_max_high": self.last_metrics.get("edge_v_max_high", 0.0),
            "edge_u_min_mean": self.last_metrics.get("edge_u_min_mean", 0.0),
            "edge_u_max_mean": self.last_metrics.get("edge_u_max_mean", 0.0),
            "edge_v_min_mean": self.last_metrics.get("edge_v_min_mean", 0.0),
            "edge_v_max_mean": self.last_metrics.get("edge_v_max_mean", 0.0),
            "edge_u_min_max": self.last_metrics.get("edge_u_min_max", 0.0),
            "edge_u_max_max": self.last_metrics.get("edge_u_max_max", 0.0),
            "edge_v_min_max": self.last_metrics.get("edge_v_min_max", 0.0),
            "edge_v_max_max": self.last_metrics.get("edge_v_max_max", 0.0),
            "edge_u_min_core_missed": self.last_metrics.get("edge_u_min_core_missed", 0.0),
            "edge_u_max_core_missed": self.last_metrics.get("edge_u_max_core_missed", 0.0),
            "edge_v_min_core_missed": self.last_metrics.get("edge_v_min_core_missed", 0.0),
            "edge_v_max_core_missed": self.last_metrics.get("edge_v_max_core_missed", 0.0),
            "edge_u_min_core_mean": self.last_metrics.get("edge_u_min_core_mean", 0.0),
            "edge_u_max_core_mean": self.last_metrics.get("edge_u_max_core_mean", 0.0),
            "edge_v_min_core_mean": self.last_metrics.get("edge_v_min_core_mean", 0.0),
            "edge_v_max_core_mean": self.last_metrics.get("edge_v_max_core_mean", 0.0),
            "edge_u_min_core_high": self.last_metrics.get("edge_u_min_core_high", 0.0),
            "edge_u_max_core_high": self.last_metrics.get("edge_u_max_core_high", 0.0),
            "edge_v_min_core_high": self.last_metrics.get("edge_v_min_core_high", 0.0),
            "edge_v_max_core_high": self.last_metrics.get("edge_v_max_core_high", 0.0),
            "edge_u_min_core_overpaint": self.last_metrics.get("edge_u_min_core_overpaint", 0.0),
            "edge_u_max_core_overpaint": self.last_metrics.get("edge_u_max_core_overpaint", 0.0),
            "edge_v_min_core_overpaint": self.last_metrics.get("edge_v_min_core_overpaint", 0.0),
            "edge_v_max_core_overpaint": self.last_metrics.get("edge_v_max_core_overpaint", 0.0),
            "corner_missed": self.last_metrics.get("corner_missed", 0.0),
            "corner_high": self.last_metrics.get("corner_high", 0.0),
            "corner_mean": self.last_metrics.get("corner_mean", 0.0),
            "corner_max": self.last_metrics.get("corner_max", 0.0),
            "seam0_missed": self.last_metrics.get("seam0_missed", 0.0),
            "seam0_high": self.last_metrics.get("seam0_high", 0.0),
            "seam0_overpaint": self.last_metrics.get("seam0_overpaint", 0.0),
            "seam0_mean": self.last_metrics.get("seam0_mean", 0.0),
            "seam0_max": self.last_metrics.get("seam0_max", 0.0),
            "seam0_cells": self.last_metrics.get("seam0_cells", 0),
            "seam0_overpaint_cells": self.last_metrics.get("seam0_overpaint_cells", 0),
            "painted_cv": self.last_metrics.get("painted_cv", 0.0),
            "p90_p10": self.last_metrics.get("p90_p10", 0.0),
            "median_band": self.last_metrics.get("median_band", 0.0),
            "film_p10": self.last_metrics.get("film_p10", 0.0),
            "film_p50": self.last_metrics.get("film_p50", 0.0),
            "film_p90": self.last_metrics.get("film_p90", 0.0),
            "action_rmse": self.last_metrics.get("action_rmse", 0.0),
            "action_xyz_rmse": self.last_metrics.get("action_xyz_rmse", 0.0),
            "action_rot_rmse": self.last_metrics.get("action_rot_rmse", 0.0),
            "action_move1_error": self.last_metrics.get("action_move1_error", 0.0),
            "action_move2_error": self.last_metrics.get("action_move2_error", 0.0),
            "action_move3_error": self.last_metrics.get("action_move3_error", 0.0),
            "action_rot1_error": self.last_metrics.get("action_rot1_error", 0.0),
            "action_rot2_error": self.last_metrics.get("action_rot2_error", 0.0),
            "policy_spray_action": self.last_metrics.get("policy_spray_action", 0.0),
            "expert_spray_action": self.last_metrics.get("expert_spray_action", 0.0),
            "action_spray_abs": self.last_metrics.get("action_spray_abs", 0.0),
            "target_u_m": self.last_metrics.get("target_u_m", 0.0),
            "target_v_m": self.last_metrics.get("target_v_m", 0.0),
            "hit_u_m": self.last_metrics.get("hit_u_m", 0.0),
            "hit_v_m": self.last_metrics.get("hit_v_m", 0.0),
            "track_u_error_m": self.last_metrics.get("track_u_error_m", 0.0),
            "track_v_error_m": self.last_metrics.get("track_v_error_m", 0.0),
            "track_uv_error_m": self.last_metrics.get("track_uv_error_m", 0.0),
        }
        self.metrics_writer.writerow(row)
        self.metrics_csv_file.flush()

    def _update_metrics_label(self):
        self._update_paint_stats()
        self._update_action_diagnostics()
        if self.metrics_label is None:
            return
        status = "ON" if self.last_metrics["valid"] else ("CMD_INVALID" if self.last_metrics["trigger"] else "OFF")
        phase, phase_total = self._phase_state()
        phase_text = f"{phase}/{phase_total}" if phase_total >= 0 else "time-indexed"
        self.metrics_label.text = (
            f"Mode: {self.run_mode}\n"
            f"Angle to normal: {self.last_metrics['angle_deg']:.2f} deg\n"
            f"Standoff: {self.last_metrics['standoff']:.3f} m\n"
            f"TCP speed: {self.last_metrics.get('tcp_speed', 0.0):.3f} m/s\n"
            f"Curvature: {self.last_metrics.get('curvature', 0.0):.3f} 1/m\n"
            f"Spray: {status}\n"
            f"Trajectory phase: {phase_text}\n"
            f"Painted: {self.last_metrics['painted']:.1f} %\n"
            f"Overpaint: {self.last_metrics['overpaint']:.1f} %\n"
            f"Footprint outside: {self.last_metrics.get('footprint_outside', 0.0):.1f} %\n"
            f"Mean film: {self.last_metrics['mean_film']:.2f}\n"
            f"Max film: {self.last_metrics['max_film']:.2f}\n"
            f"Missed/Thin: {self.last_metrics.get('missed', 0.0):.1f}/{self.last_metrics.get('thin', 0.0):.1f} %\n"
            f"Edge missed: {self.last_metrics.get('edge_missed', 0.0):.1f} %\n"
            f"Edge u-/u+/v-/v+: {self.last_metrics.get('edge_u_min_missed', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_u_max_missed', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_v_min_missed', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_v_max_missed', 0.0):.0f} %\n"
            f"Edge mean u-/u+/v-/v+: {self.last_metrics.get('edge_u_min_mean', 0.0):.2f}/"
            f"{self.last_metrics.get('edge_u_max_mean', 0.0):.2f}/"
            f"{self.last_metrics.get('edge_v_min_mean', 0.0):.2f}/"
            f"{self.last_metrics.get('edge_v_max_mean', 0.0):.2f}\n"
            f"Edge >1.0 u-/u+/v-/v+: {self.last_metrics.get('edge_u_min_high', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_u_max_high', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_v_min_high', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_v_max_high', 0.0):.0f} %\n"
            f"Edge >1.25 u-/u+/v-/v+: {self.last_metrics.get('edge_u_min_overpaint', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_u_max_overpaint', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_v_min_overpaint', 0.0):.0f}/"
            f"{self.last_metrics.get('edge_v_max_overpaint', 0.0):.0f} %\n"
            f"Painted CV: {self.last_metrics.get('painted_cv', 0.0):.2f}  "
            f"P90/P10: {self.last_metrics.get('p90_p10', 0.0):.2f}\n"
            f"Median band: {self.last_metrics.get('median_band', 0.0):.1f} %\n"
            f"Film P10/P50/P90: {self.last_metrics.get('film_p10', 0.0):.2f}/"
            f"{self.last_metrics.get('film_p50', 0.0):.2f}/"
            f"{self.last_metrics.get('film_p90', 0.0):.2f}\n"
            f"Action RMSE all/xyz/rot: {self.last_metrics.get('action_rmse', 0.0):.2f}/"
            f"{self.last_metrics.get('action_xyz_rmse', 0.0):.2f}/"
            f"{self.last_metrics.get('action_rot_rmse', 0.0):.2f}\n"
            f"Track u/v/uv mm: {self.last_metrics.get('track_u_error_m', 0.0) * 1000.0:.1f}/"
            f"{self.last_metrics.get('track_v_error_m', 0.0) * 1000.0:.1f}/"
            f"{self.last_metrics.get('track_uv_error_m', 0.0) * 1000.0:.1f}\n"
            f"Spray action p/e/err: {self.last_metrics.get('policy_spray_action', 0.0):.2f}/"
            f"{self.last_metrics.get('expert_spray_action', 0.0):.2f}/"
            f"{self.last_metrics.get('action_spray_abs', 0.0):.2f}"
        )

    def update(self):
        episode_step = int(self.env.episode_length_buf[0].item())
        if episode_step < self.prev_episode_step:
            self.history = []
            self.cached_points = []
            self.cached_colors = []
            self.cached_sizes = []
            if self.draw is not None:
                self.draw.clear_lines()
                self.draw.clear_points()
        self.prev_episode_step = episode_step

        self.step_count += 1
        if self.step_count % self.interval != 0:
            return

        points, line_starts, line_ends = self._footprint_points()
        if args_cli.metrics_only:
            self._update_metrics_label()
            self._write_metrics_row()
            return
        if self.show_footprint_history and points and self.mode in ("footprints", "both"):
            self.history.extend(points)
            if self.max_points > 0 and len(self.history) > self.max_points:
                self.history = self.history[-self.max_points :]

        if self.enabled and self.draw is not None:
            self.draw.clear_lines()
            if line_starts:
                colors = [(0.0, 0.8, 1.0, 0.95)] * len(line_starts)
                if len(colors) >= 2:
                    colors[1] = (0.1, 1.0, 0.2, 1.0)
                if self.show_tool_axes and len(colors) >= 3:
                    colors[2] = (1.0, 0.2, 0.9, 1.0)
                self.draw.draw_lines(line_starts, line_ends, colors, [2.0] * len(line_starts))
        refresh_points = self.step_count % self.heatmap_interval == 0 or not self.cached_points
        if refresh_points:
            heat_points, heat_colors, heat_sizes = ([], [], [])
            if self.mode in ("heatmap", "both"):
                heat_points, heat_colors, heat_sizes = self._heatmap_points()
                if self.max_points > 0 and len(heat_points) > self.max_points:
                    stride = max(1, math.ceil(len(heat_points) / self.max_points))
                    if not self._heatmap_downsample_warned:
                        print(
                            "[INFO] Paint heatmap visualization is downsampled: "
                            f"{len(heat_points)} grid points -> {min(len(heat_points[::stride]), self.max_points)} debug points "
                            f"(--paint_vis_max_points={self.max_points}). "
                            "CSV paint metrics still use the full paint grid.",
                            flush=True,
                        )
                        self._heatmap_downsample_warned = True
                    heat_points = heat_points[::stride][: self.max_points]
                    heat_colors = heat_colors[::stride][: self.max_points]
                    heat_sizes = heat_sizes[::stride][: self.max_points]

            draw_points = []
            draw_colors = []
            draw_sizes = []
            if heat_points:
                draw_points.extend(heat_points)
                draw_colors.extend(heat_colors)
                draw_sizes.extend(heat_sizes)
            if self.show_footprint_history and self.history and self.mode in ("footprints", "both"):
                draw_points.extend(self.history)
                draw_colors.extend([(1.0, 0.05, 0.02, 0.75)] * len(self.history))
                draw_sizes.extend([6.0] * len(self.history))
            self.cached_points = draw_points
            self.cached_colors = draw_colors
            self.cached_sizes = draw_sizes

        if self.enabled and self.draw is not None:
            if refresh_points and self.cached_points:
                self.draw.clear_points()
                self.draw.draw_points(self.cached_points, self.cached_colors, self.cached_sizes)
            elif refresh_points:
                self.draw.clear_points()
        self._update_metrics_label()
        self._write_metrics_row()

    def close(self):
        if self.metrics_csv_file is not None:
            self._update_metrics_label()
            self._write_metrics_row(force=True)
            self.metrics_csv_file.flush()
            self.metrics_csv_file.close()
            self.metrics_csv_file = None


def main():
    print("[INFO] Starting play mode.", flush=True)
    run_mode = replay_mode_label()
    print(f"[INFO] Replay mode: {run_mode}", flush=True)

    block_ref = args_cli.block
    if block_ref is None and not args_cli.static:
        block_ref = discover_latest_block()
        if block_ref:
            print(f"[INFO] Auto-selected latest dynamic block: {block_ref}")
        else:
            print("[INFO] No complete dynamic block found; using built-in static board.")

    print("[INFO] Building environment config...", flush=True)
    env_cfg = make_env_cfg(block_ref)
    print("[INFO] Creating IsaacLab RL environment...", flush=True)
    raw_env = ManagerBasedRLEnv(cfg=env_cfg)
    print("[INFO] Injecting scene metadata...", flush=True)
    inject_scene_metadata(raw_env, block_ref)
    print("[INFO] Attaching replay trajectory and waypoint data...", flush=True)
    attach_play_data(raw_env, block_ref)

    print("[INFO] Wrapping environment for RSL-RL...", flush=True)
    env = RslRlVecEnvWrapper(raw_env)
    print("[INFO] Environment wrapper ready.", flush=True)
    policy = None
    pure_teacher_without_policy = run_mode == "PURE_TEACHER" and not args_cli.force_policy_load
    if pure_teacher_without_policy:
        print(
            "[INFO] PURE_TEACHER replay: skipping checkpoint load and using zero policy actions; "
            "expert action blend supplies the executed action.",
            flush=True,
        )
    else:
        print("[INFO] Resolving checkpoint...", flush=True)
        log_dir, checkpoint = resolve_checkpoint()
        print(f"[INFO] Log dir: {log_dir}", flush=True)
        print(f"[INFO] Checkpoint: {checkpoint}", flush=True)
        print("[INFO] Initializing policy runner...", flush=True)
        runner = OnPolicyRunner(env, get_ppo_cfg(), log_dir=log_dir, device=env.device)
        print("[INFO] Loading checkpoint...", flush=True)
        runner.load(checkpoint)
        print("[INFO] Checkpoint loaded.", flush=True)
        policy = runner.get_inference_policy(device=env.device)

    print("[INFO] Initializing play visualizer...", flush=True)
    visualizer = None if args_cli.no_paint_vis else PaintDebugVisualizer(
        raw_env,
        interval=args_cli.paint_vis_interval,
        heatmap_interval=args_cli.paint_heatmap_interval,
        max_points=args_cli.paint_vis_max_points,
        samples=args_cli.paint_vis_samples,
        mode=args_cli.paint_vis_mode,
        cone_rays=args_cli.spray_cone_rays,
        cone_rings=args_cli.spray_cone_rings,
        show_footprint_history=args_cli.show_footprint_history,
        show_tool_axes=args_cli.show_tool_axes,
        show_metrics=args_cli.show_spray_metrics,
    )

    print("[INFO] Resetting environment...", flush=True)
    env.reset()
    print("[INFO] Entering replay loop.", flush=True)
    progress_interval = max(1, int(args_cli.progress_interval))
    play_max_steps = max(0, int(args_cli.play_max_steps))
    complete_hold_count = 0
    try:
        while simulation_app.is_running():
            obs_data = env.get_observations()
            obs = obs_data[0] if isinstance(obs_data, tuple) else obs_data
            with torch.inference_mode():
                if policy is None:
                    actions = torch.zeros((raw_env.num_envs, 6), device=raw_env.device)
                else:
                    actions = policy(obs)
            env.step(actions)
            if visualizer is not None:
                visualizer.update()
            step = int(raw_env.episode_length_buf[0].item())
            if step > 0 and step % progress_interval == 0:
                phase = -1
                phase_total = -1
                if hasattr(raw_env, "trajectory_progress_buf") and hasattr(raw_env, "trajectory_length"):
                    phase = int(raw_env.trajectory_progress_buf[0].item())
                    phase_total = int(raw_env.trajectory_length) - 1
                print(
                    "[INFO] Replay progress: "
                    f"step={step}, phase={phase}/{phase_total}, "
                    f"painted={getattr(visualizer, 'last_metrics', {}).get('painted', 0.0) if visualizer else 0.0:.1f}%, "
                    f"seam0_high={getattr(visualizer, 'last_metrics', {}).get('seam0_high', 0.0) if visualizer else 0.0:.1f}%",
                    flush=True,
                )
            if args_cli.stop_on_phase_complete:
                phase = -1
                phase_total = -1
                if hasattr(raw_env, "trajectory_progress_buf") and hasattr(raw_env, "trajectory_length"):
                    phase = int(raw_env.trajectory_progress_buf[0].item())
                    phase_total = int(raw_env.trajectory_length) - 1
                if phase_total >= 0 and phase >= phase_total:
                    complete_hold_count += 1
                    if complete_hold_count >= max(0, int(args_cli.phase_complete_hold_steps)):
                        print(
                            "[INFO] Trajectory phase complete; stopping replay "
                            f"after hold={complete_hold_count} steps.",
                            flush=True,
                        )
                        if args_cli.hold_final_frame:
                            final_hold_steps = max(0, int(args_cli.final_hold_steps))
                            print(
                                "[INFO] Holding final frame. Close the window or press Ctrl+C to exit."
                                if final_hold_steps == 0
                                else f"[INFO] Holding final frame for {final_hold_steps} render updates.",
                                flush=True,
                            )
                            held_steps = 0
                            while simulation_app.is_running() and (
                                final_hold_steps == 0 or held_steps < final_hold_steps
                            ):
                                try:
                                    simulation_app.update()
                                except AttributeError:
                                    break
                                held_steps += 1
                        break
                else:
                    complete_hold_count = 0
            if play_max_steps > 0 and step >= play_max_steps:
                print(f"[INFO] play_max_steps={play_max_steps} reached; stopping replay.", flush=True)
                break
    finally:
        if visualizer is not None:
            visualizer.close()
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
