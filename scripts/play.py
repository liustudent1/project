"""Play/inference entry point for the 5-DOF spray robot.

This script is intentionally visualization-friendly. Training stays lean in
scripts/train.py; paint debug drawing lives here only.
"""

import argparse
import glob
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
parser.add_argument("--no_paint_vis", action="store_true", help="Disable play-only paint debug visualization.")
parser.add_argument("--paint_vis_interval", type=int, default=1, help="Draw live spray cone every N sim steps.")
parser.add_argument("--paint_heatmap_interval", type=int, default=4, help="Refresh accumulated heatmap points every N sim steps.")
parser.add_argument("--paint_vis_max_points", type=int, default=4000, help="Max accumulated debug paint points.")
parser.add_argument("--paint_vis_samples", type=int, default=24, help="Number of points per circular footprint.")
parser.add_argument("--paint_deposit_rate", type=float, default=None, help="Override paint deposit rate for process-flow experiments.")
parser.add_argument("--spray_profile_sigma_factor", type=float, default=None, help="Override spray Gaussian profile sigma/radius. Use 0 for the old flat footprint.")
parser.add_argument("--enable_process_obs", action="store_true", help="Enable process-parameter observations for matching adaptive-policy checkpoints.")
parser.add_argument("--spray_cone_rays", type=int, default=12, help="Number of wireframe rays used to draw the live spray cone.")
parser.add_argument("--spray_cone_rings", type=int, default=2, help="Number of footprint rings used to draw the live spray cone.")
parser.add_argument("--show_tool_axes", action="store_true", help="Draw the tool local +Y axis for wrist-orientation debugging.")
parser.add_argument("--show_spray_metrics", action="store_true", default=True, help="Show live spray angle/standoff metrics in a small UI window.")
parser.add_argument("--no_spray_metrics", action="store_false", dest="show_spray_metrics", help="Hide the live spray metrics UI window.")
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
if args_cli.paint_deposit_rate is not None:
    os.environ["PAINT_DEPOSIT_RATE"] = str(float(args_cli.paint_deposit_rate))
if args_cli.spray_profile_sigma_factor is not None:
    os.environ["SPRAY_PROFILE_SIGMA_FACTOR"] = str(float(args_cli.spray_profile_sigma_factor))
if args_cli.enable_process_obs:
    os.environ["PAINTING_ENABLE_PROCESS_OBS"] = "1"

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

from envs import surface_metadata
from envs.env_cfg import PaintingEnvCfg, PaintingSceneCfg, build_dynamic_board_constants
from envs.gantry_kinematics import nozzle_tcp_from_sensor_data, quat_rotate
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
        print(f"[INFO] Loaded waypoints: {waypoint_path}")
    else:
        print("[WARN] No optimized_aco_waypoints.pt found for play.")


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
        self.show_tool_axes = show_tool_axes
        self.show_metrics = show_metrics
        self.metrics_label = None
        self.last_metrics = {
            "angle_deg": 0.0,
            "standoff": 0.0,
            "valid": False,
            "trigger": False,
            "painted": 0.0,
            "overpaint": 0.0,
            "mean_film": 0.0,
            "max_film": 0.0,
        }
        self.step_count = 0
        self.prev_episode_step = 0
        self.history = []
        self.cached_points = []
        self.cached_colors = []
        self.cached_sizes = []
        self.enabled = False
        self.draw = None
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

                self.metrics_window = ui.Window("Spray Metrics", width=330, height=168)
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

        center = surface_metadata.surface_center(self.env)
        normal = surface_metadata.surface_normal(self.env)
        u_axis, v_axis = surface_metadata.surface_frame(self.env)
        extent_u, extent_v = surface_metadata.surface_extents(self.env)
        origin_w = self.env.scene.env_origins[0]
        res_u, res_v = grid.shape
        stride = max(1, int(max(res_u, res_v) / 64))

        points = []
        colors = []
        sizes = []
        for i in range(0, res_u, stride):
            u = -extent_u / 2.0 + extent_u * i / max(1, res_u - 1)
            for j in range(0, res_v, stride):
                thickness = float(grid[i, j].item())
                if thickness <= 0.01:
                    continue
                v = -extent_v / 2.0 + extent_v * j / max(1, res_v - 1)
                point = center + u * u_axis + v * v_axis - normal * 0.001 + origin_w
                points.append(point.detach().cpu().tolist())
                colors.append(self._color_from_thickness(thickness))
                sizes.append(5.0)
        return points, colors, sizes

    def _footprint_points(self):
        sensor = self.env.scene.sensors["spray_gun_sensor"]
        nozzle_pos, quat = nozzle_tcp_from_sensor_data(sensor.data, self.env.scene.env_origins)
        spray_dir = quat_rotate(quat, (1.0, 0.0, 0.0))
        spray_dir = spray_dir / (torch.linalg.norm(spray_dir, dim=1, keepdim=True) + 1e-8)

        t, hit, hit_u, hit_v, denom = surface_metadata.project_ray_to_surface(self.env, nozzle_pos, spray_dir)
        extent_u, extent_v = surface_metadata.surface_extents(self.env)
        trigger_tensor = getattr(self.env, "spray_effective_trigger", getattr(self.env, "spray_trigger", torch.zeros(1, device=self.env.device)))
        trigger_on = bool(trigger_tensor[0].item())
        valid = (
            trigger_on
            and denom[0].item() > 1e-4
            and 0.02 < t[0].item() < 1.50
            and -extent_u / 2 <= hit_u[0].item() <= extent_u / 2
            and -extent_v / 2 <= hit_v[0].item() <= extent_v / 2
        )

        normal = surface_metadata.surface_normal(self.env)
        u_axis, v_axis = surface_metadata.surface_frame(self.env)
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
                "trigger": trigger_on,
                "painted": self.last_metrics.get("painted", 0.0),
                "overpaint": self.last_metrics.get("overpaint", 0.0),
                "mean_film": self.last_metrics.get("mean_film", 0.0),
                "max_film": self.last_metrics.get("max_film", 0.0),
            }
            return [], [], []

        line_starts = [nozzle_w.detach().cpu().tolist()]
        line_ends = [ray_end_w.detach().cpu().tolist()]

        radius = float(torch.clamp(t[0] * math.tan(math.radians(12.0)), min=0.03, max=0.20).item())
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
            point = center + math.cos(angle) * radius * u_axis + math.sin(angle) * radius * v_axis + origin_w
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
                point = center + math.cos(angle) * radius * ring_radius_scale * u_axis + math.sin(angle) * radius * ring_radius_scale * v_axis + origin_w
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
                point = center + math.cos(angle) * r * u_axis + math.sin(angle) * r * v_axis + origin_w
                points.append(point)
        self.last_metrics = {
            "angle_deg": angle_deg,
            "standoff": float(t[0].item()),
            "valid": valid,
            "trigger": trigger_on,
            "painted": self.last_metrics.get("painted", 0.0),
            "overpaint": self.last_metrics.get("overpaint", 0.0),
            "mean_film": self.last_metrics.get("mean_film", 0.0),
            "max_film": self.last_metrics.get("max_film", 0.0),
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

    def _update_metrics_label(self):
        if self.metrics_label is None:
            return
        self._update_paint_stats()
        status = "ON" if self.last_metrics["valid"] else ("CMD_INVALID" if self.last_metrics["trigger"] else "OFF")
        self.metrics_label.text = (
            f"Angle to normal: {self.last_metrics['angle_deg']:.2f} deg\n"
            f"Standoff: {self.last_metrics['standoff']:.3f} m\n"
            f"Spray: {status}\n"
            f"Painted: {self.last_metrics['painted']:.1f} %\n"
            f"Overpaint: {self.last_metrics['overpaint']:.1f} %\n"
            f"Mean film: {self.last_metrics['mean_film']:.2f}\n"
            f"Max film: {self.last_metrics['max_film']:.2f}"
        )

    def update(self):
        if not self.enabled:
            return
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
        if points and self.mode in ("footprints", "both"):
            self.history.extend(points)
            if self.max_points > 0 and len(self.history) > self.max_points:
                self.history = self.history[-self.max_points :]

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

            draw_points = []
            draw_colors = []
            draw_sizes = []
            if heat_points:
                draw_points.extend(heat_points)
                draw_colors.extend(heat_colors)
                draw_sizes.extend(heat_sizes)
            if self.history and self.mode in ("footprints", "both"):
                draw_points.extend(self.history)
                draw_colors.extend([(1.0, 0.05, 0.02, 0.75)] * len(self.history))
                draw_sizes.extend([6.0] * len(self.history))
            self.cached_points = draw_points
            self.cached_colors = draw_colors
            self.cached_sizes = draw_sizes

        if refresh_points and self.cached_points:
            self.draw.clear_points()
            self.draw.draw_points(self.cached_points, self.cached_colors, self.cached_sizes)
        elif refresh_points:
            self.draw.clear_points()
        self._update_metrics_label()


def main():
    print("[INFO] Starting play mode.")

    block_ref = args_cli.block
    if block_ref is None and not args_cli.static:
        block_ref = discover_latest_block()
        if block_ref:
            print(f"[INFO] Auto-selected latest dynamic block: {block_ref}")
        else:
            print("[INFO] No complete dynamic block found; using built-in static board.")

    env_cfg = make_env_cfg(block_ref)
    raw_env = ManagerBasedRLEnv(cfg=env_cfg)
    inject_scene_metadata(raw_env, block_ref)
    attach_play_data(raw_env, block_ref)

    env = RslRlVecEnvWrapper(raw_env)
    log_dir, checkpoint = resolve_checkpoint()
    print(f"[INFO] Log dir: {log_dir}")
    print(f"[INFO] Checkpoint: {checkpoint}")

    runner = OnPolicyRunner(env, get_ppo_cfg(), log_dir=log_dir, device=env.device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=env.device)

    visualizer = None if args_cli.no_paint_vis else PaintDebugVisualizer(
        raw_env,
        interval=args_cli.paint_vis_interval,
        heatmap_interval=args_cli.paint_heatmap_interval,
        max_points=args_cli.paint_vis_max_points,
        samples=args_cli.paint_vis_samples,
        mode=args_cli.paint_vis_mode,
        cone_rays=args_cli.spray_cone_rays,
        cone_rings=args_cli.spray_cone_rings,
        show_tool_axes=args_cli.show_tool_axes,
        show_metrics=args_cli.show_spray_metrics,
    )

    env.reset()
    while simulation_app.is_running():
        obs_data = env.get_observations()
        obs = obs_data[0] if isinstance(obs_data, tuple) else obs_data
        with torch.inference_mode():
            actions = policy(obs)
        env.step(actions)
        if visualizer is not None:
            visualizer.update()

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
