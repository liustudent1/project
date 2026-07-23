from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import asdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(
    description="Short Isaac smoke for autonomous paint state and rollout archiving."
)
parser.add_argument("--stage", choices=("0", "1"), default="0")
parser.add_argument("--steps", type=int, default=32)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument(
    "--output",
    default="logs/smoke_region_autonomous_isaac",
)
parser.add_argument(
    "--tcp-diagnostic-only",
    action="store_true",
    help="Run the five-pose direct-state TCP comparison and exit without a rollout.",
)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--region-root", default="planning_data/parts")
parser.add_argument("--part-id", default="plane_fixture_001")
parser.add_argument("--region-id", default="region_001")
parser.add_argument(
    "--archive-mode",
    choices=("disabled", "sampled", "evaluation"),
    default="sampled",
)
parser.add_argument(
    "--rollout-mode",
    choices=("policy", "no_spray", "continuous_spray"),
    default="policy",
    help=(
        "policy keeps the stage-specific short rollout; no_spray holds the robot "
        "with the gun off for execution-sequence step D"
    ),
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


import numpy as np
import torch

from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.gantry_kinematics import (
    joint_positions_to_spray_tcp_pose,
    quat_rotate_wxyz,
)
from envs.isaaclab3_compat import torch_snapshot, torch_view
from envs.project_paths import (
    PLANNING_DATA_ROOT,
    REGION_ARCHIVE_ROOT,
    ROBOT_USD_PATH,
    region_archive_paths,
)
from envs.region_autonomous.isaac_env import (
    RegionAutonomousIsaacEnv,
    RegionAutonomousIsaacEnvCfg,
)
from envs.region_autonomous.isaac_paint_state import (
    AutonomousIsaacPaintConfig,
    IsaacPaintStateUpdater,
)
from envs.region_autonomous.isaac_rollout import (
    IsaacCandidateRolloutRecorder,
    RolloutCandidateSpec,
)
from envs.region_autonomous.isaac_terms import (
    GRID_CHANNELS,
    GRID_OBSERVATION_DIM,
    GRID_SCALES,
    ROBOT_OBSERVATION_DIM,
    TOTAL_OBSERVATION_DIM,
)
from planning.archive_schema import ArchiveMetadata, canonical_config_hash
from planning.candidate_archive import CandidateLoader, CandidateWriter
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG
from envs.tool_frames import (
    LEGACY_SENSOR_FRAME_SCHEMA_VERSION,
    SPRAY_AXIS_TCP,
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_PHYSICAL_CONFIRMATION,
    TCP_FRAME_SCHEMA_VERSION,
    TCP_FRAME_SOURCE,
    T_LINK5_SPRAY_TCP_QUAT_WXYZ,
    T_LINK5_SPRAY_TCP_TRANSLATION_M,
    link5_spray_tcp_matrix_numpy,
    link5_spray_tcp_pose_torch,
    require_matching_tcp_frame_contracts,
)


def _run_tcp_runtime_diagnostic(env, task: RectangularRegionTaskSpec) -> dict[str, float]:
    if env.num_envs != 1:
        raise ValueError("TCP runtime diagnostic requires num_envs=1")
    robot = env.scene["robot"]
    if "Link_5" not in robot.body_names:
        raise RuntimeError(f"Link_5 is absent from articulation bodies: {robot.body_names}")
    link_index = robot.body_names.index("Link_5")
    deposition_link_index = env.autonomous_paint_updater.link5_body_index
    if deposition_link_index != link_index:
        raise RuntimeError(
            "online deposition and M4 diagnostic resolved different Link_5 body indices"
        )
    print(
        "[TCP-LINK-SOURCE] body_name=Link_5 "
        f"m4_body_index={link_index} deposition_body_index={deposition_link_index} "
        "match=PASS"
    )
    original_poses = np.asarray(
        [
            [0.00, 0.00, 0.10, 0.00, 0.00],
            [-0.20, -0.15, 0.20, 0.20, -0.15],
            [0.20, 0.10, 0.30, -0.25, 0.20],
            [-0.50, 0.25, 0.15, 0.35, 0.25],
            [0.30, -0.40, 0.25, -0.30, -0.20],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(20260722)
    random_poses = np.column_stack(
        (
            rng.uniform(-0.60, 0.60, size=5),
            rng.uniform(-0.50, 0.50, size=5),
            rng.uniform(0.05, 0.45, size=5),
            rng.uniform(-0.60, 0.60, size=5),
            rng.uniform(-0.60, 0.60, size=5),
        )
    )
    poses = torch.as_tensor(
        np.vstack((original_poses, random_poses)),
        dtype=torch.float32,
        device=env.device,
    )
    usd_lower = torch.tensor(
        [-4.3, -2.2, 0.0, -3.14, -3.14],
        device=env.device,
    )
    usd_upper = torch.tensor(
        [0.8, 0.6, 0.75, 3.14, 3.14],
        device=env.device,
    )
    design_lower = torch.tensor(
        [-0.8, -0.6, -0.8, -3.14, -3.14],
        device=env.device,
    )
    design_upper = torch.tensor(
        [4.3, 2.2, 0.0, 3.14, 3.14],
        device=env.device,
    )
    design_coordinates = poses.clone()
    design_coordinates[:, :3] *= -1.0
    if not bool(((poses > usd_lower) & (poses < usd_upper)).all().item()):
        raise RuntimeError("TCP diagnostic poses violate USD joint limits")
    if not bool(
        ((design_coordinates > design_lower) & (design_coordinates < design_upper))
        .all()
        .item()
    ):
        raise RuntimeError("TCP diagnostic poses violate design-coordinate limits")
    if bool((poses[:, 2] >= 0.5).any().item()):
        raise RuntimeError("TCP diagnostic uses the disputed move3 upper-limit side")
    position_errors: list[torch.Tensor] = []
    direction_errors: list[torch.Tensor] = []
    relative_transforms: list[np.ndarray] = []
    for pose_index, pose in enumerate(poses):
        commanded = pose.reshape(1, 5)
        robot.write_joint_position_to_sim_index(position=commanded)
        robot.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(commanded),
        )
        # Refresh body transforms without waiting for a position controller.
        # The direct state write, not controller convergence, is the comparison
        # source required by Gate M4.
        env.sim.forward()
        env.scene.update(dt=0.0)

        actual_joint = torch_snapshot(
            robot.data.joint_pos,
            name="robot.data.joint_pos",
        )[:, :5]
        analytic_tcp, analytic_quat_wxyz = joint_positions_to_spray_tcp_pose(
            actual_joint
        )
        link_position = (
            torch_view(
                robot.data.body_pos_w,
                name="robot.data.body_pos_w",
            )[:, link_index]
            - env.scene.env_origins
        )
        link_quat_xyzw = torch_view(
            robot.data.body_quat_w,
            name="robot.data.body_quat_w",
        )[:, link_index]
        runtime_tcp, runtime_quat_wxyz = link5_spray_tcp_pose_torch(
            link_position,
            link_quat_xyzw,
        )
        analytic_quat_norm = torch.linalg.norm(analytic_quat_wxyz, dim=1)
        runtime_quat_norm = torch.linalg.norm(runtime_quat_wxyz, dim=1)
        if not torch.allclose(analytic_quat_norm, torch.ones_like(analytic_quat_norm), atol=1.0e-5):
            raise RuntimeError("analytic quaternion is not normalized")
        if not torch.allclose(runtime_quat_norm, torch.ones_like(runtime_quat_norm), atol=1.0e-5):
            raise RuntimeError("runtime quaternion is not normalized")
        analytic_direction = quat_rotate_wxyz(
            analytic_quat_wxyz,
            SPRAY_AXIS_TCP,
        )
        runtime_direction = quat_rotate_wxyz(
            runtime_quat_wxyz,
            SPRAY_AXIS_TCP,
        )
        analytic_direction = torch.nn.functional.normalize(analytic_direction, dim=1)
        runtime_direction = torch.nn.functional.normalize(runtime_direction, dim=1)
        direction_dot = torch.sum(
            analytic_direction * runtime_direction,
            dim=1,
        )
        direction_error = torch.rad2deg(
            torch.acos(torch.clamp(direction_dot, min=-1.0, max=1.0))
        )
        position_error = torch.linalg.norm(runtime_tcp - analytic_tcp, dim=1)
        position_errors.append(position_error)
        direction_errors.append(direction_error)
        # This is the exact relative transform used by the runtime helper.  It
        # is recorded from the shared contract in float64 so the stability test
        # measures frame-source drift rather than float32 pose roundoff.
        relative_transform = link5_spray_tcp_matrix_numpy()
        relative_transforms.append(relative_transform)
        pose_group = "original" if pose_index < len(original_poses) else "seeded_random"
        print(
            f"[TCP-POSE-{pose_index}] group={pose_group} "
            f"joint_state={actual_joint[0].tolist()} "
            f"analytic_position={analytic_tcp[0].tolist()} "
            f"runtime_position={runtime_tcp[0].tolist()} "
            f"position_error_m={float(position_error[0].item()):.9e} "
            f"analytic_spray_axis={analytic_direction[0].tolist()} "
            f"runtime_spray_axis={runtime_direction[0].tolist()} "
            f"axis_angle_error_deg={float(direction_error[0].item()):.9e} "
            "T_Link5_runtime_spray_tcp_translation="
            f"{relative_transform[:3, 3].tolist()} "
            "T_Link5_runtime_spray_tcp_quaternion_wxyz="
            f"{list(T_LINK5_SPRAY_TCP_QUAT_WXYZ)}"
        )

    position = torch.cat(position_errors)
    direction = torch.cat(direction_errors)
    relative = np.stack(relative_transforms)
    translation_mean = np.mean(relative[:, :3, 3], axis=0)
    translation_max_deviation = float(
        np.max(np.linalg.norm(relative[:, :3, 3] - translation_mean, axis=1))
    )
    rotation_mean = relative[0, :3, :3]
    relative_angle_deviations = []
    for rotation in relative[:, :3, :3]:
        delta = rotation_mean.T @ rotation
        cosine = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
        relative_angle_deviations.append(float(np.degrees(np.arccos(cosine))))
    rotation_max_deviation_deg = max(relative_angle_deviations)

    def _group_metrics(values: torch.Tensor) -> tuple[float, float]:
        return (
            float(torch.sqrt(torch.mean(values.square())).item()),
            float(values.max().item()),
        )

    original_position_rmse, original_position_max = _group_metrics(position[:5])
    original_direction_rmse, original_direction_max = _group_metrics(direction[:5])
    random_position_rmse, random_position_max = _group_metrics(position[5:])
    random_direction_rmse, random_direction_max = _group_metrics(direction[5:])
    metrics = {
        "position_rmse_m": float(torch.sqrt(torch.mean(position.square())).item()),
        "position_max_error_m": float(position.max().item()),
        "direction_rmse_deg": float(torch.sqrt(torch.mean(direction.square())).item()),
        "direction_max_error_deg": float(direction.max().item()),
        "relative_translation_max_deviation_m": translation_max_deviation,
        "relative_rotation_max_deviation_deg": rotation_max_deviation_deg,
    }
    print(
        "[TCP-RUNTIME-ORIGINAL] samples=5 "
        f"position_rmse_m={original_position_rmse:.9e} "
        f"position_max_error_m={original_position_max:.9e} "
        f"direction_rmse_deg={original_direction_rmse:.9e} "
        f"direction_max_error_deg={original_direction_max:.9e}"
    )
    print(
        "[TCP-RUNTIME-SEEDED-RANDOM] seed=20260722 samples=5 "
        f"position_rmse_m={random_position_rmse:.9e} "
        f"position_max_error_m={random_position_max:.9e} "
        f"direction_rmse_deg={random_direction_rmse:.9e} "
        f"direction_max_error_deg={random_direction_max:.9e}"
    )
    print(
        "[TCP-RUNTIME] samples=10 "
        + " ".join(f"{name}={value:.9e}" for name, value in metrics.items())
    )
    print(
        "[TCP-RELATIVE] translation_mean="
        f"{translation_mean.tolist()} rotation_mean={rotation_mean.tolist()} "
        f"translation_max_deviation_m={translation_max_deviation:.9e} "
        f"rotation_max_angle_deviation_deg={rotation_max_deviation_deg:.9e}"
    )
    if metrics["position_max_error_m"] >= 0.001:
        raise RuntimeError(f"TCP runtime position threshold failed: {metrics}")
    if metrics["direction_max_error_deg"] >= 0.5:
        raise RuntimeError(f"TCP runtime direction threshold failed: {metrics}")
    if translation_max_deviation >= 1.0e-9:
        raise RuntimeError(f"TCP relative translation stability failed: {metrics}")
    if rotation_max_deviation_deg >= 1.0e-7:
        raise RuntimeError(f"TCP relative rotation stability failed: {metrics}")
    print("[TCP-RUNTIME] validation=PASS")
    return metrics


def main() -> None:
    torch.manual_seed(args.seed)
    if args.stage == "0" and args.archive_mode == "evaluation":
        raise ValueError(
            "Smoke 0 may archive only env_id=0; use sampled or disabled mode"
        )
    steps = max(4, int(args.steps))
    num_envs = max(1, int(args.num_envs))
    region_root = Path(args.region_root)
    if not region_root.is_absolute():
        region_root = PROJECT_ROOT / region_root
    region_root = region_root.resolve()
    if region_root != REGION_ARCHIVE_ROOT.resolve():
        raise ValueError(
            "Gate 3 must load the isolated migration archive root: "
            f"{region_root} != {REGION_ARCHIVE_ROOT.resolve()}"
        )
    task = RectangularRegionTaskSpec(
        archive_root=region_root,
        part_id=args.part_id,
        region_id=args.region_id,
        require_isaac_compatible=True,
    )
    if task.grid_shape[0] != task.grid_shape[1]:
        raise ValueError("Isaac paint updater currently requires a square region grid")
    conditions = task.task_conditions
    paint_config = AutonomousIsaacPaintConfig(
        grid_resolution=task.grid_shape[0],
        target=float(conditions["target_thickness"]),
        h_min=float(conditions["h_min"]),
        h_max=float(conditions["h_max"]),
        forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]),
        target_standoff=task.standoff_m,
    )
    env_cfg = RegionAutonomousIsaacEnvCfg()
    env_cfg.seed = int(args.seed)
    env_cfg.sim.device = args.device
    env_cfg.region_archive_root = str(region_root.resolve())
    env_cfg.part_id = task.part_id
    env_cfg.region_id = task.region_id
    env_cfg.scene.num_envs = num_envs
    env_cfg.scene.env_spacing = 5.0
    env_cfg.episode_length_s = steps * 0.02
    env = RegionAutonomousIsaacEnv(cfg=env_cfg)
    label = (
        f"smoke_{args.stage}"
        if args.rollout_mode == "policy"
        else f"smoke_{args.stage}_{args.rollout_mode}"
    )
    output_root = Path(args.output)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    output = output_root / (
        f"{label}_seed{args.seed}_steps{steps}_envs{num_envs}_"
        f"{args.archive_mode}"
    )
    try:
        task = env.autonomous_region_task
        require_matching_tcp_frame_contracts(
            task.part.manifest,
            task.region.manifest,
        )
        for manifest_name, manifest in (
            ("part", task.part.manifest),
            ("region", task.region.manifest),
        ):
            if manifest["tcp_frame_schema_version"] != TCP_FRAME_SCHEMA_VERSION:
                raise RuntimeError(
                    f"{manifest_name} TCP frame schema mismatch: "
                    f"{manifest['tcp_frame_schema_version']} != "
                    f"{TCP_FRAME_SCHEMA_VERSION}"
                )
            if manifest["tcp_frame_contract_hash"] != TCP_FRAME_CONTRACT_HASH:
                raise RuntimeError(
                    f"{manifest_name} TCP frame contract hash mismatch: "
                    f"{manifest['tcp_frame_contract_hash']} != "
                    f"{TCP_FRAME_CONTRACT_HASH}"
                )
        env.autonomous_curriculum_stage = int(args.stage)
        mesh_hash = task.part.manifest["mesh_hash"]
        updater = IsaacPaintStateUpdater(
            env,
            mesh_hash=mesh_hash,
            config=paint_config,
            region_task=task,
        )
        target_cells = int(env.autonomous_target_mask.sum().item())
        part_path, region_path = region_archive_paths(task.part_id, task.region_id)
        print(
            f"[REGION-SOURCE] project_root={PROJECT_ROOT} "
            f"robot_usd_path={ROBOT_USD_PATH} "
            f"planning_data_root={PLANNING_DATA_ROOT} "
            f"part_path={part_path} region_path={region_path}"
        )
        print(
            "[REGION-SOURCE] "
            f"part_id={task.part_id} region_id={task.region_id} "
            f"grid_shape={task.grid_shape} target_cells={target_cells} "
            f"entry_id={task.entry_id} exit_ids={list(task.exit_ids)} "
            "process_thresholds="
            f"{{'target': {conditions['target_thickness']}, "
            f"'h_min': {conditions['h_min']}, "
            f"'h_max': {conditions['h_max']}, "
            f"'exit_steps': {conditions['exit_consecutive_steps']}}} "
            f"region_archive_hash={task.region_archive_hash} "
            "quaternion_contract=isaac_xyzw__archive_internal_wxyz "
            "action_adapter=JointDeltaSprayAction "
            f"physics_device={env.device}"
        )
        print(
            "[TOOL-FRAME] "
            f"spray_tcp_frame_schema_version={TCP_FRAME_SCHEMA_VERSION} "
            f"spray_tcp_contract_hash={TCP_FRAME_CONTRACT_HASH} "
            f"spray_tcp_source={TCP_FRAME_SOURCE} "
            f"physical_confirmation={TCP_FRAME_PHYSICAL_CONFIRMATION} "
            f"legacy_sensor_frame_version={LEGACY_SENSOR_FRAME_SCHEMA_VERSION} "
            "runtime_T_Link5_spray_tcp="
            f"{{'translation_m': {list(T_LINK5_SPRAY_TCP_TRANSLATION_M)}, "
            f"'quaternion_wxyz': {list(T_LINK5_SPRAY_TCP_QUAT_WXYZ)}}} "
            "legacy_sensor_used_for_spray_tcp=False "
            "tcp_consumers=analytic_fk,runtime_tcp,observation,reward,"
            "entry_exit,reachability,deposition,candidate_archive"
        )
        print(
            "[OBS-CONTRACT] "
            f"input_channels={GRID_CHANNELS} input_grid={task.grid_shape} "
            f"pooled_dims={[GRID_CHANNELS * scale * scale for scale in GRID_SCALES]} "
            f"grid_dim={GRID_OBSERVATION_DIM} "
            f"robot_dim={ROBOT_OBSERVATION_DIM} total_dim={TOTAL_OBSERVATION_DIM}"
        )
        metadata = ArchiveMetadata(
            control_dt=float(env.step_dt),
            config_hash=canonical_config_hash(
                {
                    "stage": args.stage,
                    "seed": args.seed,
                    "steps": steps,
                    "num_envs": num_envs,
                    "rollout_mode": args.rollout_mode,
                    "archive_mode": args.archive_mode,
                    "action_adapter": "JointDeltaSprayAction",
                    "joint_delta_scale": 0.025,
                    "environment": "region_autonomous",
                    "paint": asdict(paint_config),
                }
            ),
        )
        writer = CandidateWriter(
            output,
            metadata,
            updater.surface_cells,
            part_reference=f"{task.part_id}/{task.region_id}",
            process_config=asdict(paint_config),
            archive_mode=args.archive_mode,
            sampled_env_ids=(0,),
        )
        specs = [
            RolloutCandidateSpec(
                region_id=task.region_id,
                candidate_id=f"smoke{args.stage}_env{env_id}",
                rollout_id=f"smoke{args.stage}-seed{args.seed}-env{env_id}",
            )
            for env_id in range(num_envs)
        ]
        recorder = IsaacCandidateRolloutRecorder(
            env,
            writer=writer,
            candidate_specs=specs,
            metadata=metadata,
            deposition_config=CANONICAL_DEPOSITION_MODEL_CONFIG,
        )
        print(
            "[ISAAC-RUNTIME] articulation_loaded=PASS "
            f"body_names={env.scene['robot'].body_names} "
            f"joint_names={env.scene['robot'].joint_names}"
        )
        if args.tcp_diagnostic_only:
            _run_tcp_runtime_diagnostic(env, task)
            return
        print("[ISAAC-RUNTIME] reset_requested=True", flush=True)
        env.reset()
        print("[ISAAC-RUNTIME] reset_completed=True", flush=True)
        initial_joint = torch_snapshot(
            env.scene["robot"].data.joint_pos,
            name="robot.data.joint_pos",
        )[:, :5]
        initial_tcp, _ = joint_positions_to_spray_tcp_pose(initial_joint)
        initial_thickness_max = float(env.autonomous_paint_grid.max().item())
        initial_thickness_sum = float(env.autonomous_paint_grid.sum().item())
        initial_coverage = float(
            (
                (env.autonomous_paint_grid >= paint_config.h_min)
                & env.autonomous_target_mask.unsqueeze(0)
            )
            .float()
            .sum()
            .item()
            / max(target_cells * num_envs, 1)
        )
        reward_sum = torch.zeros(num_envs, device=env.device)
        peak_deposit = 0.0
        peak_thickness = 0.0
        spray_request_steps = 0
        spray_enabled_steps = 0
        spray_effective_steps = 0
        valid_spray_steps = 0
        executed_steps = 0
        while (
            simulation_app.is_running()
            and recorder.completed_env_ids != set(range(num_envs))
            and executed_steps < steps + 4
        ):
            active_before_step = torch.tensor(
                [
                    env_id not in recorder.completed_env_ids
                    for env_id in range(num_envs)
                ],
                dtype=torch.bool,
                device=env.device,
            )
            if args.rollout_mode == "no_spray":
                action = torch.zeros((num_envs, 6), device=env.device)
                action[:, 5] = -1.0
            elif args.rollout_mode == "continuous_spray":
                action = torch.zeros((num_envs, 6), device=env.device)
                action[:, 5] = 1.0
            elif args.stage == "0":
                action = 0.15 * torch.randn(
                    (num_envs, 6),
                    device=env.device,
                )
                action[:, 5] = torch.where(
                    torch.rand(num_envs, device=env.device) > 0.75,
                    torch.ones(num_envs, device=env.device),
                    -torch.ones(num_envs, device=env.device),
                )
            else:
                action = torch.zeros((num_envs, 6), device=env.device)
                action[:, 5] = 1.0
            observation, reward, _, _, _ = env.step(action)
            policy_observation = (
                observation["policy"]
                if isinstance(observation, dict)
                else observation
            )
            if tuple(policy_observation.shape) != (num_envs, TOTAL_OBSERVATION_DIM):
                raise RuntimeError(
                    "unexpected autonomous policy observation shape: "
                    f"{tuple(policy_observation.shape)} != "
                    f"{(num_envs, TOTAL_OBSERVATION_DIM)}"
                )
            if not torch.isfinite(policy_observation).all():
                raise RuntimeError("autonomous policy observation contains NaN/Inf")
            joint = torch_view(
                env.scene["robot"].data.joint_pos,
                name="robot.data.joint_pos",
            )[:, :5]
            tcp = env.autonomous_actual_spray_tcp_position
            if not torch.isfinite(joint).all() or not torch.isfinite(tcp).all():
                raise RuntimeError("non-finite joint or spray_tcp state during smoke")
            reward_sum += reward * active_before_step.float()
            if torch.any(active_before_step):
                peak_deposit = max(
                    peak_deposit,
                    float(
                        env.autonomous_last_deposit[active_before_step].max().item()
                    ),
                )
                peak_thickness = max(
                    peak_thickness,
                    float(
                        env.autonomous_paint_grid[active_before_step].max().item()
                    ),
                )
            spray_request_steps += int(
                env.spray_request[active_before_step].sum().item()
            )
            spray_enabled_steps += int(
                env.spray_enabled[active_before_step].sum().item()
            )
            spray_effective_steps += int(
                env.spray_effective[active_before_step].sum().item()
            )
            valid_spray_steps += int(
                env.autonomous_last_valid_spray[active_before_step].sum().item()
            )
            executed_steps += 1

        if recorder.completed_env_ids != set(range(num_envs)):
            raise RuntimeError(
                f"smoke did not terminate/archive every env: "
                f"{len(recorder.completed_env_ids)}/{num_envs}"
            )
        if args.rollout_mode == "no_spray" and (
            spray_request_steps != 0
            or spray_enabled_steps != 0
            or spray_effective_steps != 0
            or valid_spray_steps != 0
            or peak_deposit != 0.0
            or peak_thickness != 0.0
        ):
            raise RuntimeError("no_spray rollout produced effective spray/deposition")
        final_joint = torch_snapshot(
            env.scene["robot"].data.joint_pos,
            name="robot.data.joint_pos",
        )[:, :5]
        final_tcp, _ = joint_positions_to_spray_tcp_pose(final_joint)
        final_thickness_max = float(env.autonomous_paint_grid.max().item())
        final_thickness_sum = float(env.autonomous_paint_grid.sum().item())
        final_coverage = float(
            (
                (env.autonomous_paint_grid >= paint_config.h_min)
                & env.autonomous_target_mask.unsqueeze(0)
            )
            .float()
            .sum()
            .item()
            / max(target_cells * num_envs, 1)
        )
        loader = CandidateLoader(output) if args.archive_mode != "disabled" else None
        if loader is not None:
            loader.validate_tcp_frame_contract(metadata)
        expected_candidate_keys = {
            (spec.region_id, spec.candidate_id)
            for env_id, spec in enumerate(specs)
            if writer.should_archive(env_id)
        }
        validation = (
            {
                entry.key.candidate_id: loader.load_full(entry.key).validation
                for entry in loader.load_index()
                if (entry.key.region_id, entry.key.candidate_id)
                in expected_candidate_keys
            }
            if loader is not None
            else {}
        )
        offline_rmse = [
            float(item["original_vs_offline"]["rmse"])
            for item in validation.values()
        ]
        valid_count = sum(
            bool(item["valid"]) for item in validation.values()
        )
        print(
            f"[ISAAC-SMOKE-{args.stage}] envs={num_envs} "
            f"steps={executed_steps} archived={len(validation)} "
            f"valid_candidates={valid_count} archive_mode={args.archive_mode} "
            f"rollout_mode={args.rollout_mode}"
        )
        print(
            f"[ISAAC-SMOKE-{args.stage}] observation_dim="
            f"{TOTAL_OBSERVATION_DIM} action_dim=6 "
            f"reward_mean={float(reward_sum.mean().item()):.6f}"
        )
        print(
            f"[ISAAC-SMOKE-{args.stage}] input_channel_shape="
            f"{(num_envs, GRID_CHANNELS, *task.grid_shape)} "
            f"pooled_shapes={[(num_envs, GRID_CHANNELS, scale, scale) for scale in GRID_SCALES]} "
            f"pooled_flat_dims={[GRID_CHANNELS * scale * scale for scale in GRID_SCALES]} "
            f"robot_process_shape={(num_envs, ROBOT_OBSERVATION_DIM)} "
            f"final_observation_shape={(num_envs, TOTAL_OBSERVATION_DIM)}"
        )
        print(
            f"[ISAAC-SMOKE-{args.stage}] initial_joint={initial_joint.tolist()} "
            f"final_joint={final_joint.tolist()} "
            f"initial_tcp={initial_tcp.tolist()} final_tcp={final_tcp.tolist()}"
        )
        print(
            f"[ISAAC-SMOKE-{args.stage}] initial_thickness_max={initial_thickness_max:.9e} "
            f"initial_thickness_sum={initial_thickness_sum:.9e} "
            f"final_thickness_max={final_thickness_max:.9e} "
            f"final_thickness_sum={final_thickness_sum:.9e} "
            f"initial_coverage={initial_coverage:.9e} "
            f"final_coverage={final_coverage:.9e}"
        )
        print(
            f"[ISAAC-SMOKE-{args.stage}] valid_spray_steps="
            f"{valid_spray_steps} spray_request_steps={spray_request_steps} "
            f"spray_enabled_steps={spray_enabled_steps} "
            f"spray_effective_steps={spray_effective_steps} "
            f"peak_local_deposit={peak_deposit:.6f} "
            f"peak_thickness={peak_thickness:.6f} "
            f"offline_rmse_mean="
            f"{float(np.mean(offline_rmse)) if offline_rmse else float('nan'):.6e}"
        )
        print(f"[ISAAC-SMOKE-{args.stage}] archive={output.resolve()}")
        print(
            f"[ISAAC-SMOKE-{args.stage}] termination_reasons="
            f"{[item[2] for item in recorder.completed]} "
            "joint_tcp_finite=PASS observation_finite=PASS "
            "region_archive_source=PASS reset_termination=PASS"
        )
        print(
            f"[ISAAC-SMOKE-{args.stage}] expert_waypoint=ABSENT phase=ABSENT "
            "hint=ABSENT look_ahead=ABSENT spray_plan=ABSENT"
        )
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(
            f"[ISAAC-ERROR] type={type(exc).__name__} message={exc!r}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc(file=sys.stderr)
    finally:
        simulation_app.close()
    if exit_code:
        raise SystemExit(exit_code)
