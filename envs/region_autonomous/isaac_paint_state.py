from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from envs import surface_metadata
from envs.isaaclab3_compat import torch_view
from envs.tool_frames import (
    SPRAY_AXIS_TCP,
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_SCHEMA_VERSION,
    link5_spray_tcp_pose_torch,
    quat_rotate_wxyz_torch,
)
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_ACCUMULATION,
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_DTYPE,
    DEPOSITION_MODEL_SCHEMA_VERSION,
    DEPOSITION_MODEL_SOURCE,
)
from planning.deposition_kernel import canonical_deposition_step
from planning.surface_cells import GlobalSurfaceCellTable

from envs.region_autonomous.surface_grid import (
    build_rectangular_surface_cell_table,
    rectangular_grid_subdivision_hash,
)

if TYPE_CHECKING:
    from envs.region_autonomous.first_task import RectangularRegionTaskSpec


@dataclass(frozen=True)
class AutonomousIsaacPaintConfig:
    grid_resolution: int = 40
    target: float = 1.0
    h_min: float = 0.8
    h_max: float = 1.25
    deposition_rate_per_second: float = 2.04
    cone_half_angle_deg: float = 12.0
    target_standoff: float = 0.35
    min_standoff: float = 0.28
    max_standoff: float = 0.70
    min_alignment_cos: float = 0.984807753012208
    gaussian_sigma_factor: float = 0.0
    cell_centered: bool = True
    forbidden_cell_threshold: float = 0.01

    @property
    def deposit_rate_per_step(self) -> float:
        """Compatibility view only; authoritative updates multiply rate by actual dt."""

        return (
            self.deposition_rate_per_second
            * CANONICAL_DEPOSITION_MODEL_CONFIG.default_control_dt_s
        )

    @property
    def subdivision_config_hash(self) -> str:
        return rectangular_grid_subdivision_hash(
            (self.grid_resolution, self.grid_resolution),
            cell_centered=self.cell_centered,
        )


def build_plane_surface_cells_from_metadata(
    metadata: dict[str, object],
    *,
    mesh_hash: str,
    config: AutonomousIsaacPaintConfig = AutonomousIsaacPaintConfig(),
) -> tuple[GlobalSurfaceCellTable, np.ndarray]:
    if str(metadata.get("surface_mode", "plane")) != "plane":
        raise ValueError("plane surface-cell generation requires surface_mode='plane'")
    table, mapping, _ = build_rectangular_surface_cell_table(
        center=metadata["surface_center"],
        normal=metadata["surface_normal"],
        tangent_u=metadata["tangent_u"],
        tangent_v=metadata["tangent_v"],
        extent_u=float(metadata["extent_u"]),
        extent_v=float(metadata["extent_v"]),
        grid_shape=(config.grid_resolution, config.grid_resolution),
        mesh_hash=mesh_hash,
        coordinate_frame="robot_base",
        cell_centered=config.cell_centered,
    )
    return table, mapping


class IsaacPaintStateUpdater:
    def __init__(
        self,
        env,
        *,
        mesh_hash: str,
        config: AutonomousIsaacPaintConfig = AutonomousIsaacPaintConfig(),
        sensor_name: str = "spray_gun_sensor",
        region_task: RectangularRegionTaskSpec | None = None,
    ) -> None:
        self.config = config
        self.sensor_name = sensor_name
        self.region_task = region_task
        self._validate_deposition_config()
        robot = env.scene["robot"]
        if "Link_5" not in robot.body_names:
            raise ValueError(
                f"Link_5 is absent from articulation bodies: {robot.body_names}"
            )
        self.link5_body_index = robot.body_names.index("Link_5")
        if region_task is None:
            self.surface_cells, self.local_to_global_surface_cell_id = (
                self._build_surface_cells(env, mesh_hash)
            )
        else:
            self.surface_cells, self.local_to_global_surface_cell_id = (
                self._load_archived_surface_cells(region_task, mesh_hash)
            )
        self.cell_positions = torch.as_tensor(
            self.surface_cells.position_base,
            dtype=torch.float32,
            device=env.device,
        )
        self.cell_normals = torch.as_tensor(
            self.surface_cells.normal_base,
            dtype=torch.float32,
            device=env.device,
        )
        resolution = config.grid_resolution
        env.autonomous_paint_grid = torch.zeros(
            (env.num_envs, resolution, resolution),
            device=env.device,
        )
        if region_task is None:
            edge = torch.zeros(
                (resolution, resolution),
                dtype=torch.bool,
                device=env.device,
            )
            edge[[0, -1], :] = True
            edge[:, [0, -1]] = True
            env.autonomous_valid_mask = torch.ones_like(edge)
            env.autonomous_target_mask = torch.ones_like(edge)
            env.autonomous_forbidden_mask = torch.zeros_like(edge)
            env.autonomous_neighbor_region_mask = torch.zeros_like(edge)
            env.autonomous_artificial_seam_mask = torch.zeros_like(edge)
            env.autonomous_boundary_distance = self._index_boundary_distance(
                resolution,
                env.device,
            )
            env.autonomous_reachability = torch.ones_like(
                env.autonomous_boundary_distance
            )
            env.autonomous_core_mask = ~edge
            self.initial_thickness = torch.zeros(
                (resolution, resolution),
                device=env.device,
            )
        else:
            grid = region_task.region.grid
            env.autonomous_valid_mask = self._mask_tensor(
                grid, "valid_mask", env.device
            )
            env.autonomous_target_mask = self._mask_tensor(
                grid, "current_target_mask", env.device
            )
            env.autonomous_forbidden_mask = self._mask_tensor(
                grid, "hard_forbidden_mask", env.device
            )
            env.autonomous_neighbor_region_mask = self._mask_tensor(
                grid, "neighbor_region_mask", env.device
            )
            env.autonomous_artificial_seam_mask = self._mask_tensor(
                grid, "artificial_seam_mask", env.device
            )
            env.autonomous_boundary_distance = torch.as_tensor(
                np.asarray(grid["boundary_distance_grid"], dtype=np.float32),
                device=env.device,
            )
            env.autonomous_reachability = torch.as_tensor(
                np.asarray(grid["reachability_grid"], dtype=np.float32),
                device=env.device,
            )
            env.autonomous_core_mask = (
                env.autonomous_target_mask & ~env.autonomous_forbidden_mask
            )
            self.initial_thickness = torch.as_tensor(
                region_task.episode_task.current_thickness,
                dtype=torch.float32,
                device=env.device,
            )
            env.autonomous_paint_grid[:] = self.initial_thickness
        env.autonomous_deposition_allowed_mask = (
            env.autonomous_valid_mask
            & ~env.autonomous_forbidden_mask
            & (
                env.autonomous_target_mask
                | env.autonomous_neighbor_region_mask
                | env.autonomous_artificial_seam_mask
            )
        )
        env.autonomous_last_deposit = torch.zeros_like(env.autonomous_paint_grid)
        env.autonomous_last_distance = torch.full(
            (env.num_envs,),
            float("nan"),
            device=env.device,
        )
        env.autonomous_last_normal_error = torch.full(
            (env.num_envs,),
            float("nan"),
            device=env.device,
        )
        env.autonomous_last_valid_spray = torch.zeros(
            env.num_envs,
            dtype=torch.bool,
            device=env.device,
        )
        env.autonomous_deficit_reduction = torch.zeros(
            env.num_envs,
            device=env.device,
        )
        env.autonomous_useful_deposit = torch.zeros(
            env.num_envs,
            device=env.device,
        )
        env.autonomous_new_overpaint = torch.zeros(
            env.num_envs,
            device=env.device,
        )
        env.autonomous_forbidden_affected_area_ratio = torch.zeros(
            env.num_envs,
            device=env.device,
        )
        env.autonomous_forbidden_deposition_ratio = torch.zeros(
            env.num_envs,
            device=env.device,
        )
        env.autonomous_cross_region_deposition = torch.zeros(
            env.num_envs,
            device=env.device,
        )
        env.autonomous_cross_region_deposition_ratio = torch.zeros(
            env.num_envs,
            device=env.device,
        )
        env.spray_effective_trigger = torch.zeros(
            env.num_envs,
            dtype=torch.bool,
            device=env.device,
        )
        env.spray_request = torch.zeros_like(env.spray_effective_trigger)
        env.spray_enabled = torch.zeros_like(env.spray_effective_trigger)
        env.spray_effective = torch.zeros_like(env.spray_effective_trigger)
        env.gun_available = torch.ones_like(env.spray_effective_trigger)
        env.global_safety_interlock = torch.zeros_like(env.spray_effective_trigger)
        env.autonomous_actual_spray_tcp_position = torch.zeros(
            (env.num_envs, 3), dtype=torch.float32, device=env.device
        )
        env.autonomous_actual_spray_tcp_quat_wxyz = torch.zeros(
            (env.num_envs, 4), dtype=torch.float32, device=env.device
        )
        env.autonomous_actual_spray_axis = torch.zeros(
            (env.num_envs, 3), dtype=torch.float32, device=env.device
        )
        env.autonomous_affected_cell_count = torch.zeros(
            env.num_envs, dtype=torch.int64, device=env.device
        )
        env.autonomous_deposition_control_dt = torch.full(
            (env.num_envs,),
            CANONICAL_DEPOSITION_MODEL_CONFIG.default_control_dt_s,
            dtype=torch.float32,
            device=env.device,
        )
        self._contract_log_emitted = False
        env.autonomous_paint_updater = self

    def reset(self, env, env_ids: torch.Tensor) -> None:
        env.autonomous_paint_grid[env_ids] = self.initial_thickness
        env.autonomous_last_deposit[env_ids] = 0.0
        env.autonomous_last_distance[env_ids] = float("nan")
        env.autonomous_last_normal_error[env_ids] = float("nan")
        env.autonomous_last_valid_spray[env_ids] = False
        env.autonomous_deficit_reduction[env_ids] = 0.0
        env.autonomous_useful_deposit[env_ids] = 0.0
        env.autonomous_new_overpaint[env_ids] = 0.0
        env.autonomous_forbidden_affected_area_ratio[env_ids] = 0.0
        env.autonomous_forbidden_deposition_ratio[env_ids] = 0.0
        env.autonomous_cross_region_deposition[env_ids] = 0.0
        env.autonomous_cross_region_deposition_ratio[env_ids] = 0.0
        env.spray_effective_trigger[env_ids] = False
        env.spray_request[env_ids] = False
        env.spray_enabled[env_ids] = False
        env.spray_effective[env_ids] = False
        env.autonomous_affected_cell_count[env_ids] = 0

    def update(self, env, *, dt: float) -> None:
        robot = env.scene["robot"]
        link5_position = torch_view(
            robot.data.body_pos_w,
            name="robot.data.body_pos_w",
        )[:, self.link5_body_index] - env.scene.env_origins
        link5_quat_xyzw = torch_view(
            robot.data.body_quat_w,
            name="robot.data.body_quat_w",
        )[:, self.link5_body_index]
        tcp, quat_wxyz = link5_spray_tcp_pose_torch(
            link5_position,
            link5_quat_xyzw,
        )
        direction = quat_rotate_wxyz_torch(
            quat_wxyz,
            torch.as_tensor(SPRAY_AXIS_TCP, device=env.device),
        )
        direction = direction / (
            torch.linalg.norm(direction, dim=1, keepdim=True) + 1.0e-8
        )
        request = getattr(
            env,
            "spray_request",
            getattr(
                env,
                "spray_command",
                torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            ),
        ).to(dtype=torch.bool)
        gun_available = getattr(
            env,
            "gun_available",
            torch.ones(env.num_envs, dtype=torch.bool, device=env.device),
        ).to(dtype=torch.bool)
        safety_interlock = getattr(
            env,
            "global_safety_interlock",
            torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
        ).to(dtype=torch.bool)
        enabled = request & gun_available & ~safety_interlock
        result = canonical_deposition_step(
            surface_positions=self.cell_positions,
            surface_normals=self.cell_normals,
            valid_cell_mask=env.autonomous_deposition_allowed_mask.reshape(-1),
            tcp_position=tcp,
            spray_axis=direction,
            spray_enabled=enabled,
            dt=dt,
            current_thickness=env.autonomous_paint_grid.reshape(env.num_envs, -1),
        )
        deposit = result.delta_thickness.reshape(
            env.num_envs,
            self.config.grid_resolution,
            self.config.grid_resolution,
        )
        before = env.autonomous_paint_grid
        after = result.next_thickness.reshape(
            env.num_envs,
            self.config.grid_resolution,
            self.config.grid_resolution,
        )
        core = env.autonomous_core_mask.unsqueeze(0)
        target = env.autonomous_target_mask.unsqueeze(0)
        forbidden = env.autonomous_forbidden_mask.unsqueeze(0)
        neighbor = env.autonomous_neighbor_region_mask.unsqueeze(0)
        deficit_before = torch.clamp(self.config.target - before, min=0.0)
        deficit_after = torch.clamp(self.config.target - after, min=0.0)
        over_before = torch.clamp(before - self.config.h_max, min=0.0)
        over_after = torch.clamp(after - self.config.h_max, min=0.0)
        core_count = torch.clamp(core.sum(), min=1)
        env.autonomous_deficit_reduction = (
            ((deficit_before - deficit_after) * core).sum(dim=(1, 2))
            / core_count
        )
        env.autonomous_useful_deposit = (
            (torch.minimum(deposit, deficit_before) * target).sum(dim=(1, 2))
            / torch.clamp(target.sum(), min=1)
        )
        env.autonomous_new_overpaint = (
            ((over_after - over_before) * target).sum(dim=(1, 2))
            / torch.clamp(target.sum(), min=1)
        )
        target_deposition = (deposit * target).sum(dim=(1, 2))
        forbidden_deposition = (deposit * forbidden).sum(dim=(1, 2))
        cross_region_deposition = (deposit * neighbor).sum(dim=(1, 2))
        deposition_denominator = torch.clamp(target_deposition, min=1.0e-8)
        env.autonomous_forbidden_deposition_ratio = (
            forbidden_deposition / deposition_denominator
        )
        env.autonomous_cross_region_deposition = cross_region_deposition
        env.autonomous_cross_region_deposition_ratio = (
            cross_region_deposition / deposition_denominator
        )
        env.autonomous_forbidden_affected_area_ratio = (
            ((after >= self.config.forbidden_cell_threshold) & forbidden).sum(
                dim=(1, 2)
            )
            / torch.clamp(forbidden.sum(), min=1)
        )
        env.autonomous_last_deposit = deposit
        env.autonomous_paint_grid = after
        to_cells = self.cell_positions.unsqueeze(0) - tcp.unsqueeze(1)
        radial = torch.linalg.vector_norm(
            to_cells
            - result.standoff_per_cell.unsqueeze(2) * direction.unsqueeze(1),
            dim=2,
        )
        geometry_valid = (
            env.autonomous_valid_mask.reshape(1, -1)
            & (result.standoff_per_cell >= self.config.min_standoff)
            & (result.standoff_per_cell <= self.config.max_standoff)
            & (result.alignment_per_cell >= self.config.min_alignment_cos)
            & (radial <= result.footprint_radius)
        )
        closest_axial = torch.where(
            geometry_valid,
            result.standoff_per_cell,
            torch.full_like(result.standoff_per_cell, float("inf")),
        ).min(dim=1).values
        fallback_distance = surface_metadata.signed_distance_to_surface(env, tcp)
        env.autonomous_last_distance = torch.where(
            torch.isfinite(closest_axial),
            closest_axial,
            fallback_distance,
        )
        local_normal = surface_metadata.surface_normal_at(env, tcp)
        normal_cos = torch.clamp(
            torch.sum(direction * local_normal, dim=1),
            min=-1.0,
            max=1.0,
        )
        env.autonomous_last_normal_error = torch.acos(normal_cos)
        env.autonomous_last_valid_spray = result.spray_effective
        env.spray_request = request
        env.spray_enabled = enabled
        env.spray_effective = result.spray_effective
        env.spray_effective_trigger = result.spray_effective
        env.spray_trigger = result.spray_effective
        env.autonomous_actual_spray_tcp_position = tcp.detach().clone()
        env.autonomous_actual_spray_tcp_quat_wxyz = quat_wxyz.detach().clone()
        env.autonomous_actual_spray_axis = direction.detach().clone()
        env.autonomous_affected_cell_count = result.affected_cell_count.detach().clone()
        env.autonomous_deposition_control_dt = torch.full(
            (env.num_envs,), float(dt), dtype=torch.float32, device=env.device
        )
        self._emit_contract_log_once()

    def _validate_deposition_config(self) -> None:
        canonical = CANONICAL_DEPOSITION_MODEL_CONFIG
        actual = (
            self.config.target,
            self.config.h_min,
            self.config.h_max,
            self.config.deposition_rate_per_second,
            self.config.cone_half_angle_deg,
            self.config.target_standoff,
            self.config.min_standoff,
            self.config.max_standoff,
            self.config.min_alignment_cos,
            self.config.gaussian_sigma_factor,
        )
        expected = (
            canonical.target_thickness,
            canonical.h_min,
            canonical.h_max,
            canonical.deposition_rate_per_second,
            canonical.cone_half_angle_deg,
            canonical.standard_standoff_m,
            canonical.allowed_standoff_min_m,
            canonical.allowed_standoff_max_m,
            canonical.alignment_threshold,
            0.0,
        )
        if any(
            not math.isclose(left, right, rel_tol=0.0, abs_tol=1.0e-12)
            for left, right in zip(actual, expected)
        ):
            raise ValueError(
                "AutonomousIsaacPaintConfig disagrees with the frozen deposition contract"
            )

    def _emit_contract_log_once(self) -> None:
        if self._contract_log_emitted:
            return
        print(
            "[DEPOSITION-CONTRACT] "
            f"deposition_model_schema_version={DEPOSITION_MODEL_SCHEMA_VERSION} "
            f"deposition_model_contract_hash={DEPOSITION_MODEL_CONTRACT_HASH} "
            f"deposition_kernel={DEPOSITION_MODEL_SOURCE} "
            f"deposition_tcp_frame_schema_version={TCP_FRAME_SCHEMA_VERSION} "
            f"deposition_tcp_contract_hash={TCP_FRAME_CONTRACT_HASH} "
            "deposition_joint_source=not_authoritative_for_deposition "
            "deposition_link_source=robot.data.body_pos_w/body_quat_w[Link_5] "
            "deposition_tcp_source=actual_runtime_link5_plus_canonical_contract "
            "deposition_spray_request_source=action_adapter.spray_request "
            "deposition_spray_enabled_source=request_and_gun_available_and_no_global_safety_interlock "
            "deposition_spray_effective_semantics=spray_enabled_and_any_delta_thickness_gt_zero "
            "deposition_dt_source=recorded_control_dt "
            f"deposition_dtype={DEPOSITION_MODEL_DTYPE} "
            f"deposition_clamp_semantics={DEPOSITION_ACCUMULATION} "
            "legacy_sensor_used_for_spray_tcp=false",
            flush=True,
        )
        self._contract_log_emitted = True

    def _build_surface_cells(
        self,
        env,
        mesh_hash: str,
    ) -> tuple[GlobalSurfaceCellTable, np.ndarray]:
        if surface_metadata.surface_mode(env) == "plane":
            return build_plane_surface_cells_from_metadata(
                surface_metadata.get_surface_metadata(env),
                mesh_hash=mesh_hash,
                config=self.config,
            )
        extent_u, extent_v = surface_metadata.surface_extents(env)
        resolution = self.config.grid_resolution
        if self.config.cell_centered:
            step_u = extent_u / resolution
            step_v = extent_v / resolution
            axis_u = torch.linspace(
                -extent_u / 2 + step_u / 2,
                extent_u / 2 - step_u / 2,
                resolution,
                device=env.device,
            )
            axis_v = torch.linspace(
                -extent_v / 2 + step_v / 2,
                extent_v / 2 - step_v / 2,
                resolution,
                device=env.device,
            )
        else:
            step_u = extent_u / max(1, resolution - 1)
            step_v = extent_v / max(1, resolution - 1)
            axis_u = torch.linspace(
                -extent_u / 2,
                extent_u / 2,
                resolution,
                device=env.device,
            )
            axis_v = torch.linspace(
                -extent_v / 2,
                extent_v / 2,
                resolution,
                device=env.device,
            )
        grid_u, grid_v = torch.meshgrid(axis_u, axis_v, indexing="ij")
        points = surface_metadata.surface_point_from_uv(env, grid_u, grid_v)
        normals = surface_metadata.surface_normal_at(env, points)
        cell_count = resolution * resolution
        table = GlobalSurfaceCellTable(
            global_surface_cell_id=np.arange(cell_count, dtype=np.int64),
            position_base=points.reshape(-1, 3).detach().cpu().numpy(),
            normal_base=normals.reshape(-1, 3).detach().cpu().numpy(),
            area=np.full(cell_count, step_u * step_v, dtype=np.float64),
            source_geometry_hash=mesh_hash,
            mesh_hash=mesh_hash,
            subdivision_config_hash=self.config.subdivision_config_hash,
            coordinate_frame="robot_base",
            schema_version=1,
        )
        mapping = table.global_surface_cell_id.reshape(resolution, resolution)
        return table, mapping

    def _load_archived_surface_cells(
        self,
        region_task: RectangularRegionTaskSpec,
        mesh_hash: str,
    ) -> tuple[GlobalSurfaceCellTable, np.ndarray]:
        if region_task.grid_shape != (
            self.config.grid_resolution,
            self.config.grid_resolution,
        ):
            raise ValueError(
                "paint config resolution does not match loaded region grid: "
                f"{self.config.grid_resolution} vs {region_task.grid_shape}"
            )
        if region_task.part.manifest["mesh_hash"] != mesh_hash:
            raise ValueError("paint updater mesh hash does not match loaded part")
        if (
            region_task.part.manifest["subdivision_config_hash"]
            != self.config.subdivision_config_hash
        ):
            raise ValueError(
                "paint updater subdivision config does not match loaded part"
            )
        values = region_task.part.surface_cells
        table = GlobalSurfaceCellTable(
            global_surface_cell_id=values["global_cell_id"],
            position_base=values["cell_center"],
            normal_base=values["cell_normal"],
            area=values["cell_area"],
            source_geometry_hash=mesh_hash,
            mesh_hash=mesh_hash,
            subdivision_config_hash=region_task.part.manifest[
                "subdivision_config_hash"
            ],
            coordinate_frame=region_task.part.manifest["coordinate_frame"],
            schema_version=region_task.part.manifest[
                "surface_cell_schema_version"
            ],
        )
        mapping = np.asarray(
            region_task.region.grid["global_cell_id_grid"],
            dtype=np.int64,
        ).copy()
        return table, mapping

    @staticmethod
    def _mask_tensor(grid, name: str, device: str) -> torch.Tensor:
        return torch.as_tensor(
            np.asarray(grid[name], dtype=bool),
            dtype=torch.bool,
            device=device,
        )

    @staticmethod
    def _index_boundary_distance(resolution: int, device: str) -> torch.Tensor:
        coordinates = torch.arange(resolution, device=device, dtype=torch.float32)
        rows, cols = torch.meshgrid(coordinates, coordinates, indexing="ij")
        return torch.minimum(
            torch.minimum(rows, resolution - 1 - rows),
            torch.minimum(cols, resolution - 1 - cols),
        )
