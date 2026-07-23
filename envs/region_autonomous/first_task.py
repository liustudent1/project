from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from envs.gantry_kinematics import JOINT_LIMITS
from envs.project_paths import PROJECT_ROOT, REGION_ARCHIVE_ROOT
from planning.archive_schema import file_hash
from planning.region_task_archive import EpisodeRegionTask, RegionTaskLoader


DEFAULT_REGION_ARCHIVE_ROOT = REGION_ARCHIVE_ROOT
DEFAULT_PART_ID = "plane_fixture_001"
DEFAULT_REGION_ID = "region_001"


class RectangularRegionTaskSpec:
    """Loader-backed view of the first rectangular autonomous region task.

    The class name remains for compatibility with CPU smoke/action-adapter code;
    geometry, masks, entry/exit poses, and process thresholds come exclusively
    from the region archive.
    """

    home_id = "home_zero_candidate"
    home_status = "provisional"
    home_joints = (0.0, 0.0, 0.0, 0.0, 0.0)

    def __init__(
        self,
        archive_root: str | Path = DEFAULT_REGION_ARCHIVE_ROOT,
        part_id: str = DEFAULT_PART_ID,
        region_id: str = DEFAULT_REGION_ID,
        *,
        require_isaac_compatible: bool = True,
    ) -> None:
        self.archive_root = Path(archive_root)
        self.part_id = str(part_id)
        self.region_id = str(region_id)
        loader = RegionTaskLoader(self.archive_root)
        self.episode_task: EpisodeRegionTask = loader.build_episode_task(
            self.part_id,
            self.region_id,
        )
        self.part = self.episode_task.part
        self.region = self.episode_task.region
        if require_isaac_compatible and self.part.manifest.get("isaac_compatible") is not True:
            raise ValueError(
                f"region part {self.part_id!r} is not marked isaac_compatible=true"
            )
        self.region_archive_hash = file_hash(
            self.region.directory / "region_manifest.json"
        )
        self._frame = {
            name: tuple(float(value) for value in self.region.manifest["region_frame"][name])
            for name in ("origin", "u", "v", "n")
        }
        self._entries = list(self.region.entry_exit["entries"])
        self._exits = list(self.region.entry_exit["exits"])
        if len(self._entries) != 1 or len(self._exits) != 2:
            raise ValueError("the first autonomous task requires one entry and two exits")
        self.task_conditions = dict(self.region.manifest["task_conditions"])

    @property
    def surface_center(self) -> tuple[float, float, float]:
        return self._frame["origin"]

    @property
    def surface_u(self) -> tuple[float, float, float]:
        return self._frame["u"]

    @property
    def surface_v(self) -> tuple[float, float, float]:
        return self._frame["v"]

    @property
    def surface_normal(self) -> tuple[float, float, float]:
        return self._frame["n"]

    @property
    def grid_shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.region.manifest["grid_shape"])

    @property
    def grid_spacing_u(self) -> float:
        return float(self.region.manifest["grid_spacing_u"])

    @property
    def grid_spacing_v(self) -> float:
        return float(self.region.manifest["grid_spacing_v"])

    @property
    def half_extent_u(self) -> float:
        return 0.5 * self.grid_shape[0] * self.grid_spacing_u

    @property
    def half_extent_v(self) -> float:
        return 0.5 * self.grid_shape[1] * self.grid_spacing_v

    @property
    def standoff_m(self) -> float:
        tcp = np.asarray(self._entries[0]["spray_tcp_position"], dtype=np.float64)
        center = np.asarray(self.surface_center, dtype=np.float64)
        normal = np.asarray(self.surface_normal, dtype=np.float64)
        return float(np.dot(center - tcp, normal))

    @property
    def safe_entry_surface(self) -> torch.Tensor:
        tcp = torch.tensor(self._entries[0]["spray_tcp_position"], dtype=torch.float32)
        normal = torch.tensor(self.surface_normal, dtype=torch.float32)
        return tcp + self.standoff_m * normal

    @property
    def allowed_exit_surfaces(self) -> torch.Tensor:
        tcp = self.exit_tcp_positions()
        normal = torch.tensor(self.surface_normal, dtype=torch.float32)
        return tcp + self.standoff_m * normal

    def spray_tcp_from_surface(self, surface_points: torch.Tensor) -> torch.Tensor:
        normal = torch.tensor(
            self.surface_normal,
            dtype=surface_points.dtype,
            device=surface_points.device,
        )
        return surface_points - self.standoff_m * normal

    def nozzle_from_surface(self, surface_points: torch.Tensor) -> torch.Tensor:
        return self.spray_tcp_from_surface(surface_points)

    def entry_joints(self) -> torch.Tensor:
        return torch.tensor(
            self._entries[0]["absolute_joint_state"],
            dtype=torch.float32,
        )

    def exit_joints(self) -> torch.Tensor:
        return torch.tensor(
            [item["absolute_joint_state"] for item in self._exits],
            dtype=torch.float32,
        )

    def exit_tcp_positions(self) -> torch.Tensor:
        return torch.tensor(
            [item["spray_tcp_position"] for item in self._exits],
            dtype=torch.float32,
        )

    @property
    def entry_id(self) -> str:
        return str(self._entries[0]["entry_id"])

    @property
    def exit_ids(self) -> tuple[str, str]:
        return tuple(str(item["exit_id"]) for item in self._exits)

    @property
    def scan_direction(self) -> tuple[float, float]:
        values = self._entries[0].get("scan_direction_local", (1.0, 0.0))
        return tuple(float(value) for value in values)

    @property
    def exit_position_tolerances(self) -> torch.Tensor:
        return torch.tensor(
            [item["position_tolerance_m"] for item in self._exits],
            dtype=torch.float32,
        )

    @property
    def exit_direction_tolerance_deg(self) -> float:
        return min(float(item["direction_tolerance_deg"]) for item in self._exits)

    def surface_metadata(self) -> dict[str, object]:
        return {
            "surface_center": list(self.surface_center),
            "surface_normal": list(self.surface_normal),
            "tangent_u": list(self.surface_u),
            "tangent_v": list(self.surface_v),
            "extent_u": 2.0 * self.half_extent_u,
            "extent_v": 2.0 * self.half_extent_v,
            "surface_mode": self.region.manifest["base_type"],
            "board_x": self.surface_center[0],
            "board_y": 2.0,
            "board_z": self.surface_center[2],
            "board_surface_y": self.surface_center[1],
            "board_w": 2.0 * self.half_extent_u,
            "board_h": 2.0 * self.half_extent_v,
        }

    @property
    def joint_lower(self) -> torch.Tensor:
        return torch.tensor(
            [JOINT_LIMITS[name][0] for name in JOINT_LIMITS],
            dtype=torch.float32,
        )

    @property
    def joint_upper(self) -> torch.Tensor:
        return torch.tensor(
            [JOINT_LIMITS[name][1] for name in JOINT_LIMITS],
            dtype=torch.float32,
        )
