from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GeometryType(str, Enum):
    PLANE = "plane"
    SMOOTH_SURFACE = "smooth_surface"
    HIGH_CURVATURE_SURFACE = "high_curvature_surface"


class BoundaryType(str, Enum):
    OUTER = "outer_boundary"
    HOLE = "hole_boundary"
    FOLD = "fold"
    ARTIFICIAL_SEAM = "artificial_seam"


@dataclass(frozen=True)
class LocalFrame:
    origin: tuple[float, float, float]
    u: tuple[float, float, float]
    v: tuple[float, float, float]
    n: tuple[float, float, float]


@dataclass(frozen=True)
class BoundaryDescriptor:
    boundary_id: str
    boundary_type: BoundaryType
    region_id: str
    neighbor_region_id: str | None = None
    cell_indices: tuple[int, ...] = ()
    length: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReachabilityStats:
    position_reachability: float = 1.0
    orientation_reachability: float = 1.0
    continuous_ik_success_rate: float = 1.0
    joint_limit_margin: float = 1.0
    collision_risk: float = 0.0
    sprayability_score: float = 1.0


@dataclass(frozen=True)
class RegionAtom:
    atom_id: str
    geometry_type: GeometryType
    point_indices: tuple[int, ...]
    frame: LocalFrame
    modifiers: frozenset[str] = frozenset()
    area: float = 0.0
    mean_normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
    mean_curvature: tuple[float, float] = (0.0, 0.0)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RegionTask:
    region_id: str
    geometry_type: GeometryType
    atom_ids: tuple[str, ...]
    frame: LocalFrame
    target_cell_indices: tuple[int, ...]
    forbidden_cell_indices: tuple[int, ...] = ()
    boundaries: tuple[BoundaryDescriptor, ...] = ()
    reachability: ReachabilityStats = ReachabilityStats()
    modifiers: frozenset[str] = frozenset()
    grid_shape: tuple[int, int] = (0, 0)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        overlap = set(self.target_cell_indices).intersection(self.forbidden_cell_indices)
        if overlap:
            raise ValueError(f"target and forbidden cells overlap in {self.region_id}: {sorted(overlap)[:5]}")
