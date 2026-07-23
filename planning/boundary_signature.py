from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from planning.region_schema import BoundaryType


@dataclass(frozen=True)
class BoundaryThicknessSignature:
    boundary_id: str
    boundary_type: BoundaryType
    region_id: str
    neighbor_region_id: str | None
    global_cell_ids: np.ndarray
    arc_s: np.ndarray
    inward_offsets: np.ndarray
    delta_thickness: np.ndarray
    target_thickness: np.ndarray
    h_min: np.ndarray
    h_max: np.ndarray
    valid_mask: np.ndarray

    def __post_init__(self) -> None:
        arrays = [
            self.global_cell_ids,
            self.arc_s,
            self.inward_offsets,
            self.delta_thickness,
            self.target_thickness,
            self.h_min,
            self.h_max,
            self.valid_mask,
        ]
        lengths = {len(np.asarray(value)) for value in arrays}
        if len(lengths) != 1:
            raise ValueError(f"boundary signature arrays disagree: {lengths}")


@dataclass(frozen=True)
class SeamMetrics:
    cell_count: int
    mean: float
    variance: float
    underpaint_fraction: float
    overpaint_fraction: float
    integrated_underpaint: float
    integrated_overpaint: float
    cost: float


def signature_from_global_grid(
    *,
    boundary_id: str,
    boundary_type: BoundaryType,
    region_id: str,
    neighbor_region_id: str | None,
    cell_ids: np.ndarray,
    thickness_delta: np.ndarray,
    target: float = 1.0,
    h_min: float = 0.8,
    h_max: float = 1.25,
) -> BoundaryThicknessSignature:
    ids = np.asarray(cell_ids, dtype=np.int64).reshape(-1)
    delta = np.asarray(thickness_delta, dtype=np.float64).reshape(-1)[ids]
    n = len(ids)
    return BoundaryThicknessSignature(
        boundary_id=boundary_id,
        boundary_type=boundary_type,
        region_id=region_id,
        neighbor_region_id=neighbor_region_id,
        global_cell_ids=ids,
        arc_s=np.linspace(0.0, 1.0, n, dtype=np.float64),
        inward_offsets=np.zeros(n, dtype=np.float64),
        delta_thickness=delta,
        target_thickness=np.full(n, target, dtype=np.float64),
        h_min=np.full(n, h_min, dtype=np.float64),
        h_max=np.full(n, h_max, dtype=np.float64),
        valid_mask=np.ones(n, dtype=bool),
    )


def combine_adjacent_signatures(
    left: BoundaryThicknessSignature,
    right: BoundaryThicknessSignature,
    *,
    base_thickness: np.ndarray | None = None,
    cell_area: float = 1.0,
    underpaint_weight: float = 1.0,
    overpaint_weight: float = 2.0,
    variance_weight: float = 0.1,
) -> SeamMetrics:
    left_by_id = {int(cell): i for i, cell in enumerate(left.global_cell_ids)}
    right_by_id = {int(cell): i for i, cell in enumerate(right.global_cell_ids)}
    shared = sorted(set(left_by_id).intersection(right_by_id))
    if not shared:
        raise ValueError(f"signatures {left.boundary_id} and {right.boundary_id} share no cells")
    values = []
    mins = []
    maxs = []
    for cell in shared:
        li = left_by_id[cell]
        ri = right_by_id[cell]
        if not bool(left.valid_mask[li]) or not bool(right.valid_mask[ri]):
            continue
        base = 0.0 if base_thickness is None else float(np.asarray(base_thickness).reshape(-1)[cell])
        values.append(base + float(left.delta_thickness[li]) + float(right.delta_thickness[ri]))
        mins.append(max(float(left.h_min[li]), float(right.h_min[ri])))
        maxs.append(min(float(left.h_max[li]), float(right.h_max[ri])))
    film = np.asarray(values, dtype=np.float64)
    if film.size == 0:
        raise ValueError("all shared signature cells are invalid")
    lower = np.asarray(mins)
    upper = np.asarray(maxs)
    under = np.maximum(lower - film, 0.0)
    over = np.maximum(film - upper, 0.0)
    integrated_under = float(under.sum() * cell_area)
    integrated_over = float(over.sum() * cell_area)
    variance = float(np.var(film))
    cost = underpaint_weight * integrated_under + overpaint_weight * integrated_over + variance_weight * variance
    return SeamMetrics(
        cell_count=int(film.size),
        mean=float(np.mean(film)),
        variance=variance,
        underpaint_fraction=float(np.mean(film < lower)),
        overpaint_fraction=float(np.mean(film > upper)),
        integrated_underpaint=integrated_under,
        integrated_overpaint=integrated_over,
        cost=float(cost),
    )
