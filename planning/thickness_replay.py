from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from planning.trajectory_candidate import TrajectoryCandidate


@dataclass(frozen=True)
class FilmThresholds:
    target: float = 1.0
    h_min: float = 0.8
    h_max: float = 1.25
    forbidden_cell_threshold: float = 0.01

    def __post_init__(self) -> None:
        if not 0.0 < self.h_min <= self.target <= self.h_max:
            raise ValueError("film thresholds must satisfy 0 < h_min <= target <= h_max")
        if self.forbidden_cell_threshold < 0.0:
            raise ValueError("forbidden_cell_threshold must be non-negative")


@dataclass(frozen=True)
class EvaluationMasks:
    target: np.ndarray
    forbidden: np.ndarray
    core: np.ndarray
    bands: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shape = np.asarray(self.target).shape
        masks = [self.forbidden, self.core, *self.bands.values()]
        if any(np.asarray(mask).shape != shape for mask in masks):
            raise ValueError("all evaluation masks must share one grid shape")
        if np.any(np.asarray(self.target, dtype=bool) & np.asarray(self.forbidden, dtype=bool)):
            raise ValueError("target and forbidden masks must not overlap")


@dataclass(frozen=True)
class BandMetrics:
    cell_count: int
    coverage: float
    underpaint_fraction: float
    overpaint_fraction: float
    mean: float
    variance: float
    integrated_underpaint: float
    integrated_overpaint: float


@dataclass(frozen=True)
class ResidualComponent:
    component_id: int
    cell_indices: tuple[int, ...]
    area_cells: int
    integrated_deficit: float
    touches_bands: tuple[str, ...]


@dataclass(frozen=True)
class ThicknessReplayResult:
    thickness: np.ndarray
    global_metrics: BandMetrics
    forbidden_affected_area_ratio: float
    forbidden_deposition_ratio: float
    band_metrics: dict[str, BandMetrics]
    residual_components: tuple[ResidualComponent, ...]


def evaluate_band(film: np.ndarray, mask: np.ndarray, thresholds: FilmThresholds) -> BandMetrics:
    values = np.asarray(film, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    if values.size == 0:
        return BandMetrics(0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    under = np.maximum(thresholds.h_min - values, 0.0)
    over = np.maximum(values - thresholds.h_max, 0.0)
    return BandMetrics(
        cell_count=int(values.size),
        coverage=float(np.mean(values >= thresholds.h_min)),
        underpaint_fraction=float(np.mean(values < thresholds.h_min)),
        overpaint_fraction=float(np.mean(values > thresholds.h_max)),
        mean=float(np.mean(values)),
        variance=float(np.var(values)),
        integrated_underpaint=float(under.sum()),
        integrated_overpaint=float(over.sum()),
    )


def extract_residual_components(
    film: np.ndarray,
    masks: EvaluationMasks,
    thresholds: FilmThresholds,
    *,
    min_area_cells: int = 1,
    min_integrated_deficit: float = 0.0,
) -> tuple[ResidualComponent, ...]:
    film = np.asarray(film, dtype=np.float64)
    residual = np.asarray(masks.target, dtype=bool) & (film < thresholds.h_min)
    height, width = residual.shape
    seen = np.zeros_like(residual, dtype=bool)
    components = []
    component_id = 0
    for row in range(height):
        for col in range(width):
            if not residual[row, col] or seen[row, col]:
                continue
            queue = deque([(row, col)])
            seen[row, col] = True
            cells = []
            while queue:
                r, c = queue.popleft()
                cells.append(r * width + c)
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < height and 0 <= nc < width and residual[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        queue.append((nr, nc))
            deficit = float(sum(thresholds.h_min - film.flat[index] for index in cells))
            if len(cells) < min_area_cells or deficit < min_integrated_deficit:
                continue
            cell_set = np.zeros_like(residual, dtype=bool)
            cell_set.flat[cells] = True
            touches = tuple(sorted(name for name, band in masks.bands.items() if np.any(cell_set & band)))
            components.append(
                ResidualComponent(component_id, tuple(sorted(cells)), len(cells), deficit, touches)
            )
            component_id += 1
    return tuple(components)


def replay_global_thickness(
    candidates: list[TrajectoryCandidate] | tuple[TrajectoryCandidate, ...],
    base_thickness: np.ndarray,
    masks: EvaluationMasks,
    thresholds: FilmThresholds = FilmThresholds(),
    *,
    min_residual_area_cells: int = 1,
    min_residual_deficit: float = 0.0,
) -> ThicknessReplayResult:
    film = np.asarray(base_thickness, dtype=np.float64).copy()
    for candidate in candidates:
        if candidate.thickness_delta.shape != film.shape:
            raise ValueError(f"candidate {candidate.key} thickness grid shape mismatch")
        film += candidate.thickness_delta
    target_metrics = evaluate_band(film, masks.target, thresholds)
    band_metrics = {name: evaluate_band(film, mask, thresholds) for name, mask in masks.bands.items()}
    forbidden_mask = np.asarray(masks.forbidden, dtype=bool)
    target_mask = np.asarray(masks.target, dtype=bool)
    forbidden_values = film[forbidden_mask]
    forbidden_affected_area_ratio = (
        float(np.mean(forbidden_values >= thresholds.forbidden_cell_threshold))
        if forbidden_values.size
        else 0.0
    )
    forbidden_deposition_ratio = float(forbidden_values.sum()) / max(
        float(film[target_mask].sum()), 1.0e-8
    )
    residual = extract_residual_components(
        film,
        masks,
        thresholds,
        min_area_cells=min_residual_area_cells,
        min_integrated_deficit=min_residual_deficit,
    )
    return ThicknessReplayResult(
        film,
        target_metrics,
        forbidden_affected_area_ratio,
        forbidden_deposition_ratio,
        band_metrics,
        residual,
    )
