from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from planning.thickness_replay import ResidualComponent, ThicknessReplayResult


@dataclass(frozen=True)
class ResidualRepairTask:
    repair_id: str
    source_component_id: int
    residual_mask: np.ndarray
    current_thickness: np.ndarray
    forbidden_thickening_mask: np.ndarray
    touches_bands: tuple[str, ...]
    insertion_after_region: str | None = None


def build_residual_repair_tasks(
    replay: ThicknessReplayResult,
    *,
    h_max: float,
    thickening_margin: float = 0.05,
) -> tuple[ResidualRepairTask, ...]:
    tasks = []
    shape = replay.thickness.shape
    forbidden = replay.thickness >= (h_max - thickening_margin)
    for component in replay.residual_components:
        mask = np.zeros(shape, dtype=bool)
        mask.flat[list(component.cell_indices)] = True
        tasks.append(
            ResidualRepairTask(
                repair_id=f"repair_{component.component_id:03d}",
                source_component_id=component.component_id,
                residual_mask=mask,
                current_thickness=replay.thickness.copy(),
                forbidden_thickening_mask=forbidden.copy(),
                touches_bands=component.touches_bands,
            )
        )
    return tuple(tasks)


def choose_minimum_insertion_index(
    connection_costs: list[tuple[float, float]],
    direct_costs: list[float],
) -> int:
    """Return the route gap with minimum repair insertion penalty.

    connection_costs[i] contains route[i]->repair and repair->route[i+1].
    direct_costs[i] contains the original route[i]->route[i+1] cost.
    """
    if len(connection_costs) != len(direct_costs) or not connection_costs:
        raise ValueError("repair insertion costs must describe at least one route gap")
    penalties = [before + after - direct for (before, after), direct in zip(connection_costs, direct_costs)]
    return int(np.argmin(penalties))
