from __future__ import annotations

from dataclasses import dataclass, field

from planning.region_schema import BoundaryType, RegionTask


@dataclass(frozen=True)
class RegionGraphEdge:
    region_a: str
    region_b: str
    boundary_id: str
    boundary_type: BoundaryType
    shared_boundary_length: float
    normal_difference: float = 0.0
    curvature_difference: float = 0.0
    merge_feasibility: float = 0.0
    process_compatibility: float = 1.0
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str]:
        return tuple(sorted((self.region_a, self.region_b)))


@dataclass
class RegionGraph:
    nodes: dict[str, RegionTask] = field(default_factory=dict)
    edges: dict[tuple[str, str], RegionGraphEdge] = field(default_factory=dict)

    def add_region(self, task: RegionTask) -> None:
        if task.region_id in self.nodes:
            raise ValueError(f"duplicate region: {task.region_id}")
        self.nodes[task.region_id] = task

    def add_edge(self, edge: RegionGraphEdge) -> None:
        if edge.region_a == edge.region_b:
            raise ValueError("region graph self-edges are not allowed")
        if edge.region_a not in self.nodes or edge.region_b not in self.nodes:
            raise KeyError("both regions must exist before adding an edge")
        self.edges[edge.key] = edge

    def neighbors(self, region_id: str) -> tuple[str, ...]:
        result = []
        for a, b in self.edges:
            if a == region_id:
                result.append(b)
            elif b == region_id:
                result.append(a)
        return tuple(sorted(result))
