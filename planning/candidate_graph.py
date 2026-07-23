from __future__ import annotations

from dataclasses import dataclass, field

from planning.trajectory_candidate import CandidateKey, TrajectoryCandidate


@dataclass(frozen=True)
class RouteTransition:
    source: CandidateKey
    target: CandidateKey
    cost: float
    connection_time: float = 0.0
    joint_distance: float = 0.0
    min_clearance: float = float("inf")
    spray_enabled: bool = False

    def __post_init__(self) -> None:
        if self.source.region_id == self.target.region_id:
            raise ValueError("route transitions must connect different regions")
        if self.spray_enabled:
            raise ValueError("ordinary region transitions must keep the spray gun off")


@dataclass(frozen=True)
class SeamCompatibility:
    candidate_a: CandidateKey
    candidate_b: CandidateKey
    boundary_id: str
    cost: float
    underpaint: float = 0.0
    overpaint: float = 0.0

    @property
    def key(self) -> tuple[CandidateKey, CandidateKey]:
        return tuple(sorted((self.candidate_a, self.candidate_b)))


@dataclass(frozen=True)
class HomeTransition:
    candidate: CandidateKey
    cost: float
    connection_time: float = 0.0
    min_clearance: float = float("inf")
    spray_enabled: bool = False

    def __post_init__(self) -> None:
        if self.spray_enabled:
            raise ValueError("Home connections must keep the spray gun off")


@dataclass(frozen=True)
class GlobalPlan:
    route: tuple[CandidateKey, ...]
    node_cost: float
    transition_cost: float
    seam_cost: float
    start_cost: float
    end_cost: float
    solver: str

    @property
    def total_cost(self) -> float:
        return self.node_cost + self.transition_cost + self.seam_cost + self.start_cost + self.end_cost


@dataclass
class CandidateGraph:
    nodes: dict[CandidateKey, TrajectoryCandidate] = field(default_factory=dict)
    route_edges: dict[tuple[CandidateKey, CandidateKey], RouteTransition] = field(default_factory=dict)
    seam_edges: dict[tuple[CandidateKey, CandidateKey], SeamCompatibility] = field(default_factory=dict)
    start_edges: dict[CandidateKey, HomeTransition] = field(default_factory=dict)
    end_edges: dict[CandidateKey, HomeTransition] = field(default_factory=dict)

    def add_candidate(self, candidate: TrajectoryCandidate) -> None:
        if candidate.key in self.nodes:
            raise ValueError(f"duplicate candidate: {candidate.key}")
        self.nodes[candidate.key] = candidate

    def add_route_edge(self, edge: RouteTransition) -> None:
        if edge.source not in self.nodes or edge.target not in self.nodes:
            raise KeyError("route edge endpoints must exist")
        self.route_edges[(edge.source, edge.target)] = edge

    def add_seam_edge(self, edge: SeamCompatibility) -> None:
        if edge.candidate_a not in self.nodes or edge.candidate_b not in self.nodes:
            raise KeyError("seam edge endpoints must exist")
        if edge.candidate_a.region_id == edge.candidate_b.region_id:
            raise ValueError("seam edges must connect adjacent regions")
        self.seam_edges[edge.key] = edge

    def add_home_start(self, edge: HomeTransition) -> None:
        if edge.candidate not in self.nodes:
            raise KeyError(edge.candidate)
        self.start_edges[edge.candidate] = edge

    def add_home_end(self, edge: HomeTransition) -> None:
        if edge.candidate not in self.nodes:
            raise KeyError(edge.candidate)
        self.end_edges[edge.candidate] = edge

    @property
    def regions(self) -> tuple[str, ...]:
        return tuple(sorted({key.region_id for key in self.nodes}))

    def candidates_for_region(self, region_id: str) -> tuple[CandidateKey, ...]:
        return tuple(sorted(key for key in self.nodes if key.region_id == region_id))

    def route_cost(self, source: CandidateKey, target: CandidateKey) -> float:
        edge = self.route_edges.get((source, target))
        return float("inf") if edge is None else edge.cost

    def seam_cost(self, left: CandidateKey, right: CandidateKey) -> float:
        edge = self.seam_edges.get(tuple(sorted((left, right))))
        return 0.0 if edge is None else edge.cost

    def validate_complete(self) -> None:
        for region in self.regions:
            if not self.candidates_for_region(region):
                raise ValueError(f"region {region} has no candidates")
        for key in self.nodes:
            if key not in self.start_edges or key not in self.end_edges:
                raise ValueError(f"candidate {key} lacks a fixed-Home connection")
