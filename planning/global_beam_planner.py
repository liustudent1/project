from __future__ import annotations

import math
from dataclasses import dataclass

from planning.candidate_graph import CandidateGraph, GlobalPlan
from planning.trajectory_candidate import CandidateKey


@dataclass(frozen=True)
class BeamState:
    route: tuple[CandidateKey, ...]
    visited: frozenset[str]
    node_cost: float
    transition_cost: float
    seam_cost: float
    start_cost: float
    heuristic: float

    @property
    def path_cost(self) -> float:
        return self.node_cost + self.transition_cost + self.seam_cost + self.start_cost

    @property
    def score(self) -> float:
        return self.path_cost + self.heuristic


def _lower_bound(graph: CandidateGraph, state: BeamState) -> float:
    remaining = [region for region in graph.regions if region not in state.visited]
    if not remaining:
        return graph.end_edges[state.route[-1]].cost if state.route else 0.0
    node_bound = sum(min(graph.nodes[key].intrinsic_cost for key in graph.candidates_for_region(region)) for region in remaining)
    seam_bound = 0.0
    for region in remaining:
        for other in graph.regions:
            if other <= region:
                continue
            if other in remaining:
                costs = [
                    graph.seam_cost(a, b)
                    for a in graph.candidates_for_region(region)
                    for b in graph.candidates_for_region(other)
                    if tuple(sorted((a, b))) in graph.seam_edges
                ]
                if costs:
                    seam_bound += min(costs)
            elif state.route:
                selected = [key for key in state.route if key.region_id == other]
                if selected:
                    costs = [
                        graph.seam_cost(selected[0], b)
                        for b in graph.candidates_for_region(region)
                        if tuple(sorted((selected[0], b))) in graph.seam_edges
                    ]
                    if costs:
                        seam_bound += min(costs)
    if state.route:
        connection = min(
            graph.route_cost(state.route[-1], key)
            for region in remaining
            for key in graph.candidates_for_region(region)
        )
    else:
        connection = min(graph.start_edges[key].cost for key in graph.nodes)
    return_bound = min(graph.end_edges[key].cost for region in remaining for key in graph.candidates_for_region(region))
    route_bound = 0.0 if not math.isfinite(connection) else connection
    return node_bound + seam_bound + route_bound + return_bound


def beam_plan(graph: CandidateGraph, width: int = 32) -> GlobalPlan:
    if width < 1:
        raise ValueError("beam width must be positive")
    graph.validate_complete()
    initial = BeamState((), frozenset(), 0.0, 0.0, 0.0, 0.0, 0.0)
    beam = [initial]
    for _ in graph.regions:
        expanded = []
        for state in beam:
            for region in graph.regions:
                if region in state.visited:
                    continue
                for key in graph.candidates_for_region(region):
                    if state.route:
                        route_cost = graph.route_cost(state.route[-1], key)
                        start_cost = state.start_cost
                    else:
                        route_cost = 0.0
                        start_cost = graph.start_edges[key].cost
                    if not math.isfinite(route_cost):
                        continue
                    seam_added = sum(graph.seam_cost(previous, key) for previous in state.route)
                    candidate_state = BeamState(
                        route=state.route + (key,),
                        visited=state.visited | {region},
                        node_cost=state.node_cost + graph.nodes[key].intrinsic_cost,
                        transition_cost=state.transition_cost + route_cost,
                        seam_cost=state.seam_cost + seam_added,
                        start_cost=start_cost,
                        heuristic=0.0,
                    )
                    candidate_state = BeamState(**{**candidate_state.__dict__, "heuristic": _lower_bound(graph, candidate_state)})
                    expanded.append(candidate_state)
        if not expanded:
            raise RuntimeError("beam planner found no feasible expansion")
        dominated: dict[tuple[frozenset[str], CandidateKey, tuple[CandidateKey, ...]], BeamState] = {}
        for state in expanded:
            frontier = tuple(
                key for key in state.route
                if any(tuple(sorted((key, other))) in graph.seam_edges for other in graph.nodes if other.region_id not in state.visited)
            )
            signature = (state.visited, state.route[-1], frontier)
            previous = dominated.get(signature)
            if previous is None or state.path_cost < previous.path_cost:
                dominated[signature] = state
        beam = sorted(dominated.values(), key=lambda item: (item.score, item.route))[:width]

    best = min(beam, key=lambda state: state.path_cost + graph.end_edges[state.route[-1]].cost)
    return GlobalPlan(
        best.route,
        best.node_cost,
        best.transition_cost,
        best.seam_cost,
        best.start_cost,
        graph.end_edges[best.route[-1]].cost,
        f"beam-{width}",
    )
