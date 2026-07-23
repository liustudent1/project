from __future__ import annotations

import math

from planning.candidate_graph import CandidateGraph, GlobalPlan


def greedy_plan(graph: CandidateGraph) -> GlobalPlan:
    graph.validate_complete()
    selected = []
    unvisited = set(graph.regions)
    node_cost = transition_cost = seam_cost = start_cost = 0.0

    while unvisited:
        best = None
        for region in sorted(unvisited):
            for key in graph.candidates_for_region(region):
                candidate = graph.nodes[key]
                route = graph.start_edges[key].cost if not selected else graph.route_cost(selected[-1], key)
                if not math.isfinite(route):
                    continue
                seams = sum(graph.seam_cost(previous, key) for previous in selected)
                incremental = candidate.intrinsic_cost + route + seams
                choice = (incremental, key, route, seams)
                if best is None or choice[:2] < best[:2]:
                    best = choice
        if best is None:
            raise RuntimeError("greedy planner found no feasible expansion")
        _, key, route, seams = best
        selected.append(key)
        unvisited.remove(key.region_id)
        node_cost += graph.nodes[key].intrinsic_cost
        seam_cost += seams
        if len(selected) == 1:
            start_cost = route
        else:
            transition_cost += route

    end_cost = graph.end_edges[selected[-1]].cost
    return GlobalPlan(tuple(selected), node_cost, transition_cost, seam_cost, start_cost, end_cost, "greedy")
