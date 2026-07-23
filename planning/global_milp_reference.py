from __future__ import annotations

import numpy as np

from planning.candidate_graph import CandidateGraph, GlobalPlan


def solve_milp_reference(graph: CandidateGraph, time_limit_s: float = 30.0) -> GlobalPlan:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    graph.validate_complete()
    keys = tuple(sorted(graph.nodes))
    key_index = {key: i for i, key in enumerate(keys)}
    route_items = tuple(sorted(graph.route_edges.items()))
    seam_items = tuple(sorted(graph.seam_edges.items()))
    regions = graph.regions
    region_index = {region: i for i, region in enumerate(regions)}

    n_x = len(keys)
    n_y = len(route_items)
    n_s = len(keys)
    n_e = len(keys)
    n_z = len(seam_items)
    n_u = len(regions)
    off_y = n_x
    off_s = off_y + n_y
    off_e = off_s + n_s
    off_z = off_e + n_e
    off_u = off_z + n_z
    n_var = off_u + n_u

    objective = np.zeros(n_var, dtype=np.float64)
    objective[:n_x] = [graph.nodes[key].intrinsic_cost for key in keys]
    objective[off_y:off_s] = [edge.cost for _, edge in route_items]
    objective[off_s:off_e] = [graph.start_edges[key].cost for key in keys]
    objective[off_e:off_z] = [graph.end_edges[key].cost for key in keys]
    objective[off_z:off_u] = [edge.cost for _, edge in seam_items]

    rows: list[dict[int, float]] = []
    lower: list[float] = []
    upper: list[float] = []

    def add(coefficients: dict[int, float], lb: float, ub: float) -> None:
        rows.append(coefficients)
        lower.append(lb)
        upper.append(ub)

    for region in regions:
        add({key_index[key]: 1.0 for key in keys if key.region_id == region}, 1.0, 1.0)

    incoming: dict[object, list[int]] = {key: [] for key in keys}
    outgoing: dict[object, list[int]] = {key: [] for key in keys}
    for arc_index, ((source, target), _) in enumerate(route_items):
        outgoing[source].append(arc_index)
        incoming[target].append(arc_index)
    for key in keys:
        i = key_index[key]
        incoming_flow = {i: -1.0, off_s + i: 1.0}
        incoming_flow.update({off_y + arc: 1.0 for arc in incoming[key]})
        add(incoming_flow, 0.0, 0.0)
        outgoing_flow = {i: -1.0, off_e + i: 1.0}
        outgoing_flow.update({off_y + arc: 1.0 for arc in outgoing[key]})
        add(outgoing_flow, 0.0, 0.0)
    add({off_s + i: 1.0 for i in range(n_s)}, 1.0, 1.0)
    add({off_e + i: 1.0 for i in range(n_e)}, 1.0, 1.0)

    for seam_index, ((left, right), _) in enumerate(seam_items):
        z = off_z + seam_index
        xl = key_index[left]
        xr = key_index[right]
        add({z: 1.0, xl: -1.0}, -np.inf, 0.0)
        add({z: 1.0, xr: -1.0}, -np.inf, 0.0)
        add({z: -1.0, xl: 1.0, xr: 1.0}, -np.inf, 1.0)

    region_count = len(regions)
    for arc_index, ((source, target), _) in enumerate(route_items):
        ui = off_u + region_index[source.region_id]
        uj = off_u + region_index[target.region_id]
        add({ui: 1.0, uj: -1.0, off_y + arc_index: float(region_count)}, -np.inf, region_count - 1.0)

    matrix = lil_matrix((len(rows), n_var), dtype=np.float64)
    for row_index, coefficients in enumerate(rows):
        for column, value in coefficients.items():
            matrix[row_index, column] = value
    integrality = np.ones(n_var, dtype=np.int32)
    lb = np.zeros(n_var, dtype=np.float64)
    ub = np.ones(n_var, dtype=np.float64)
    ub[off_u:] = max(0, region_count - 1)
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(matrix.tocsr(), np.asarray(lower), np.asarray(upper)),
        options={"time_limit": float(time_limit_s)},
    )
    if result.x is None:
        raise RuntimeError(f"MILP failed: status={result.status} message={result.message}")

    selected = {keys[i] for i in range(n_x) if result.x[i] > 0.5}
    start = next(keys[i] for i in range(n_s) if result.x[off_s + i] > 0.5)
    next_key = {}
    for arc_index, ((source, target), _) in enumerate(route_items):
        if result.x[off_y + arc_index] > 0.5:
            next_key[source] = target
    route = [start]
    while route[-1] in next_key:
        route.append(next_key[route[-1]])
    if set(route) != selected:
        raise RuntimeError("MILP returned a disconnected candidate route")

    node_cost = sum(graph.nodes[key].intrinsic_cost for key in route)
    transition_cost = sum(graph.route_cost(a, b) for a, b in zip(route, route[1:]))
    seam_cost = sum(edge.cost for (a, b), edge in graph.seam_edges.items() if a in selected and b in selected)
    return GlobalPlan(
        tuple(route),
        node_cost,
        transition_cost,
        seam_cost,
        graph.start_edges[route[0]].cost,
        graph.end_edges[route[-1]].cost,
        "scipy-milp",
    )
