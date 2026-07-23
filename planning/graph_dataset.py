from __future__ import annotations

import json
import math
from pathlib import Path

from planning.candidate_graph import CandidateGraph


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def candidate_graph_record(
    graph: CandidateGraph,
    *,
    exact_simulation_labels: dict[str, object] | None = None,
) -> dict[str, object]:
    graph.validate_complete()
    nodes = []
    for key, candidate in sorted(graph.nodes.items()):
        nodes.append(
            {
                "region_id": key.region_id,
                "candidate_id": key.candidate_id,
                "rollout_id": candidate.rollout_id,
                "entry_pose": candidate.entry_pose.tolist(),
                "exit_pose": candidate.exit_pose.tolist(),
                "scan_direction": candidate.selected_scan_direction.tolist(),
                "intrinsic_cost": candidate.intrinsic_cost,
                "generation_mode": candidate.generation_mode,
                "reverse_variant_of": None
                if candidate.reverse_variant_of is None
                else {
                    "region_id": candidate.reverse_variant_of.region_id,
                    "candidate_id": candidate.reverse_variant_of.candidate_id,
                },
                "metrics": candidate.metrics.__dict__,
                "metadata": candidate.metadata,
            }
        )
    route_edges = [
        {
            "source": [source.region_id, source.candidate_id],
            "target": [target.region_id, target.candidate_id],
            "cost": edge.cost,
            "connection_time": edge.connection_time,
            "joint_distance": edge.joint_distance,
            "min_clearance": _finite_or_none(edge.min_clearance),
            "spray_enabled": edge.spray_enabled,
        }
        for (source, target), edge in sorted(graph.route_edges.items())
    ]
    seam_edges = [
        {
            "candidate_a": [left.region_id, left.candidate_id],
            "candidate_b": [right.region_id, right.candidate_id],
            "boundary_id": edge.boundary_id,
            "cost": edge.cost,
            "underpaint": edge.underpaint,
            "overpaint": edge.overpaint,
        }
        for (left, right), edge in sorted(graph.seam_edges.items())
    ]
    return {
        "schema_version": 1,
        "nodes": nodes,
        "route_edges": route_edges,
        "seam_edges": seam_edges,
        "home_start": {
            f"{key.region_id}/{key.candidate_id}": edge.cost for key, edge in sorted(graph.start_edges.items())
        },
        "home_end": {
            f"{key.region_id}/{key.candidate_id}": edge.cost for key, edge in sorted(graph.end_edges.items())
        },
        "exact_simulation_labels": exact_simulation_labels or {},
    }


def save_candidate_graph_record(
    graph: CandidateGraph,
    path: str | Path,
    *,
    exact_simulation_labels: dict[str, object] | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            candidate_graph_record(graph, exact_simulation_labels=exact_simulation_labels),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return output
