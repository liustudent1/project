"""Validate a conceptual curvature partition against an existing safe course.

This diagnostic never edits the course. It maps course surface points into the
partition manifest's local frame, compares separator labels with per-waypoint
curvature, and reports whether region-aware parameter scheduling is safe to
introduce without changing trajectory geometry or spray masks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLOCKS_DIR = PROJECT_ROOT / "data" / "blocks"


def parse_args():
    parser = argparse.ArgumentParser(description="Validate curvature partition/course alignment.")
    parser.add_argument("--block", required=True, help="Block path relative to data/blocks.")
    parser.add_argument("--manifest", default="curvature_partition.json")
    parser.add_argument("--course", default="optimized_aco_waypoints.pt")
    parser.add_argument("--output", default="partition_course_alignment.json")
    parser.add_argument("--min_accuracy", type=float, default=0.97)
    parser.add_argument("--max_switch_excess", type=int, default=2)
    return parser.parse_args()


def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _resolve_block(path_text: str):
    path = Path(path_text)
    return path if path.is_absolute() else BLOCKS_DIR / path


def _load_local_surface_points(course, block_info):
    if "surface_points" not in course:
        raise KeyError("Course has no surface_points; alignment requires surface contact points.")
    points = _as_numpy(course["surface_points"]).astype(np.float64)
    bbox = block_info["bounding_box"]
    bbox_min = np.asarray(bbox["min"], dtype=np.float64)
    bbox_max = np.asarray(bbox["max"], dtype=np.float64)
    bbox_size = np.maximum(bbox_max - bbox_min, 1e-6)

    candidates = [("already_local", points, np.zeros(3, dtype=np.float64))]
    try:
        from envs.surface_metadata import DEFAULT_DYNAMIC_WORKPIECE_POS

        offset = np.asarray(DEFAULT_DYNAMIC_WORKPIECE_POS, dtype=np.float64)
        candidates.append(("minus_dynamic_workpiece_pos", points - offset, offset))
    except ImportError:
        pass

    def score(candidate_points):
        margin = 0.05 * bbox_size + 0.02
        inside = np.all(
            (candidate_points >= bbox_min - margin) & (candidate_points <= bbox_max + margin),
            axis=1,
        )
        return float(inside.mean())

    name, local_points, offset = max(candidates, key=lambda item: score(item[1]))
    return local_points, name, offset, score(local_points)


def _switch_indices(labels):
    return np.flatnonzero(labels[1:] != labels[:-1]) + 1


def _percentiles(values):
    if len(values) == 0:
        return {"mean": 0.0, "p90": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(values)),
        "p90": float(np.percentile(values, 90.0)),
        "max": float(np.max(values)),
    }


def main():
    args = parse_args()
    block_dir = _resolve_block(args.block)
    manifest_path = block_dir / args.manifest
    course_path = block_dir / args.course
    info_path = block_dir / "block_info.json"
    for path in (manifest_path, course_path, info_path):
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    block_info = json.loads(info_path.read_text(encoding="utf-8"))
    course = torch.load(course_path, map_location="cpu")
    partition = manifest["partition"]
    separator = partition.get("spatial_separator")
    if partition.get("decision") != "PARTITION_JUSTIFIED" or separator is None:
        raise RuntimeError("Manifest has no accepted spatial curvature partition.")

    local_points, frame_mode, frame_offset, frame_score = _load_local_surface_points(course, block_info)
    normal = np.asarray(separator["normal"], dtype=np.float64)
    threshold = float(separator["threshold"])
    signed_distance = local_points @ normal - threshold
    predicted = (signed_distance >= 0.0).astype(np.int64)

    principal = _as_numpy(course.get("principal_curvatures"))
    if principal.ndim != 2 or principal.shape[0] != len(local_points):
        raise RuntimeError("Course principal_curvatures are missing or have an incompatible shape.")
    curvature = np.max(np.abs(principal), axis=1)
    centers = np.asarray(partition["cluster_centers"], dtype=np.float64)
    expected = np.argmin(np.abs(curvature[:, None] - centers[None, :]), axis=1)

    spray_mask = _as_numpy(course.get("spray_mask", np.ones(len(local_points), dtype=bool))).astype(bool)
    all_accuracy = float(np.mean(predicted == expected))
    spray_accuracy = float(np.mean(predicted[spray_mask] == expected[spray_mask]))
    mismatch = predicted != expected
    mismatch_distance = np.abs(signed_distance[mismatch])
    expected_switches = _switch_indices(expected)
    predicted_switches = _switch_indices(predicted)
    switch_excess = max(0, len(predicted_switches) - len(expected_switches))

    transition_offsets = []
    for index in expected_switches:
        midpoint = 0.5 * (signed_distance[index - 1] + signed_distance[index])
        transition_offsets.append(abs(float(midpoint)))

    reasons = []
    if frame_score < 0.95:
        reasons.append(f"local-frame fit {frame_score:.3f} < 0.95")
    if all_accuracy < args.min_accuracy:
        reasons.append(f"all-waypoint accuracy {all_accuracy:.3f} < {args.min_accuracy:.3f}")
    if spray_accuracy < args.min_accuracy:
        reasons.append(f"spray-waypoint accuracy {spray_accuracy:.3f} < {args.min_accuracy:.3f}")
    if switch_excess > args.max_switch_excess:
        reasons.append(f"predicted switch excess {switch_excess} > {args.max_switch_excess}")
    decision = "READY_FOR_REGION_PARAMETER_SCHEDULING" if not reasons else "ALIGNMENT_REVIEW_REQUIRED"

    result = {
        "schema_version": 1,
        "block": str(block_dir),
        "manifest": str(manifest_path),
        "course": str(course_path),
        "geometry_modified": False,
        "spray_mask_modified": False,
        "frame": {
            "mode": frame_mode,
            "offset": frame_offset.tolist(),
            "inside_fraction": frame_score,
        },
        "alignment": {
            "all_waypoint_accuracy": all_accuracy,
            "spray_waypoint_accuracy": spray_accuracy,
            "mismatch_count": int(mismatch.sum()),
            "mismatch_boundary_distance_m": _percentiles(mismatch_distance),
            "expected_switch_count": int(len(expected_switches)),
            "predicted_switch_count": int(len(predicted_switches)),
            "switch_excess": int(switch_excess),
            "transition_offset_m": _percentiles(np.asarray(transition_offsets)),
            "predicted_region_fraction": [float(np.mean(predicted == region)) for region in range(len(centers))],
        },
        "decision": decision,
        "reasons": reasons,
    }
    output_path = block_dir / args.output
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"[INFO] Block: {block_dir}")
    print(f"[INFO] Frame: {frame_mode}, inside={frame_score * 100.0:.2f}%")
    print(
        f"[ALIGNMENT] all/spray={all_accuracy * 100.0:.2f}/{spray_accuracy * 100.0:.2f}% "
        f"mismatch={int(mismatch.sum())}/{len(local_points)}"
    )
    mismatch_stats = result["alignment"]["mismatch_boundary_distance_m"]
    print(
        "[MISMATCH_DISTANCE_MM] mean/p90/max="
        f"{mismatch_stats['mean'] * 1000.0:.1f}/{mismatch_stats['p90'] * 1000.0:.1f}/"
        f"{mismatch_stats['max'] * 1000.0:.1f}"
    )
    print(
        f"[SWITCHES] expected/predicted/excess={len(expected_switches)}/"
        f"{len(predicted_switches)}/{switch_excess}"
    )
    transition_stats = result["alignment"]["transition_offset_m"]
    print(
        "[TRANSITION_OFFSET_MM] mean/p90/max="
        f"{transition_stats['mean'] * 1000.0:.1f}/{transition_stats['p90'] * 1000.0:.1f}/"
        f"{transition_stats['max'] * 1000.0:.1f}"
    )
    print(f"[DECISION] {decision}")
    for reason in reasons:
        print(f"[REASON] {reason}")
    print(f"[OUTPUT] {output_path}")
    if decision == "READY_FOR_REGION_PARAMETER_SCHEDULING":
        print("[NEXT] Add region parameters without changing path geometry or spray masks.")


if __name__ == "__main__":
    main()
