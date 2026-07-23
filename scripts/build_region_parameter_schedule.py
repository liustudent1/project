"""Build a no-op region parameter companion for an accepted safe course.

The output augments each existing waypoint with a conceptual region label and
a smooth transition weight. It does not copy, resample, or mutate trajectory
geometry and never creates a new spray command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from scripts.validate_partition_course_alignment import (  # noqa: E402
    _as_numpy,
    _load_local_surface_points,
    _resolve_block,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build a region parameter companion schedule.")
    parser.add_argument("--block", required=True, help="Block path relative to data/blocks.")
    parser.add_argument("--manifest", default="curvature_partition.json")
    parser.add_argument("--alignment", default="partition_course_alignment.json")
    parser.add_argument("--course", default="optimized_aco_waypoints.pt")
    parser.add_argument("--output", default="region_parameter_schedule.pt")
    parser.add_argument("--output_manifest", default="region_parameter_schedule.json")
    return parser.parse_args()


def _array_hash(value):
    array = np.ascontiguousarray(_as_numpy(value))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _smoothstep(value):
    clipped = np.clip(value, 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def main():
    args = parse_args()
    block_dir = _resolve_block(args.block)
    manifest_path = block_dir / args.manifest
    alignment_path = block_dir / args.alignment
    course_path = block_dir / args.course
    info_path = block_dir / "block_info.json"
    for path in (manifest_path, alignment_path, course_path, info_path):
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    block_info = json.loads(info_path.read_text(encoding="utf-8"))
    course = torch.load(course_path, map_location="cpu")
    if alignment.get("decision") != "READY_FOR_REGION_PARAMETER_SCHEDULING":
        raise RuntimeError("Partition/course alignment has not passed its safety gate.")

    separator = manifest["partition"]["spatial_separator"]
    centers = np.asarray(manifest["partition"]["cluster_centers"], dtype=np.float32)
    local_points, frame_mode, frame_offset, frame_score = _load_local_surface_points(course, block_info)
    normal = np.asarray(separator["normal"], dtype=np.float64)
    threshold = float(separator["threshold"])
    half_width = float(separator["transition_half_width"])
    signed_distance = local_points @ normal - threshold
    region_id = (signed_distance >= 0.0).astype(np.int64)
    region_blend = _smoothstep(0.5 + 0.5 * signed_distance / max(half_width, 1e-6))

    parameter_names = ["target_speed_scale", "standoff_offset_m", "deposit_rate_scale"]
    # A no-op baseline proves the interface before any region-specific ablation.
    region_parameters = np.asarray([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float32)
    schedule = {
        "schema_version": 1,
        "region_id": torch.as_tensor(region_id, dtype=torch.long),
        "region_blend": torch.as_tensor(region_blend, dtype=torch.float32),
        "signed_boundary_distance_m": torch.as_tensor(signed_distance, dtype=torch.float32),
        "curvature_centers": torch.as_tensor(centers, dtype=torch.float32),
        "region_parameters": torch.as_tensor(region_parameters, dtype=torch.float32),
        "parameter_names": parameter_names,
        "transition_half_width_m": half_width,
        "path_geometry_modified": False,
        "spray_mask_modified": False,
        "source_course": str(course_path),
        "source_partition": str(manifest_path),
        "positions_sha256": _array_hash(course["positions"]),
        "spray_mask_sha256": _array_hash(course["spray_mask"]),
    }
    output_path = block_dir / args.output
    torch.save(schedule, output_path)

    transition_mask = np.abs(signed_distance) <= half_width
    summary = {
        "schema_version": 1,
        "status": "NOOP_BASELINE_READY",
        "block": str(block_dir),
        "source_course": str(course_path),
        "source_partition": str(manifest_path),
        "source_alignment": str(alignment_path),
        "companion_schedule": str(output_path),
        "waypoint_count": int(len(region_id)),
        "frame": {
            "mode": frame_mode,
            "offset": frame_offset.tolist(),
            "inside_fraction": frame_score,
        },
        "regions": [
            {
                "region_id": int(region),
                "curvature_center": float(centers[region]),
                "waypoint_fraction": float(np.mean(region_id == region)),
                "parameters": dict(zip(parameter_names, region_parameters[region].tolist())),
            }
            for region in range(len(centers))
        ],
        "transition": {
            "mode": "smoothstep",
            "half_width_m": half_width,
            "waypoint_count": int(transition_mask.sum()),
            "waypoint_fraction": float(transition_mask.mean()),
        },
        "invariants": {
            "path_geometry_modified": False,
            "spray_mask_modified": False,
            "positions_sha256": schedule["positions_sha256"],
            "spray_mask_sha256": schedule["spray_mask_sha256"],
        },
        "next": "Ablate one region parameter at a time; keep path and spray mask frozen.",
    }
    summary_path = block_dir / args.output_manifest
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[INFO] Block: {block_dir}")
    print(f"[INFO] Waypoints: {len(region_id)}, frame_inside={frame_score * 100.0:.2f}%")
    print(
        "[REGIONS] fraction="
        + "/".join(f"{np.mean(region_id == region):.3f}" for region in range(len(centers)))
    )
    print(
        f"[TRANSITION] half_width={half_width * 1000.0:.1f} mm "
        f"waypoints={int(transition_mask.sum())} ({transition_mask.mean() * 100.0:.2f}%)"
    )
    print("[INVARIANT] path_geometry_modified=False spray_mask_modified=False")
    print("[DECISION] NOOP_BASELINE_READY")
    print(f"[OUTPUT] {output_path}")
    print(f"[OUTPUT] {summary_path}")
    print("[NEXT] Ablate one region parameter at a time; keep path and spray mask frozen.")


if __name__ == "__main__":
    main()
