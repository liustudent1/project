"""Assess whether a generated painting course should be split or merged.

This is a lightweight guardrail for the partition-planning stage.  It inspects
the generated waypoint metadata instead of running Isaac Lab.  If a course has
multiple conceptual modules but nearly constant curvature, the recommended
decision is to merge the modules and avoid training an artificial seam.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLOCK_ROOT = PROJECT_ROOT / "data" / "blocks"


def parse_args():
    parser = argparse.ArgumentParser(description="Assess course partition need.")
    parser.add_argument("--block", required=True, help="Block path under data/blocks, e.g. curved_surfaces/cylinder_r4_low_rows11_v1")
    parser.add_argument(
        "--curvature_range_threshold",
        type=float,
        default=0.02,
        help="Curvature range below this value is treated as one low-variation region.",
    )
    parser.add_argument(
        "--curvature_std_threshold",
        type=float,
        default=0.005,
        help="Curvature std below this value is treated as one low-variation region.",
    )
    return parser.parse_args()


def load_course(block: str):
    block_dir = BLOCK_ROOT / block
    waypoint_path = block_dir / "optimized_aco_waypoints.pt"
    info_path = block_dir / "block_info.json"
    if not waypoint_path.exists():
        raise FileNotFoundError(f"Missing waypoint file: {waypoint_path}")
    waypoints = torch.load(waypoint_path, map_location="cpu")
    info = {}
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    return block_dir, info, waypoints


def curvature_summary(waypoints):
    curvatures = waypoints.get("principal_curvatures")
    if curvatures is None:
        radius = waypoints.get("radius")
        if radius:
            values = torch.tensor([1.0 / float(radius)], dtype=torch.float32)
        else:
            return None
    else:
        curvatures = torch.as_tensor(curvatures, dtype=torch.float32)
        values = torch.max(torch.abs(curvatures), dim=-1).values
    return {
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "range": float((values.max() - values.min()).item()),
        "std": float(values.std(unbiased=False).item()) if values.numel() > 1 else 0.0,
    }


def module_count(waypoints):
    module_id = waypoints.get("module_id")
    if module_id is None:
        return 1
    return int(torch.unique(torch.as_tensor(module_id)).numel())


def main():
    args = parse_args()
    block_dir, info, waypoints = load_course(args.block)
    summary = curvature_summary(waypoints)
    modules = module_count(waypoints)
    diagnostic = bool(info.get("diagnostic_only", waypoints.get("diagnostic_only", False)))

    print(f"[INFO] Block: {block_dir}")
    print(f"[INFO] Steps: {int(waypoints['positions'].shape[0])}")
    if "spray_mask" in waypoints:
        print(f"[INFO] Spray-on steps: {int(torch.as_tensor(waypoints['spray_mask']).sum().item())}")
    print(f"[INFO] Conceptual module count: {modules}")
    print(f"[INFO] Diagnostic only: {diagnostic}")
    if summary is None:
        print("[WARN] No curvature metadata found; partition decision requires geometry analysis.")
        sys.exit(0)

    print(
        "[INFO] Curvature magnitude: "
        f"min={summary['min']:.6f}, max={summary['max']:.6f}, "
        f"range={summary['range']:.6f}, std={summary['std']:.6f}"
    )
    low_variation = (
        summary["range"] <= args.curvature_range_threshold
        and summary["std"] <= args.curvature_std_threshold
    )
    if modules > 1 and low_variation:
        print("[DECISION] MERGE_RECOMMENDED")
        print("[REASON] Multiple modules were found inside a nearly constant-curvature region.")
        print("[NEXT] Use one continuous raster for this region; reserve seam passes for real geometry/curvature transitions.")
    elif modules <= 1 and low_variation:
        print("[DECISION] SINGLE_REGION_OK")
        print("[REASON] Curvature variation is low and no artificial module split is present.")
    else:
        print("[DECISION] PARTITION_CANDIDATE")
        print("[REASON] Curvature variation exceeds the low-variation threshold; inspect geometry before generating seam passes.")


if __name__ == "__main__":
    main()
