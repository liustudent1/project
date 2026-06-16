"""Generate flat rectangular panels with visibly different aspect ratios.

This is the next curriculum step after small perturbations. The generated
blocks are still simple planar rectangles, so the current rectangular paint
grid/reward model remains valid, but the edge layout is visibly different.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

BLOCKS_ROOT = PROJECT_ROOT / "data" / "blocks"

from scripts.generate_flat_perturbation_blocks import (  # noqa: E402
    aabb_for_panel,
    norm,
    rotate_vec,
    scale,
    tangent_frame_from_normal,
    write_obj,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate varied flat rectangular panel blocks.")
    parser.add_argument("--parent", type=str, default="flat_shapes", help="Parent block folder under data/blocks.")
    parser.add_argument("--base_center_z", type=float, default=0.105, help="Nominal local surface-center Z.")
    parser.add_argument("--thickness", type=float, default=0.05, help="Generated slab thickness.")
    parser.add_argument("--tilt_deg", type=float, default=2.0, help="Nominal small tilt magnitude in degrees.")
    return parser.parse_args()


def tilted_normal(tilt_x_deg: float, tilt_y_deg: float):
    normal = [0.0, 0.0, -1.0]
    normal = rotate_vec(normal, [1.0, 0.0, 0.0], math.radians(tilt_x_deg))
    normal = rotate_vec(normal, [0.0, 1.0, 0.0], math.radians(tilt_y_deg))
    return norm(normal)


def main():
    args = parse_args()
    parent_dir = BLOCKS_ROOT / args.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        {
            "sub_dir": "var_00_wide",
            "label": "wide_rect",
            "extent_u": 2.20,
            "extent_v": 1.15,
            "center": [0.00, 0.00, args.base_center_z],
            "tilt": (0.0, 0.0),
        },
        {
            "sub_dir": "var_01_tall",
            "label": "tall_rect",
            "extent_u": 1.15,
            "extent_v": 2.35,
            "center": [0.02, -0.03, args.base_center_z + 0.005],
            "tilt": (args.tilt_deg, 0.0),
        },
        {
            "sub_dir": "var_02_small",
            "label": "small_rect",
            "extent_u": 1.45,
            "extent_v": 1.35,
            "center": [-0.05, 0.04, args.base_center_z - 0.004],
            "tilt": (0.0, -args.tilt_deg),
        },
        {
            "sub_dir": "var_03_large",
            "label": "large_square",
            "extent_u": 2.10,
            "extent_v": 2.10,
            "center": [0.04, 0.03, args.base_center_z + 0.003],
            "tilt": (-args.tilt_deg, args.tilt_deg * 0.5),
        },
    ]

    global_variants = []
    for index, variant in enumerate(variants):
        block_dir = parent_dir / variant["sub_dir"]
        block_dir.mkdir(parents=True, exist_ok=True)

        normal = tilted_normal(*variant["tilt"])
        tangent_u, tangent_v = tangent_frame_from_normal(normal)
        outward = scale(normal, -1.0)
        bbox = aabb_for_panel(
            variant["center"],
            normal,
            tangent_u,
            tangent_v,
            variant["extent_u"],
            variant["extent_v"],
            args.thickness,
        )

        info = {
            "schema_version": 2,
            "sub_name": variant["sub_dir"],
            "surface_mode": "plane",
            "surface_center": variant["center"],
            "surface_normal": normal,
            "surface_outward_normal": outward,
            "surface_normal_semantics": "desired spray direction in block-local coordinates; opposite of surface_outward_normal",
            "tangent_u": tangent_u,
            "tangent_v": tangent_v,
            "extent_u": variant["extent_u"],
            "extent_v": variant["extent_v"],
            "bounding_box": bbox,
            "coordinate_frame": {
                "local_origin": "varied flat slab local frame",
                "surface_normal": "desired spray direction in block-local coordinates",
                "tangent_u": "first paint-grid tangent axis",
                "tangent_v": "second paint-grid tangent axis",
            },
            "paint_model": {
                "type": "plane_uniform_circular_footprint",
                "supports_future_point_cells": True,
            },
            "shape_variant": {
                "label": variant["label"],
                "variant_index": index,
                "thickness": args.thickness,
                "tilt_deg": args.tilt_deg,
            },
        }

        with open(block_dir / "block_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        write_obj(
            block_dir / "block_local.obj",
            variant["center"],
            normal,
            tangent_u,
            tangent_v,
            variant["extent_u"],
            variant["extent_v"],
            args.thickness,
        )
        global_variants.append({"sub_dir": variant["sub_dir"], "type": variant["label"]})
        print(
            f"[OK] {args.parent}/{variant['sub_dir']}: "
            f"extent=({variant['extent_u']:.2f}, {variant['extent_v']:.2f}), normal={normal}"
        )

    global_meta = {
        "part_name": args.parent,
        "description": "Planar rectangular panels with visibly different sizes and aspect ratios.",
        "sub_blocks": global_variants,
    }
    with open(parent_dir / "global_meta.json", "w", encoding="utf-8") as f:
        json.dump(global_meta, f, indent=2)
    print(f"[SUCCESS] Wrote {len(global_variants)} variants under {parent_dir}")


if __name__ == "__main__":
    main()
