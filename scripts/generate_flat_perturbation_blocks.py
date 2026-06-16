"""Generate small-perturbation flat panel blocks for curriculum training.

Each generated block is a clean slab with slight changes in size, position and
surface normal. The output block still uses the canonical block_info.json schema
so existing waypoint/USD/training scripts can consume it.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLOCKS_ROOT = PROJECT_ROOT / "data" / "blocks"


def parse_args():
    parser = argparse.ArgumentParser(description="Generate perturbed flat panel block_info/OBJ files.")
    parser.add_argument("--parent", type=str, default="flat_perturb", help="Parent block folder under data/blocks.")
    parser.add_argument("--count", type=int, default=6, help="Number of variants to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible variants.")
    parser.add_argument("--base_width", type=float, default=2.0, help="Nominal panel extent along tangent_u.")
    parser.add_argument("--base_height", type=float, default=2.0, help="Nominal panel extent along tangent_v.")
    parser.add_argument("--size_jitter", type=float, default=0.12, help="Max fractional size perturbation.")
    parser.add_argument("--pos_jitter", type=float, default=0.08, help="Max local surface-center XY perturbation in meters.")
    parser.add_argument("--base_center_z", type=float, default=0.13, help="Nominal local surface-center Z.")
    parser.add_argument("--z_jitter", type=float, default=0.015, help="Max local surface-center Z perturbation in meters.")
    parser.add_argument("--tilt_deg", type=float, default=5.0, help="Max surface normal tilt in degrees.")
    parser.add_argument("--thickness", type=float, default=0.05, help="Generated slab thickness.")
    return parser.parse_args()


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def norm(v):
    length = math.sqrt(dot(v, v))
    if length < 1e-8:
        return [0.0, 0.0, 1.0]
    return [x / length for x in v]


def add(a, b):
    return [a[i] + b[i] for i in range(3)]


def scale(v, s):
    return [x * s for x in v]


def rotate_vec(v, axis, angle):
    axis = norm(axis)
    c = math.cos(angle)
    s = math.sin(angle)
    return add(
        add(scale(v, c), scale(cross(axis, v), s)),
        scale(axis, dot(axis, v) * (1.0 - c)),
    )


def tangent_frame_from_normal(normal):
    n = norm(normal)
    ref = [1.0, 0.0, 0.0]
    if abs(dot(ref, n)) > 0.95:
        ref = [0.0, 1.0, 0.0]
    u = norm([ref[i] - dot(ref, n) * n[i] for i in range(3)])
    v = norm(cross(n, u))
    return u, v


def write_obj(path, surface_center, spray_normal, tangent_u, tangent_v, extent_u, extent_v, thickness):
    outward = scale(norm(spray_normal), -1.0)
    center = add(surface_center, scale(outward, -0.5 * thickness))
    hu = 0.5 * extent_u
    hv = 0.5 * extent_v
    hn = 0.5 * thickness

    vertices = []
    for n in (-hn, hn):
        for v in (-hv, hv):
            for u in (-hu, hu):
                p = center
                p = add(p, scale(tangent_u, u))
                p = add(p, scale(tangent_v, v))
                p = add(p, scale(outward, n))
                vertices.append(p)

    faces = [
        (1, 2, 4, 3),
        (5, 7, 8, 6),
        (1, 5, 6, 2),
        (3, 4, 8, 7),
        (1, 3, 7, 5),
        (2, 6, 8, 4),
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Perturbed flat slab mesh\n")
        f.write("o perturbed_flat_slab\n")
        for x, y, z in vertices:
            f.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for face in faces:
            f.write("f " + " ".join(str(i) for i in face) + "\n")


def aabb_for_panel(surface_center, spray_normal, tangent_u, tangent_v, extent_u, extent_v, thickness):
    outward = scale(norm(spray_normal), -1.0)
    center = add(surface_center, scale(outward, -0.5 * thickness))
    points = []
    for n in (-0.5 * thickness, 0.5 * thickness):
        for v in (-0.5 * extent_v, 0.5 * extent_v):
            for u in (-0.5 * extent_u, 0.5 * extent_u):
                p = center
                p = add(p, scale(tangent_u, u))
                p = add(p, scale(tangent_v, v))
                p = add(p, scale(outward, n))
                points.append(p)
    mins = [min(p[i] for p in points) for i in range(3)]
    maxs = [max(p[i] for p in points) for i in range(3)]
    return {
        "min": mins,
        "max": maxs,
        "center": [(mins[i] + maxs[i]) * 0.5 for i in range(3)],
        "size": [maxs[i] - mins[i] for i in range(3)],
    }


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    parent_dir = BLOCKS_ROOT / args.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    variants = []
    base_normal = [0.0, 0.0, -1.0]
    base_center_z = args.base_center_z

    for i in range(args.count):
        name = f"var_{i:02d}"
        block_dir = parent_dir / name
        block_dir.mkdir(parents=True, exist_ok=True)

        width = args.base_width * (1.0 + rng.uniform(-args.size_jitter, args.size_jitter))
        height = args.base_height * (1.0 + rng.uniform(-args.size_jitter, args.size_jitter))
        center = [
            rng.uniform(-args.pos_jitter, args.pos_jitter),
            rng.uniform(-args.pos_jitter, args.pos_jitter),
            base_center_z + rng.uniform(-args.z_jitter, args.z_jitter),
        ]

        normal = base_normal
        tilt_x = math.radians(rng.uniform(-args.tilt_deg, args.tilt_deg))
        tilt_y = math.radians(rng.uniform(-args.tilt_deg, args.tilt_deg))
        normal = rotate_vec(normal, [1.0, 0.0, 0.0], tilt_x)
        normal = rotate_vec(normal, [0.0, 1.0, 0.0], tilt_y)
        normal = norm(normal)
        tangent_u, tangent_v = tangent_frame_from_normal(normal)
        outward = scale(normal, -1.0)
        bbox = aabb_for_panel(center, normal, tangent_u, tangent_v, width, height, args.thickness)

        info = {
            "schema_version": 2,
            "sub_name": name,
            "surface_mode": "plane",
            "surface_center": center,
            "surface_normal": normal,
            "surface_outward_normal": outward,
            "surface_normal_semantics": "desired spray direction in block-local coordinates; opposite of surface_outward_normal",
            "tangent_u": tangent_u,
            "tangent_v": tangent_v,
            "extent_u": width,
            "extent_v": height,
            "bounding_box": bbox,
            "coordinate_frame": {
                "local_origin": "perturbed clean slab local frame",
                "surface_normal": "desired spray direction in block-local coordinates",
                "tangent_u": "first paint-grid tangent axis",
                "tangent_v": "second paint-grid tangent axis",
            },
            "paint_model": {
                "type": "plane_uniform_circular_footprint",
                "supports_future_point_cells": True,
            },
            "perturbation": {
                "seed": args.seed,
                "variant_index": i,
                "size_jitter": args.size_jitter,
                "pos_jitter": args.pos_jitter,
                "tilt_deg": args.tilt_deg,
                "thickness": args.thickness,
            },
        }

        with open(block_dir / "block_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        write_obj(block_dir / "block_local.obj", center, normal, tangent_u, tangent_v, width, height, args.thickness)
        variants.append({"sub_dir": name, "type": "flat_perturbation"})

        print(
            f"[OK] {args.parent}/{name}: extent=({width:.3f},{height:.3f}), "
            f"center=({center[0]:+.3f},{center[1]:+.3f},{center[2]:+.3f}), normal={normal}"
        )

    global_meta = {
        "part_name": args.parent,
        "description": "Flat panel small-perturbation curriculum set.",
        "sub_blocks": variants,
    }
    with open(parent_dir / "global_meta.json", "w", encoding="utf-8") as f:
        json.dump(global_meta, f, indent=2)
    print(f"[SUCCESS] Wrote {len(variants)} variants under {parent_dir}")


if __name__ == "__main__":
    main()
