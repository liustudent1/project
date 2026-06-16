"""Generate a clean slab mesh for a flat dynamic block.

This is useful for early simulation/training when Poisson reconstruction from a
sparse/noisy point cloud creates holes or broken shards. The script keeps the
existing block_info.json semantics and only replaces block_local.obj.
"""

import argparse
import json
import math
import os
import shutil
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a clean OBJ slab from block_info.json.")
    parser.add_argument("--block", type=str, required=True, help="Block name, e.g. test_part/sub_00_flat.")
    parser.add_argument("--output_name", type=str, default="block_local.obj", help="Output OBJ filename.")
    parser.add_argument("--thickness", type=float, default=0.05, help="Visual/collision slab thickness in meters.")
    parser.add_argument("--no_backup", action="store_true", help="Do not back up an existing OBJ.")
    return parser.parse_args()


def normalize(v):
    length = math.sqrt(sum(x * x for x in v))
    if length < 1e-8:
        return [0.0, 0.0, 1.0]
    return [x / length for x in v]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def add(a, b):
    return [a[i] + b[i] for i in range(3)]


def scale(v, s):
    return [x * s for x in v]


def main():
    args = parse_args()
    block_dir = PROJECT_ROOT / "data" / "blocks" / args.block
    info_path = block_dir / "block_info.json"
    if not info_path.exists():
        raise FileNotFoundError(info_path)
    with open(info_path) as f:
        info = json.load(f)

    surface_center = [float(v) for v in info["surface_center"]]
    spray_normal = normalize([float(v) for v in info["surface_normal"]])
    outward = normalize(info.get("surface_outward_normal", [-spray_normal[0], -spray_normal[1], -spray_normal[2]]))
    u_axis = normalize([float(v) for v in info["tangent_u"]])
    v_axis = normalize([float(v) for v in info["tangent_v"]])
    extent_u = float(info["extent_u"])
    extent_v = float(info["extent_v"])
    thickness = max(0.005, float(args.thickness))

    center = add(surface_center, scale(outward, -0.5 * thickness))
    hu = 0.5 * extent_u
    hv = 0.5 * extent_v
    hn = 0.5 * thickness

    vertices = []
    for n in (-hn, hn):
        for v in (-hv, hv):
            for u in (-hu, hu):
                p = center
                p = add(p, scale(u_axis, u))
                p = add(p, scale(v_axis, v))
                p = add(p, scale(outward, n))
                vertices.append(p)

    # Vertex index layout:
    # bottom: 1..4, top: 5..8. Faces are quads.
    faces = [
        (1, 2, 4, 3),
        (5, 7, 8, 6),
        (1, 5, 6, 2),
        (3, 4, 8, 7),
        (1, 3, 7, 5),
        (2, 6, 8, 4),
    ]

    out_path = block_dir / args.output_name
    if out_path.exists() and not args.no_backup:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = out_path.with_name(f"{out_path.stem}_poisson_backup_{stamp}{out_path.suffix}")
        shutil.copy2(out_path, backup_path)
        print(f"[INFO] Existing OBJ backed up: {backup_path}")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Clean slab mesh generated from block_info.json\n")
        f.write("o clean_block_slab\n")
        for x, y, z in vertices:
            f.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for face in faces:
            f.write("f " + " ".join(str(i) for i in face) + "\n")

    print(f"[SUCCESS] Clean OBJ written: {out_path}")
    print(f"          extent_u={extent_u:.6f}, extent_v={extent_v:.6f}, thickness={thickness:.6f}")
    print(f"          surface_center={surface_center}")
    print(f"          outward={outward}")


if __name__ == "__main__":
    main()
