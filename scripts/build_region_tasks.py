from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from planning.region_task_archive import RegionTaskLoader, RegionTaskWriter


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def build_from_spec(spec_path: str | Path, output_root: str | Path) -> Path:
    spec_path = Path(spec_path).resolve()
    payload: dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("part"), dict):
        raise ValueError("region build spec requires a 'part' object")
    regions = payload.get("regions", [])
    if not isinstance(regions, list) or not all(
        isinstance(region, dict) for region in regions
    ):
        raise ValueError("region build spec 'regions' must be a list of objects")
    region_ids = [str(region["region_id"]) for region in regions]
    if len(set(region_ids)) != len(region_ids):
        raise ValueError("region build spec contains duplicate region_id values")
    declared_region_ids = set(region_ids)
    for region in regions:
        neighbors = {str(value) for value in region.get("neighbor_region_ids", ())}
        dangling = sorted(neighbors.difference(declared_region_ids))
        if dangling:
            raise ValueError(
                f"region {region['region_id']!r} references unknown neighbors: "
                f"{dangling}"
            )
    base = spec_path.parent
    part = payload["part"]
    surface_cells = _load_npz(_resolve(base, part["surface_cells_file"]))
    loaded_regions = [
        {
            "spec": region,
            "cells": _load_npz(_resolve(base, region["cells_file"])),
            "grid": _load_npz(_resolve(base, region["grid_file"])),
            "boundaries": _load_npz(_resolve(base, region["boundaries_file"])),
            "entry_exit": json.loads(
                _resolve(base, region["entry_exit_file"]).read_text(encoding="utf-8")
            ),
        }
        for region in regions
    ]
    writer = RegionTaskWriter(output_root)
    writer.validate_before_write("part", surface_cells=surface_cells)
    for loaded in loaded_regions:
        region = loaded["spec"]
        writer.validate_before_write(
            "region",
            cells=loaded["cells"],
            grid=loaded["grid"],
            boundaries=loaded["boundaries"],
            entry_exit=loaded["entry_exit"],
            global_ids=surface_cells["global_cell_id"],
            global_surface_cells=surface_cells,
            neighbor_region_ids=region.get("neighbor_region_ids", ()),
            task_conditions=region.get("task_conditions"),
        )
    part_id = str(part["part_id"])
    part_directory = writer.write_part(
        part_id,
        mesh_file=_resolve(base, part["mesh_file"]),
        surface_cells=surface_cells,
        coordinate_frame=part["coordinate_frame"],
        length_unit=part.get("length_unit", "m"),
        surface_cell_schema_version=part.get("surface_cell_schema_version", 1),
        subdivision_config_hash=part["subdivision_config_hash"],
        # Register only regions that have completed all archive writes.
        region_ids=(),
        fixture_purpose=part.get("fixture_purpose"),
        isaac_compatible=part.get("isaac_compatible"),
    )
    for loaded in loaded_regions:
        region = loaded["spec"]
        writer.write_region(
            part_id,
            region["region_id"],
            atom_ids=region["atom_ids"],
            base_type=region["base_type"],
            modifiers=region.get("modifiers", ()),
            neighbor_region_ids=region.get("neighbor_region_ids", ()),
            region_frame=region["region_frame"],
            cells=loaded["cells"],
            grid=loaded["grid"],
            boundaries=loaded["boundaries"],
            entry_exit=loaded["entry_exit"],
            task_conditions=region.get("task_conditions"),
            grid_spacing_u=region.get("grid_spacing_u"),
            grid_spacing_v=region.get("grid_spacing_v"),
            grid_schema_version=region.get("grid_schema_version"),
        )
    loader = RegionTaskLoader(output_root)
    loader.load_part(part_id)
    for region in regions:
        loader.load_region(part_id, region["region_id"])
        loader.build_episode_task(part_id, region["region_id"])
    return part_directory


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a hash-bound part/region task archive. The JSON spec contains "
            "a 'part' object and a 'regions' list; referenced paths may be relative "
            "to the spec file."
        )
    )
    parser.add_argument("--spec", required=True, help="Region archive build specification JSON")
    parser.add_argument(
        "--output-root",
        default="planning_data/parts",
        help="Directory containing one subdirectory per part",
    )
    args = parser.parse_args()
    output = build_from_spec(args.spec, args.output_root)
    print(f"[REGION-TASK] part_archive={output.resolve()}")
    print("[REGION-TASK] hash_validation=PASS normal_episode_zero_thickness=PASS")


if __name__ == "__main__":
    main()
