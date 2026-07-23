from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEPOSITION_FIELDS = {
    "deposition_model_schema_version",
    "deposition_model_contract_hash",
    "deposition_model_source",
    "deposition_model_dtype",
    "deposition_accumulation_semantics",
    "deposition_max_thickness",
}


def _compare_npz(left: Path, right: Path) -> dict[str, object]:
    report: dict[str, object] = {}
    with np.load(left, allow_pickle=False) as first, np.load(
        right, allow_pickle=False
    ) as second:
        if set(first.files) != set(second.files):
            raise AssertionError(f"NPZ fields differ: {left} vs {right}")
        for name in first.files:
            a = first[name]
            b = second[name]
            equal = bool(np.array_equal(a, b))
            if a.dtype.kind in "iufb" and a.size:
                max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            else:
                max_abs = 0.0
            report[name] = {"equal": equal, "max_abs": max_abs}
            if not equal:
                raise AssertionError(f"fixture array changed: {left.name}:{name}")
    return report


def _without_deposition_fields(payload: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in payload.items() if key not in DEPOSITION_FIELDS}


def compare_fixture(old_part: Path, new_part: Path) -> dict[str, object]:
    relative_npz = (
        Path("global_surface_cells.npz"),
        Path("regions/region_001/region_cells.npz"),
        Path("regions/region_001/region_grid.npz"),
        Path("regions/region_001/boundaries.npz"),
    )
    arrays = {
        str(relative): _compare_npz(old_part / relative, new_part / relative)
        for relative in relative_npz
    }
    old_entry = json.loads(
        (old_part / "regions/region_001/entry_exit.json").read_text(encoding="utf-8")
    )
    new_entry = json.loads(
        (new_part / "regions/region_001/entry_exit.json").read_text(encoding="utf-8")
    )
    if old_entry != new_entry:
        raise AssertionError("entry/exit/Home values changed")
    if (old_part / "plane_fixture.obj").read_bytes() != (
        new_part / "plane_fixture.obj"
    ).read_bytes():
        raise AssertionError("fixture mesh changed")
    for relative in (
        Path("part_manifest.json"),
        Path("regions/region_001/region_manifest.json"),
    ):
        old_manifest = json.loads((old_part / relative).read_text(encoding="utf-8"))
        new_manifest = json.loads((new_part / relative).read_text(encoding="utf-8"))
        if _without_deposition_fields(old_manifest) != _without_deposition_fields(
            new_manifest
        ):
            raise AssertionError(f"non-deposition manifest content changed: {relative}")
    return {
        "all_npz_arrays_equal": True,
        "array_differences": arrays,
        "entry_exit_equal": True,
        "home_equal": True,
        "mesh_equal": True,
        "only_manifest_deposition_metadata_changed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("old_part", type=Path)
    parser.add_argument("new_part", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_fixture(args.old_part, args.new_part), sort_keys=True))


if __name__ == "__main__":
    main()
