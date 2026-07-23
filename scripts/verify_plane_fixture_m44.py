from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from envs.gantry_kinematics import joint_positions_to_spray_tcp_pose
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from planning.region_task_archive import RegionTaskLoader


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _compare_array_mapping(before, after, label: str) -> dict[str, object]:
    if set(before) != set(after):
        raise AssertionError(
            f"{label} fields changed: before={sorted(before)} after={sorted(after)}"
        )
    numeric_max = 0.0
    for field in sorted(before):
        left = np.asarray(before[field])
        right = np.asarray(after[field])
        if left.shape != right.shape or left.dtype != right.dtype:
            raise AssertionError(
                f"{label}.{field} shape/dtype changed: "
                f"{left.shape}/{left.dtype} != {right.shape}/{right.dtype}"
            )
        if not np.array_equal(left, right):
            raise AssertionError(f"{label}.{field} changed")
        if np.issubdtype(left.dtype, np.number) and left.size:
            numeric_max = max(
                numeric_max,
                float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))),
            )
    return {"fields": len(before), "numeric_max_abs": numeric_max, "exact": True}


def _walk_json_difference(before, after, path: str = "root") -> float:
    if isinstance(before, dict) and isinstance(after, dict):
        if set(before) != set(after):
            raise AssertionError(f"{path} keys changed")
        return max(
            (_walk_json_difference(before[key], after[key], f"{path}.{key}") for key in before),
            default=0.0,
        )
    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            raise AssertionError(f"{path} list length changed")
        return max(
            (_walk_json_difference(left, right, f"{path}[{index}]") for index, (left, right) in enumerate(zip(before, after))),
            default=0.0,
        )
    if isinstance(before, (int, float)) and not isinstance(before, bool):
        if not isinstance(after, (int, float)) or isinstance(after, bool):
            raise AssertionError(f"{path} numeric type changed")
        return abs(float(before) - float(after))
    if before != after:
        raise AssertionError(f"{path} changed: {before!r} != {after!r}")
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before-root", required=True)
    parser.add_argument("--after-root", required=True)
    parser.add_argument("--original-project-root", required=True)
    args = parser.parse_args()

    before_loader = RegionTaskLoader(Path(args.before_root))
    after_loader = RegionTaskLoader(Path(args.after_root))
    before_part = before_loader.load_part("plane_fixture_001")
    after_part = after_loader.load_part("plane_fixture_001")
    before_region = before_loader.load_region("plane_fixture_001", "region_001")
    after_region = after_loader.load_region("plane_fixture_001", "region_001")

    comparisons = {
        "global_surface_cells": _compare_array_mapping(
            before_part.surface_cells, after_part.surface_cells, "global_surface_cells"
        ),
        "region_cells": _compare_array_mapping(
            before_region.cells, after_region.cells, "region_cells"
        ),
        "region_grid": _compare_array_mapping(
            before_region.grid, after_region.grid, "region_grid"
        ),
        "boundaries": _compare_array_mapping(
            before_region.boundaries, after_region.boundaries, "boundaries"
        ),
    }
    entry_exit_max_abs = _walk_json_difference(
        before_region.entry_exit,
        after_region.entry_exit,
        "entry_exit",
    )

    original_module = _load_module(
        Path(args.original_project_root) / "envs" / "gantry_kinematics.py",
        "arm_project_original_gantry_kinematics_m44_readonly",
    )
    zero = torch.zeros((1, 5), dtype=torch.float64)
    before_home_position, before_home_quaternion = (
        original_module.joint_positions_to_spray_tcp_pose(zero)
    )
    after_home_position, after_home_quaternion = joint_positions_to_spray_tcp_pose(zero)
    home_position_max_abs = float(
        torch.max(torch.abs(before_home_position - after_home_position)).item()
    )
    home_quaternion_max_abs = float(
        torch.max(torch.abs(before_home_quaternion - after_home_quaternion)).item()
    )

    if entry_exit_max_abs > 1.0e-9:
        raise AssertionError(f"entry/exit changed by {entry_exit_max_abs}")
    if home_position_max_abs > 1.0e-9 or home_quaternion_max_abs > 1.0e-9:
        raise AssertionError(
            "Home TCP changed: "
            f"position={home_position_max_abs} quaternion={home_quaternion_max_abs}"
        )
    if after_part.manifest["tcp_frame_schema_version"] != TCP_FRAME_SCHEMA_VERSION:
        raise AssertionError("new part manifest has the wrong TCP frame schema")
    if after_part.manifest["tcp_frame_contract_hash"] != TCP_FRAME_CONTRACT_HASH:
        raise AssertionError("new part manifest has the wrong TCP frame contract hash")
    if after_region.manifest["tcp_frame_schema_version"] != TCP_FRAME_SCHEMA_VERSION:
        raise AssertionError("new region manifest has the wrong TCP frame schema")
    if after_region.manifest["tcp_frame_contract_hash"] != TCP_FRAME_CONTRACT_HASH:
        raise AssertionError("new region manifest has the wrong TCP frame contract hash")

    report = {
        "status": "PASS",
        "before_part": str(before_part.directory),
        "after_part": str(after_part.directory),
        "array_comparisons": comparisons,
        "entry_exit_numeric_max_abs": entry_exit_max_abs,
        "home_tcp_position_before": before_home_position.tolist(),
        "home_tcp_position_after": after_home_position.tolist(),
        "home_tcp_position_max_abs": home_position_max_abs,
        "home_tcp_quaternion_before_wxyz": before_home_quaternion.tolist(),
        "home_tcp_quaternion_after_wxyz": after_home_quaternion.tolist(),
        "home_tcp_quaternion_max_abs": home_quaternion_max_abs,
        "new_tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
        "new_tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
