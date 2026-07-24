from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.project_paths import REGION_ARCHIVE_ROOT
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.full_region_actuated_diagnostic import validate_m63a_plan_contract
from planning.full_region_actuated_spray import (
    EXECUTION_REPLAY_CONTRACT_HASH,
    EXECUTION_REPLAY_SCHEMA_VERSION,
    array_metadata,
)
from planning.full_region_kinematic_oracle import HASHED_ARRAY_NAMES, load_frozen_full_region_input


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate M6.3B frozen plan and M6.3A reference without Isaac.")
    parser.add_argument("--plan-root", required=True)
    parser.add_argument("--dry-run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    dry_root = Path(args.dry_run_dir).resolve()
    if PROJECT_ROOT.resolve() not in output.parents or PROJECT_ROOT.resolve() not in dry_root.parents:
        raise ValueError("M6.3B inputs/output must reside inside migration project")
    output.mkdir(parents=True, exist_ok=False)
    frozen = load_frozen_full_region_input(args.plan_root)
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT, part_id="plane_fixture_001", region_id="region_m6_reachable_001"
    )
    contract = validate_m63a_plan_contract(frozen.plan, task)
    dry_validation = json.loads((dry_root / "dry_run_validation.json").read_text(encoding="utf-8"))
    dry_error_scan = json.loads((dry_root / "error_scan.json").read_text(encoding="utf-8"))
    if dry_validation.get("status") != "PASS" or dry_validation.get("recommendation") != "allow_m63b" or dry_error_scan.get("status") != "PASS":
        raise ValueError("M6.3A reference is not a validated PASS")
    plan = frozen.plan
    plan_arrays = {name: np.asarray(getattr(plan, name)) for name in HASHED_ARRAY_NAMES}
    with np.load(dry_root / "dry_run_rollout.npz", allow_pickle=False) as dry:
        dry_arrays = {name: dry[name].copy() for name in dry.files}
    mapping = {
        "absolute_joint_target": "absolute_joint_targets",
        "expected_tcp_position": "expected_tcp_positions",
        "expected_spray_axis": "expected_spray_axes",
        "plan_spray_request": "spray_request",
        "step_dt": "step_dt",
        "timestamps": "timestamps",
        "baseline_phase": "baseline_phase",
        "lane_index": "lane_index",
    }
    for dry_name, plan_name in mapping.items():
        if not np.array_equal(dry_arrays[dry_name], getattr(plan, plan_name)):
            raise ValueError(f"M6.3A/frozen plan mismatch: {dry_name}")
    integrity = dict(frozen.integrity)
    integrity.update({
        "gate": "M6.3B", "region_archive_hash": task.region_archive_hash,
        "m63a_reference_directory": str(dry_root), "m63a_validation": "PASS",
        "m63a_motion_input_matches_frozen_plan": True,
        "execution_replay_contract_schema": EXECUTION_REPLAY_SCHEMA_VERSION,
        "execution_replay_contract_hash": EXECUTION_REPLAY_CONTRACT_HASH,
        "plan_array_metadata": array_metadata(plan_arrays),
        "m63a_rollout_array_metadata": array_metadata(dry_arrays),
        "m63a_contract": contract, "plan_generation_performed": False, "isaac_started": False,
    })
    (output / "input_integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[M6.3B-PREFLIGHT] PASS plan_hash={plan.plan_hash} dry_reference={dry_root} output={output}")


if __name__ == "__main__":
    main()
