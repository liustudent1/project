from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.project_paths import REGION_ARCHIVE_ROOT
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.full_region_kinematic_oracle import load_frozen_full_region_input
from planning.full_region_actuated_diagnostic import validate_m63a_plan_contract


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate M6.3A frozen input without Isaac.")
    parser.add_argument("--plan-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if PROJECT_ROOT.resolve() not in output.parents:
        raise ValueError("M6.3A output must reside inside the migration project")
    output.mkdir(parents=True, exist_ok=False)
    frozen = load_frozen_full_region_input(args.plan_root)
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id="plane_fixture_001",
        region_id="region_m6_reachable_001",
    )
    if frozen.plan.metadata["region_archive_hash"] != task.region_archive_hash:
        raise ValueError("M6.3A frozen RegionTask hash mismatch")
    contract = validate_m63a_plan_contract(frozen.plan, task)
    integrity = dict(frozen.integrity)
    integrity.update({
        "gate": "M6.3A",
        "region_archive_hash": task.region_archive_hash,
        "task_scope": task.region.manifest.get("task_scope"),
        "full_region_candidate_means_current_region_task": True,
        "full_part_coverage": task.region.manifest.get("full_part_coverage"),
        "plan_generation_performed": False,
        "isaac_started": False,
        "m63a_contract": contract,
    })
    (output / "input_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[M6.3A-PREFLIGHT] PASS plan_hash={frozen.plan.plan_hash} steps={len(frozen.plan.timestamps)} output={output}")


if __name__ == "__main__":
    main()
