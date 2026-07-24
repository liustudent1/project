from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from planning.full_region_kinematic_oracle import load_frozen_full_region_input


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the frozen M6R plan without launching Isaac.")
    parser.add_argument("--plan-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if PROJECT_ROOT.resolve() not in output.parents:
        raise ValueError("M6.2 output must reside inside the migration project")
    output.mkdir(parents=True, exist_ok=False)
    frozen = load_frozen_full_region_input(args.plan_root)
    (output / "input_integrity.json").write_text(
        json.dumps(frozen.integrity, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[M6.2-PREFLIGHT] status=PASS plan_hash={frozen.plan.plan_hash} "
        f"search_hash={frozen.integrity['search_hash']} steps={frozen.integrity['total_steps']} "
        f"spray_steps={frozen.integrity['spray_steps']} output={output}"
    )


if __name__ == "__main__":
    main()
