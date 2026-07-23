from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.diagnostic_spray_path import (
    build_diagnostic_spray_path,
    save_diagnostic_spray_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the M5.1 diagnostic straight line.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--control-dt", type=float, default=0.02)
    args = parser.parse_args()
    output = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT
        / "logs"
        / f"gate_m51_m52_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    task = RectangularRegionTaskSpec()
    plan = build_diagnostic_spray_path(task, control_dt=args.control_dt)
    save_diagnostic_spray_path(plan, output)
    print(
        "[M5.1] validation=PASS "
        f"output={output.resolve()} total_steps={len(plan.timestamps)} "
        f"spray_steps={int(plan.spray_request.sum())} "
        f"grid_axis={plan.metadata['scan_grid_axis']} "
        f"cross_index={plan.metadata['selected_cross_grid_index']} "
        f"safe_run={plan.metadata['safe_run_start_index']}:"
        f"{plan.metadata['safe_run_stop_index']} "
        f"entry={plan.selected_entry} exit={plan.selected_exit} "
        f"nominal_speed={plan.metadata['nominal_speed_m_per_s']:.9f}"
    )


if __name__ == "__main__":
    main()
