from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from planning.full_region_actuated_diagnostic import scan_m63a_error_logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize M6.3A stdout/stderr/Kit error scan.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--kit-log-root", default=r"D:\isaacsim_6_0_1\kit\logs\Kit")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if PROJECT_ROOT.resolve() not in output.parents or not (output / "dry_run_validation.json").is_file():
        raise ValueError("M6.3A output directory is invalid")
    result = scan_m63a_error_logs(output, args.kit_log_root)
    (output / "error_scan.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[M6.3A-ERROR-SCAN] status={result['status']} kit_log={result['kit_log']}")
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
