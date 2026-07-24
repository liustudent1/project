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
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    result = scan_m63a_error_logs(output, r"D:\isaacsim_6_0_1\kit\logs\Kit")
    validation_path = output / "m63b_validation.json"
    validation_status = None
    if validation_path.is_file():
        validation_status = json.loads(validation_path.read_text(encoding="utf-8")).get("status")
    result["m63b_validation_file_present"] = validation_path.is_file()
    result["m63b_validation_status"] = validation_status
    if validation_status != "PASS":
        result["status"] = "FAIL"
    (output / "error_scan.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[M6.3B-ERROR-SCAN] status={result['status']} kit_log={result['kit_log']}")
    if result["status"] != "PASS": raise SystemExit(1)

if __name__ == "__main__":
    main()
