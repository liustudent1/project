from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PATTERNS = (
    "Warp CUDA error",
    "CUDA error",
    "cuDeviceGetUuid",
    "unsupported architecture",
    "NaN",
    "legacy_sensor_used_for_spray_tcp=True",
    "D:\\arm_project\\",
    "D:\\IsaacLab\\",
    "D:\\isaacsim\\",
)


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def finalize(output: Path, kit_root: Path, exit_code: int) -> dict[str, object]:
    validation_path = output / "m73a_validation.json"
    if not validation_path.is_file():
        raise RuntimeError("M7.3A validation is missing")
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    logs = sorted(kit_root.glob("kit_*.log"), key=lambda path: path.stat().st_mtime) if kit_root.is_dir() else []
    kit_log = logs[-1] if logs else None
    sources = [output / "stdout.txt", output / "stderr.txt"] + ([kit_log] if kit_log else [])
    findings = []
    for source in sources:
        text = source.read_text(encoding="utf-8", errors="replace") if source and source.is_file() else ""
        for pattern in PATTERNS:
            count = text.count(pattern)
            if count:
                findings.append({"path": str(source), "pattern": pattern, "count": count})
    harmful = list(findings)
    scan = {"status": "PASS" if not harmful else "FAIL", "findings": findings, "harmful_findings": harmful, "sources": [str(path) for path in sources if path]}
    _json(output / "error_scan.json", scan)
    _json(output / "kit_log_reference.json", {"kit_log": str(kit_log) if kit_log else None, "exists": bool(kit_log and kit_log.is_file())})
    validation["application_exit_code"] = exit_code
    validation["application_closed"] = exit_code == 0
    validation["error_scan"] = scan["status"] == "PASS"
    if exit_code != 0 or scan["status"] != "PASS":
        validation["status"] = "FAIL"
        validation["recommendation"] = "do_not_allow_m73b_runtime_or_error_scan_failed"
    _json(validation_path, validation)
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--kit-log-root", default=r"D:\isaacsim_6_0_1\kit\logs\Kit\IsaacLab\3.0")
    parser.add_argument("--application-exit-code", type=int, required=True)
    args = parser.parse_args()
    result = finalize(Path(args.output_dir).resolve(), Path(args.kit_log_root), args.application_exit_code)
    print(f"[M7.3A-FINALIZE] status={result['status']} recommendation={result['recommendation']}")
    raise SystemExit(0 if result["status"] == "PASS" else 1)
