from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


PATTERNS = {
    "Warp CUDA error": re.compile(r"Warp CUDA error", re.IGNORECASE),
    "CUDA error": re.compile(r"CUDA error", re.IGNORECASE),
    "cuDeviceGetUuid": re.compile(r"cuDeviceGetUuid", re.IGNORECASE),
    "unsupported architecture": re.compile(r"unsupported architecture", re.IGNORECASE),
    "http://": re.compile(r"http://", re.IGNORECASE),
    "https://": re.compile(r"https://", re.IGNORECASE),
    "omniverse://": re.compile(r"omniverse://", re.IGNORECASE),
    "legacy_sensor_as_tcp": re.compile(r"legacy_sensor_used_for_spray_tcp\s*=\s*True", re.IGNORECASE),
    "old_project": re.compile(r"D:\\arm_project(?!_isaac601_migration)", re.IGNORECASE),
    "old_IsaacLab": re.compile(r"D:\\IsaacLab(?!_3_0_beta2_patch1)", re.IGNORECASE),
    "old_isaacsim": re.compile(r"D:\\isaacsim(?!_6_0_1)", re.IGNORECASE),
    "NaN": re.compile(r"\bNaN\b", re.IGNORECASE),
    "Inf": re.compile(r"\bInf\b", re.IGNORECASE),
}


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def finalize(output: str | Path, kit_root: str | Path, application_exit_code: int) -> dict[str, object]:
    directory = Path(output).resolve()
    if not (directory / "m71_validation.json").is_file():
        raise ValueError("M7.1 validation output is missing")
    before_path = directory / "kit_logs_before.json"
    before = set(_read_json(before_path).get("kit_logs", [])) if before_path.is_file() else set()
    root = Path(kit_root)
    after = set(str(path) for path in root.glob("kit_*.log")) if root.is_dir() else set()
    if before_path.is_file():
        kit_logs = sorted(Path(path) for path in after - before)
    else:
        candidates = sorted((Path(path) for path in after), key=lambda path: path.stat().st_mtime)
        kit_logs = candidates[-1:]  # compatibility for the already-completed pre-finalizer run
    files = [directory / "stdout.txt", directory / "stderr.txt", *kit_logs]
    hits = {name: 0 for name in PATTERNS}
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pattern in PATTERNS.items():
            hits[name] += len(pattern.findall(text))
    scan = {
        "scanned_files": [str(path) for path in files],
        "kit_logs": [str(path) for path in kit_logs],
        "pattern_hit_counts": hits,
        "status": "PASS" if not any(hits.values()) else "FAIL",
    }
    application_closed = int(application_exit_code) == 0
    _write_json(directory / "error_scan.json", scan)
    _write_json(directory / "kit_log_reference.json", {
        "kit_logs": scan["kit_logs"], "application_closed": application_closed,
        "application_exit_code": int(application_exit_code),
    })
    validation = _read_json(directory / "m71_validation.json")
    checks = validation.setdefault("checks", {})
    checks["error_scan"] = scan["status"] == "PASS"
    checks["application_closed"] = application_closed
    validation["application_closed"] = application_closed
    validation["shell_exit_code"] = int(application_exit_code)
    validation["status"] = "PASS" if all(checks.values()) else "FAIL"
    validation["recommendation"] = (
        "allow_m72_random_policy_diagnostics" if validation["status"] == "PASS" else "do_not_allow_m72"
    )
    _write_json(directory / "m71_validation.json", validation)
    return validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize M7.1 Kit/error scan after Isaac exits.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--kit-log-root", default=r"D:\isaacsim_6_0_1\kit\logs\Kit\IsaacLab\3.0")
    parser.add_argument("--application-exit-code", type=int, required=True)
    args = parser.parse_args()
    validation = finalize(args.output_dir, args.kit_log_root, args.application_exit_code)
    print(f"[M7.1-FINALIZE] status={validation['status']} application_closed={validation['application_closed']} shell_exit_code={validation['shell_exit_code']}")
    if validation["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
