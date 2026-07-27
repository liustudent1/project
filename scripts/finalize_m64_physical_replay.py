"""Finalize Gate M6.4 after the isolated Isaac process has exited."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re


ERROR_PATTERNS = {
    "Warp CUDA error": re.compile(r"Warp CUDA error", re.IGNORECASE),
    "CUDA error": re.compile(r"CUDA error", re.IGNORECASE),
    "cuDeviceGetUuid": re.compile(r"cuDeviceGetUuid", re.IGNORECASE),
    "unsupported architecture": re.compile(r"unsupported architecture", re.IGNORECASE),
    "http://": re.compile(r"http://", re.IGNORECASE),
    "https://": re.compile(r"https://", re.IGNORECASE),
    "omniverse://": re.compile(r"omniverse://", re.IGNORECASE),
    "legacy_sensor_used_for_spray_tcp=True": re.compile(
        r"legacy_sensor_used_for_spray_tcp\s*=\s*True", re.IGNORECASE
    ),
    "old_arm_project_path": re.compile(r"D:\\arm_project(?!_isaac601_migration)", re.IGNORECASE),
    "old_IsaacLab_path": re.compile(r"D:\\IsaacLab(?!_3_0_beta2_patch1)", re.IGNORECASE),
    "old_isaacsim_path": re.compile(r"D:\\isaacsim(?!_6_0_1)", re.IGNORECASE),
    "NaN": re.compile(r"\bNaN\b", re.IGNORECASE),
    "Inf": re.compile(r"\bInf\b", re.IGNORECASE),
}


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def finalize(
    replay_directory: str | Path,
    *,
    process_exit_code: int,
    kit_log_root: str | Path = r"D:\isaacsim_6_0_1\kit\logs\Kit\IsaacLab\3.0",
) -> dict[str, object]:
    directory = Path(replay_directory).resolve()
    validation_path = directory / "replay_validation.json"
    environment_path = directory / "replay_environment.json"
    stdout_path = directory / "replay_stdout.txt"
    stderr_path = directory / "replay_stderr.txt"
    for path in (validation_path, environment_path, stdout_path, stderr_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing M6.4 replay output: {path.name}")
    validation = _read_json(validation_path)
    environment = _read_json(environment_path)
    if validation.get("status") != "PASS" or validation.get("failed_checks"):
        raise ValueError("cannot finalize a failed or incomplete M6.4 replay")
    replay_process = environment.get("replay_process", {})
    started = datetime.fromisoformat(str(replay_process["started_utc"])).astimezone(timezone.utc)
    ended = datetime.fromisoformat(str(replay_process["ended_utc"])).astimezone(timezone.utc)
    kit_root = Path(kit_log_root)
    kit_logs = []
    if kit_root.is_dir():
        for path in kit_root.glob("kit_*.log"):
            modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            if started - timedelta(seconds=5) <= modified <= ended + timedelta(seconds=30):
                kit_logs.append(path.resolve())
    if len(kit_logs) != 1:
        raise ValueError(f"expected exactly one Kit log in replay time window, found {len(kit_logs)}")
    files = [stdout_path, stderr_path, *kit_logs]
    hits = {name: 0 for name in ERROR_PATTERNS}
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pattern in ERROR_PATTERNS.items():
            hits[name] += len(pattern.findall(text))
    scan = {
        "status": "PASS" if not any(hits.values()) else "FAIL",
        "process_exit_code": int(process_exit_code),
        "scanned_files": [str(path) for path in files],
        "kit_logs": [str(path) for path in kit_logs],
        "pattern_hit_counts": hits,
        "finalized_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(directory / "error_scan.json", scan)
    validation["application_closed"] = process_exit_code == 0
    validation["error_scan_status"] = scan["status"]
    validation.setdefault("checks", {})["application_closed"] = process_exit_code == 0
    validation["checks"]["process_exit_code_zero"] = process_exit_code == 0
    validation["checks"]["error_scan"] = scan["status"] == "PASS"
    validation["failed_checks"] = [
        name for name, passed in validation["checks"].items() if not bool(passed)
    ]
    validation["status"] = "PASS" if not validation["failed_checks"] else "FAIL"
    _write_json(validation_path, validation)
    environment["replay_process"]["process_exit_code"] = int(process_exit_code)
    environment["replay_process"]["application_closed"] = process_exit_code == 0
    environment["kit_logs"] = [str(path) for path in kit_logs]
    environment["finalized_utc"] = scan["finalized_utc"]
    _write_json(environment_path, environment)
    if validation["status"] != "PASS":
        raise RuntimeError(f"M6.4 finalization failed: {validation['failed_checks']}")
    return {"status": "PASS", "validation": validation, "error_scan": scan}


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize a completed Gate M6.4 replay process.")
    parser.add_argument("--replay-dir", required=True)
    parser.add_argument("--process-exit-code", required=True, type=int)
    args = parser.parse_args()
    result = finalize(args.replay_dir, process_exit_code=args.process_exit_code)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
