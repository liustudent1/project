from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from envs.tool_frames import (
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_SCHEMA_VERSION,
    tcp_frame_allows_physical_replay,
    tcp_frame_metadata_from_mapping,
)


MANIFEST_NAMES = {
    "manifest.json",
    "part_manifest.json",
    "region_manifest.json",
    "selected_candidates.json",
}


def _artifact_kind(path: Path) -> str:
    if path.name == "part_manifest.json":
        return "region_part"
    if path.name == "region_manifest.json":
        return "region"
    if path.name == "selected_candidates.json":
        return "global_plan"
    return "candidate"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output)
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()

    rows: list[dict[str, object]] = []
    for path in sorted(root.rglob("*.json")):
        if path.name not in MANIFEST_NAMES or path == output:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        # Generic manifest.json files unrelated to candidate archives are not
        # TCP-bearing planning artifacts.
        if path.name == "manifest.json" and not {
            "region_id",
            "candidate_id",
            "control_dt",
        }.issubset(data):
            continue
        has_version = "tcp_frame_schema_version" in data
        metadata = tcp_frame_metadata_from_mapping(data)
        physical = tcp_frame_allows_physical_replay(data)
        canonical = (
            metadata["tcp_frame_schema_version"] == TCP_FRAME_SCHEMA_VERSION
            and metadata["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH
        )
        rows.append(
            {
                "archive_path": str(path),
                "artifact_kind": _artifact_kind(path),
                "has_tcp_frame_version": has_version,
                "detected_version": metadata["tcp_frame_schema_version"],
                "detected_contract_hash": metadata["tcp_frame_contract_hash"],
                "offline_read_allowed": True,
                "physical_replay_allowed": physical,
                "mix_with_new_candidates_allowed": canonical,
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "archive_path",
        "artifact_kind",
        "has_tcp_frame_version",
        "detected_version",
        "detected_contract_hash",
        "offline_read_allowed",
        "physical_replay_allowed",
        "mix_with_new_candidates_allowed",
    )
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    canonical_count = sum(bool(row["mix_with_new_candidates_allowed"]) for row in rows)
    legacy_count = len(rows) - canonical_count
    print(
        f"[TCP-ARCHIVE-COMPAT] artifacts={len(rows)} canonical={canonical_count} "
        f"legacy_or_mismatch={legacy_count} output={output}"
    )


if __name__ == "__main__":
    main()
