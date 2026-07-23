from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from envs.tool_frames import require_tcp_frame_physical_replay
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    deposition_model_metadata_from_mapping,
    require_deposition_model_exact_replay,
    require_matching_deposition_model_contracts,
)


ARCHIVE_JSON_NAMES = {
    "archive_manifest.json",
    "manifest.json",
    "part_manifest.json",
    "region_manifest.json",
    "selected_candidates.json",
}


def inspect_archive_json(path: Path) -> dict[str, object] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    metadata = deposition_model_metadata_from_mapping(payload)
    exact_allowed = True
    try:
        require_deposition_model_exact_replay(metadata)
    except ValueError:
        exact_allowed = False
    mix_allowed = True
    try:
        require_matching_deposition_model_contracts(
            CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata(), metadata
        )
    except ValueError:
        mix_allowed = False
    tcp_allowed = True
    try:
        require_tcp_frame_physical_replay(payload)
    except ValueError:
        tcp_allowed = False
    return {
        "archive_path": str(path.resolve()),
        "has_deposition_model_version": "deposition_model_schema_version" in payload,
        "detected_version": metadata["deposition_model_schema_version"],
        "detected_contract_hash": metadata["deposition_model_contract_hash"],
        "offline_metadata_inspection_allowed": True,
        "offline_exact_replay_allowed": exact_allowed,
        "physical_replay_allowed": exact_allowed and tcp_allowed,
        "mix_with_canonical_allowed": mix_allowed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for root in args.roots:
        for path in root.rglob("*.json"):
            if path.name not in ARCHIVE_JSON_NAMES:
                continue
            row = inspect_archive_json(path)
            if row is not None:
                rows.append(row)
    rows.sort(key=lambda item: str(item["archive_path"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = tuple(rows[0]) if rows else (
        "archive_path",
        "has_deposition_model_version",
        "detected_version",
        "detected_contract_hash",
        "offline_metadata_inspection_allowed",
        "offline_exact_replay_allowed",
        "physical_replay_allowed",
        "mix_with_canonical_allowed",
    )
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    canonical = sum(bool(row["mix_with_canonical_allowed"]) for row in rows)
    legacy = sum(not bool(row["has_deposition_model_version"]) for row in rows)
    print(
        f"archives={len(rows)} canonical_compatible={canonical} "
        f"legacy_unspecified={legacy} output={args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
