from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from planning.full_region_replay_archive import (
    FullRegionReplayArchiveWriter,
    audit_m63b_authoritative_source,
    load_full_region_replay_archive,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build immutable Gate M6.4 full-region replay archive.")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    source = Path(args.source_dir).resolve()
    output = Path(args.output_dir).resolve()
    if PROJECT_ROOT not in source.parents or PROJECT_ROOT not in output.parents:
        raise ValueError("M6.4 source/output must remain inside migration project")
    audit = audit_m63b_authoritative_source(source)
    directory = FullRegionReplayArchiveWriter(output).write(source)
    loaded = load_full_region_replay_archive(directory)
    result = {
        "status": "PASS",
        "source_audit": audit,
        "archive_directory": str(directory),
        "archive_schema_version": loaded.manifest["archive_schema_version"],
        "archive_hash": loaded.archive_hash,
        "execution_replay_contract_hash": loaded.execution_contract.contract_hash,
        "physical_replay_allowed": True,
        "global_planning_allowed": False,
        "rl_reference_allowed": False,
        "m7_started": False,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
