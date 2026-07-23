"""Canonical paths for the isolated Isaac Sim 6.0.1 migration copy."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLANNING_DATA_ROOT = PROJECT_ROOT / "planning_data"
REGION_ARCHIVE_ROOT = PLANNING_DATA_ROOT / "parts"
ROBOT_USD_PATH = (
    PROJECT_ROOT
    / "source"
    / "arm_project"
    / "arm_project"
    / "robots"
    / "moxing2"
    / "PRO.usd"
)


def region_archive_paths(part_id: str, region_id: str) -> tuple[Path, Path]:
    """Return the part and region directories below this migration copy."""

    part_path = REGION_ARCHIVE_ROOT / str(part_id)
    region_path = part_path / "regions" / str(region_id)
    return part_path, region_path
