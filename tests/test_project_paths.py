from __future__ import annotations

from pathlib import Path

from envs.project_paths import (
    PLANNING_DATA_ROOT,
    PROJECT_ROOT,
    REGION_ARCHIVE_ROOT,
    ROBOT_USD_PATH,
    region_archive_paths,
)


EXPECTED_PROJECT_ROOT = Path(r"D:\arm_project_isaac601_migration")


def test_migration_project_root_and_required_assets_are_local() -> None:
    assert PROJECT_ROOT == EXPECTED_PROJECT_ROOT
    assert PLANNING_DATA_ROOT == PROJECT_ROOT / "planning_data"
    assert REGION_ARCHIVE_ROOT == PLANNING_DATA_ROOT / "parts"
    assert ROBOT_USD_PATH.is_file()
    assert PROJECT_ROOT in ROBOT_USD_PATH.parents


def test_region_paths_resolve_below_migration_copy() -> None:
    part_path, region_path = region_archive_paths("plane_fixture_001", "region_001")
    assert part_path.is_dir()
    assert region_path.is_dir()
    assert PROJECT_ROOT in part_path.parents
    assert PROJECT_ROOT in region_path.parents
    assert not str(part_path).startswith("D:\\arm_project\\")
