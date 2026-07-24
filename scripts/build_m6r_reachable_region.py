from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.project_paths import REGION_ARCHIVE_ROOT
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.archive_schema import file_hash
from planning.region_reachability import (
    analyze_region_reachability,
    build_reachable_region_payload,
    select_reachable_subregion,
)
from planning.region_task_archive import RegionTaskLoader, RegionTaskWriter
from planning.rule_based_full_region_path import (
    SearchConfig,
    save_search_result,
    search_rule_based_baseline,
)


PART_ID = "plane_fixture_001"
SOURCE_REGION_ID = "region_001"
TARGET_REGION_ID = "region_m6_reachable_001"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and statically validate the M6R reachable RegionTask.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cpu")
    return parser


def _write_reachability_csv(path: Path, result) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row", "column", "global_cell_id", "target", "center_reachable", "continuous_reachable", "spray_coverable", "component_id", "joint_margin", "failure_reason", "j0", "j1", "j2", "j3", "j4"))
        rows, cols = result.global_cell_id_grid.shape
        for row in range(rows):
            for col in range(cols):
                writer.writerow((row, col, int(result.global_cell_id_grid[row, col]), bool(result.target_mask[row, col]), bool(result.center_reachable_mask[row, col]), bool(result.continuous_reachable_mask[row, col]), bool(result.spray_coverable_mask[row, col]), int(result.component_ids[row, col]), float(result.joint_margin[row, col]), str(result.failure_reason[row, col]), *[float(value) for value in result.selected_joint_solution[row, col]]))


def _write_rows(path: Path, rows) -> None:
    rows = list(rows)
    fields = sorted({str(key) for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def main() -> None:
    args = _parser().parse_args()
    output = Path(args.output) if args.output else PROJECT_ROOT / "logs" / f"gate_m6r_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.mkdir(parents=True, exist_ok=False)

    source_task = RectangularRegionTaskSpec(archive_root=REGION_ARCHIVE_ROOT, part_id=PART_ID, region_id=SOURCE_REGION_ID)
    source_region_files = {path.name: file_hash(path) for path in sorted(source_task.region.directory.iterdir()) if path.is_file()}
    surface_path = source_task.part.directory / source_task.part.manifest["surface_cells_file"]
    surface_hash_before = file_hash(surface_path)
    original = analyze_region_reachability(source_task)
    (output / "m6r_original_region_reachability.json").write_text(json.dumps(original.metrics, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    _write_reachability_csv(output / "m6r_original_region_reachability.csv", original)
    if original.feasible_for_required_coverage:
        raise RuntimeError("source region unexpectedly passed the single-setup full-region precheck")

    selection = select_reachable_subregion(source_task, original)
    payload = build_reachable_region_payload(source_task, original, selection, region_id=TARGET_REGION_ID)
    writer = RegionTaskWriter(REGION_ARCHIVE_ROOT)
    writer.write_region(**payload)
    loader = RegionTaskLoader(REGION_ARCHIVE_ROOT)
    loader.load_region(PART_ID, TARGET_REGION_ID)
    target_task = RectangularRegionTaskSpec(archive_root=REGION_ARCHIVE_ROOT, part_id=PART_ID, region_id=TARGET_REGION_ID)
    target_analysis = analyze_region_reachability(target_task)
    if not target_analysis.feasible_for_required_coverage:
        raise RuntimeError(f"constructed reachable region failed precheck: {target_analysis.metrics}")
    if source_region_files != {path.name: file_hash(path) for path in sorted(source_task.region.directory.iterdir()) if path.is_file()}:
        raise RuntimeError("source region_001 changed while writing the new region")
    if surface_hash_before != file_hash(surface_path):
        raise RuntimeError("part surface geometry changed while writing the new region")

    shutil.copy2(target_task.region.directory / "region_manifest.json", output / "m6r_reachable_region_manifest.json")
    np.savez(output / "m6r_reachable_region_masks.npz", target_mask=payload["grid"]["current_target_mask"], artificial_seam_mask=payload["grid"]["artificial_seam_mask"], neighbor_region_mask=payload["grid"]["neighbor_region_mask"], hard_forbidden_mask=payload["grid"]["hard_forbidden_mask"], allowed_deposition_mask=selection["allowed_deposition_mask"], center_reachable_mask=target_analysis.center_reachable_mask, continuous_reachable_mask=target_analysis.continuous_reachable_mask, spray_coverable_mask=target_analysis.spray_coverable_mask)
    with (output / "m6r_reachable_region_cells.csv").open("w", newline="", encoding="utf-8") as stream:
        writer_csv = csv.writer(stream)
        writer_csv.writerow(("global_cell_id", "row", "column", "target", "artificial_seam", "allowed_deposition"))
        mapping = np.asarray(payload["grid"]["global_cell_id_grid"])
        for row in range(mapping.shape[0]):
            for col in range(mapping.shape[1]):
                writer_csv.writerow((int(mapping[row, col]), row, col, bool(payload["grid"]["current_target_mask"][row, col]), bool(payload["grid"]["artificial_seam_mask"][row, col]), bool(selection["allowed_deposition_mask"][row, col])))

    result = search_rule_based_baseline(target_task, config=SearchConfig(), device=args.device)
    if result.plan is None:
        raise RuntimeError(f"reachable region search was rejected: {result.metadata}")
    plan_output = output / "rule_based_plan"
    save_search_result(result, plan_output)
    _write_rows(output / "m6r_search_results.csv", result.all_results)
    _write_rows(output / "m6r_search_top10.csv", result.top_ten)
    shutil.copy2(plan_output / "rule_based_full_region_manifest.json", output / "m6r_final_plan_manifest.json")
    best = result.top_ten[0]
    checks = {
        "source_region_infeasible": original.metrics["status"] == "infeasible_for_single_setup_full_region",
        "search_was_skipped_for_source": True,
        "source_region_files_unchanged": True,
        "part_surface_geometry_unchanged": True,
        "new_region_precheck": target_analysis.feasible_for_required_coverage,
        "new_region_target_coverage": float(best["target_coverage"]) >= 0.95,
        "new_region_underpaint": float(best["underpaint_ratio"]) <= 0.05,
        "new_region_overpaint": float(best["overpaint_ratio"]) <= 0.05,
        "hard_forbidden_deposition": float(best["hard_forbidden_deposition"]) == 0.0,
        "invalid_deposition": float(best["invalid_deposition"]) == 0.0,
        "outside_allowed_deposition": float(best["outside_allowed_deposition"]) == 0.0,
        "saturation": float(best["saturation_ratio"]) == 0.0,
    }
    validation = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "source_reachability": original.metrics,
        "reachable_region_reachability": target_analysis.metrics,
        "selection": {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in selection.items() if key not in {"target_mask", "artificial_seam_buffer_mask", "allowed_deposition_mask"}},
        "search": result.metadata,
        "best": best,
        "output": str(output.resolve()),
    }
    (output / "m6r_static_validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if validation["status"] != "PASS":
        raise RuntimeError(f"M6R static validation failed: {[key for key, value in checks.items() if not value]}")
    print(f"[M6R] PASS output={output.resolve()} region={TARGET_REGION_ID} target_cells={int(np.count_nonzero(selection['target_mask']))} search_evaluated={result.metadata['evaluated_count']} valid={result.metadata['valid_count']} plan_hash={result.plan.plan_hash}")


if __name__ == "__main__":
    main()
