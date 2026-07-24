from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.project_paths import REGION_ARCHIVE_ROOT, region_archive_paths
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from planning.deposition_contract import (
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)
from planning.rule_based_full_region_path import (
    BASELINE_PHASES,
    SearchConfig,
    load_rule_based_full_region_plan,
    save_search_result,
    search_rule_based_baseline,
)


PART_ID = "plane_fixture_001"
REGION_ID = "region_001"
VALIDATION_FILENAME = "rule_based_full_region_validation.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the deterministic offline M6.1 u/v raster search and save the "
            "frozen full-region rule baseline. This command does not launch Isaac."
        )
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory (default: logs/gate_m6_<timestamp>/rule_based_plan).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device used only by the offline canonical deposition search.",
    )
    return parser


def _phase_runs(values: np.ndarray, label: str) -> int:
    mask = np.asarray(values) == label
    if not np.any(mask):
        return 0
    starts = mask & ~np.concatenate((np.array([False]), mask[:-1]))
    return int(np.count_nonzero(starts))


def _validate_and_write(output: Path, task, result) -> dict[str, object]:
    plan = result.plan
    loaded = load_rule_based_full_region_plan(output)
    safe_rows = [row for row in result.all_results if bool(row.get("safe_executable"))]
    axes_evaluated = {str(row["scan_axis"]) for row in result.all_results}
    spray_mask = np.asarray(plan.spray_request, dtype=bool)
    phases = np.asarray(plan.baseline_phase)
    lanes = np.asarray(plan.lane_index, dtype=np.int32)
    off_mask = phases != "spray_lane"
    active_lanes = sorted(int(value) for value in np.unique(lanes[spray_mask]))
    lane_run_counts = {
        str(lane): _phase_runs(spray_mask & (lanes == lane), True)
        for lane in active_lanes
    }

    checks = {
        "part_and_region": plan.metadata["part_id"] == PART_ID
        and plan.metadata["region_id"] == REGION_ID,
        "region_archive_hash": plan.metadata["region_archive_hash"] == task.region_archive_hash,
        "tcp_contract": plan.metadata["tcp_frame_schema_version"] == TCP_FRAME_SCHEMA_VERSION
        and plan.metadata["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH,
        "deposition_contract": plan.metadata["deposition_model_schema_version"]
        == DEPOSITION_MODEL_SCHEMA_VERSION
        and plan.metadata["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH,
        "both_scan_axes_evaluated": axes_evaluated == {"u_forward", "v_forward"},
        "safe_candidate_exists": bool(safe_rows),
        "best_is_first_ranked_safe_candidate": bool(result.top_ten)
        and str(result.top_ten[0]["plan_hash"]) == plan.plan_hash,
        "phase_vocabulary": set(str(value) for value in np.unique(phases)).issubset(
            set(BASELINE_PHASES)
        ),
        "all_off_phases_are_spray_off": not bool(np.any(spray_mask[off_mask])),
        "one_contiguous_spray_run_per_lane": bool(active_lanes)
        and all(count == 1 for count in lane_run_counts.values()),
        "lane_count_matches": len(active_lanes) == int(plan.metadata["lane_count"]),
        "ik_fk_limits": float(plan.metadata["fk_position_max_error_m"]) < 0.001
        and float(plan.metadata["fk_axis_max_error_deg"]) < 0.5,
        "diagnostic_labels_excluded_from_rl": plan.metadata["rl_observation_fields"] == []
        and plan.metadata["expert_waypoint_fields"] == [],
        "eligibility": plan.metadata["source"] == "rule_based"
        and plan.metadata["full_region_candidate"] is True
        and plan.metadata["eligible_for_global_planning"] is False
        and plan.metadata["eligible_as_rl_reference"] is False,
        "round_trip_plan_hash": loaded.plan_hash == plan.plan_hash,
        "round_trip_arrays": all(
            np.array_equal(getattr(loaded, name), getattr(plan, name))
            for name in (
                "absolute_joint_targets",
                "expected_tcp_positions",
                "expected_spray_axes",
                "surface_reference_points",
                "spray_request",
                "step_dt",
                "timestamps",
                "baseline_phase",
                "lane_index",
                "lane_centers",
            )
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    best = dict(result.top_ten[0])
    validation: dict[str, object] = {
        "status": status,
        "checks": checks,
        "search": {
            "coarse_count": int(result.metadata["coarse_count"]),
            "evaluated_count": int(result.metadata["evaluated_count"]),
            "valid_count": int(result.metadata["valid_count"]),
            "search_hash": str(result.metadata["search_hash"]),
            "axes_evaluated": sorted(axes_evaluated),
        },
        "selected_plan": {
            "plan_hash": plan.plan_hash,
            "scan_axis": plan.selected_scan_axis,
            "lane_count": int(plan.metadata["lane_count"]),
            "lane_spacing_m": float(plan.metadata["effective_lane_spacing_m"]),
            "edge_offset_m": float(plan.metadata["edge_offset_m"]),
            "scan_speed_m_per_s": float(plan.metadata["actual_scan_speed_m_per_s"]),
            "along_track_overshoot_m": float(plan.metadata["along_track_overshoot_m"]),
            "total_steps": int(plan.metadata["total_steps"]),
            "spray_steps": int(plan.metadata["spray_steps"]),
            "entry_id": plan.selected_entry,
            "exit_id": plan.selected_exit,
            "lane_spray_run_counts": lane_run_counts,
            "predicted_quality_hard_constraints_pass": bool(best["hard_constraints_pass"]),
            "predicted_target_coverage": float(best["target_coverage"]),
            "predicted_underpaint_ratio": float(best["underpaint_ratio"]),
            "predicted_overpaint_ratio": float(best["overpaint_ratio"]),
            "predicted_thickness_std": float(best["thickness_std"]),
        },
    }
    (output / VALIDATION_FILENAME).write_text(
        json.dumps(validation, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    manifest_path = output / "rule_based_full_region_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["validation"] = VALIDATION_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if status != "PASS":
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"M6.1 validation failed: {', '.join(failed)}")
    return validation


def main() -> None:
    args = _parser().parse_args()
    output = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT
        / "logs"
        / f"gate_m6_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        / "rule_based_plan"
    )
    if not output.is_absolute():
        output = PROJECT_ROOT / output

    part_path, region_path = region_archive_paths(PART_ID, REGION_ID)
    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id=PART_ID,
        region_id=REGION_ID,
    )
    config = SearchConfig()
    print(
        "[M6.1-SOURCE] "
        f"project_root={PROJECT_ROOT} part_path={part_path} region_path={region_path} "
        f"part_id={PART_ID} region_id={REGION_ID} "
        f"tcp_contract={TCP_FRAME_CONTRACT_HASH} "
        f"deposition_contract={DEPOSITION_MODEL_CONTRACT_HASH} device={args.device}"
    )
    result = search_rule_based_baseline(task, config=config, device=args.device)
    save_search_result(result, output)
    validation = _validate_and_write(output, task, result)
    selected = validation["selected_plan"]
    print(
        "[M6.1] validation=PASS "
        f"output={output.resolve()} search_hash={result.metadata['search_hash']} "
        f"plan_hash={result.plan.plan_hash} evaluated={result.metadata['evaluated_count']} "
        f"valid={result.metadata['valid_count']} scan_axis={selected['scan_axis']} "
        f"lanes={selected['lane_count']} spacing={selected['lane_spacing_m']:.9f} "
        f"edge_offset={selected['edge_offset_m']:.9f} "
        f"speed={selected['scan_speed_m_per_s']:.9f} steps={selected['total_steps']} "
        f"coverage={selected['predicted_target_coverage']:.9f} "
        f"underpaint={selected['predicted_underpaint_ratio']:.9f} "
        f"overpaint={selected['predicted_overpaint_ratio']:.9f}"
    )


if __name__ == "__main__":
    main()
