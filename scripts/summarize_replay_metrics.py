"""Summarize replay CSV metrics and emit a simple go/no-go decision.

The terminal row alone can hide transient safety issues.  This script checks
both final quality and peak risk during the replay, especially footprint
outside and edge high-film values.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize exported play.py replay metrics.")
    parser.add_argument(
        "--csv",
        nargs="+",
        required=True,
        help="Path(s) to metrics CSV files exported by scripts/play.py.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Print a compact comparison table when multiple CSV files are provided.",
    )
    parser.add_argument(
        "--stage",
        choices=("auto", "teacher", "transfer_teacher", "transfer_policy", "bc", "ppo", "policy"),
        default="auto",
        help="Replay stage used to choose the next recommendation.",
    )
    parser.add_argument("--min_painted", type=float, default=90.0)
    parser.add_argument("--max_final_overpaint", type=float, default=0.6)
    parser.add_argument("--max_peak_footprint_outside", type=float, default=0.0)
    parser.add_argument(
        "--max_peak_edge_high",
        type=float,
        default=None,
        help="Optional legacy limit for edge film >1.0. Disabled by default because 1.0-1.25 is inside the target band.",
    )
    parser.add_argument(
        "--max_peak_edge_core_high",
        type=float,
        default=None,
        help="Optional legacy limit for core-edge film >1.0. Disabled by default.",
    )
    parser.add_argument("--max_peak_edge_overpaint", type=float, default=2.0)
    parser.add_argument("--max_peak_edge_core_overpaint", type=float, default=2.0)
    parser.add_argument("--max_final_seam_missed", type=float, default=15.0)
    parser.add_argument("--max_final_seam_overpaint", type=float, default=0.6)
    parser.add_argument(
        "--transfer_seam_overpaint_grace",
        type=float,
        default=0.05,
        help="Quantization grace in percentage points for zero-shot transfer seam overpaint.",
    )
    parser.add_argument("--max_final_edge_missed", type=float, default=38.0)
    parser.add_argument(
        "--max_final_edge_side_missed",
        type=float,
        default=40.0,
        help="Maximum allowed missed percentage on any single edge side.",
    )
    parser.add_argument(
        "--edge_decision_mode",
        choices=("auto", "full", "core"),
        default="auto",
        help="Use full edge bands or corner-excluded core edge bands for pass/fail decisions.",
    )
    parser.add_argument(
        "--max_final_edge_core_missed",
        type=float,
        default=40.0,
        help="Maximum allowed missed percentage on any single corner-excluded edge side.",
    )
    parser.add_argument(
        "--max_corner_missed",
        type=float,
        default=None,
        help="Optional corner missed threshold. By default corners are reported but do not fail the main pass.",
    )
    parser.add_argument(
        "--bc_borderline_edge_grace",
        type=float,
        default=1.0,
        help="For BC/policy replays, allow this many percentage points above final edge_missed before short PPO.",
    )
    parser.add_argument(
        "--bc_borderline_core_grace",
        type=float,
        default=2.0,
        help="For BC/policy replays, allow this many percentage points above worst core edge missed before short PPO.",
    )
    parser.add_argument("--min_phase_ratio", type=float, default=0.95)
    parser.add_argument("--max_cmd_invalid_ratio", type=float, default=0.05)
    return parser.parse_args()


def as_float(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def as_int(row, key, default=-1):
    try:
        return int(float(row.get(key, default)))
    except (TypeError, ValueError):
        return int(default)


def has_metric(row, key):
    value = row.get(key, "")
    return value not in ("", None)


def has_active_seam(row):
    keys = ("seam0_missed", "seam0_high", "seam0_overpaint", "seam0_mean", "seam0_max")
    return any(abs(as_float(row, key)) > 1e-8 for key in keys)


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return list(reader)


def split_episodes(rows):
    """Split appended replay CSV rows when the exported step counter resets."""
    if not rows:
        return []
    episodes = []
    start = 0
    for index in range(1, len(rows)):
        if as_int(rows[index], "step") < as_int(rows[index - 1], "step"):
            episodes.append(rows[start:index])
            start = index
    episodes.append(rows[start:])
    return episodes


def select_best_episode(rows):
    episodes = split_episodes(rows)
    if not episodes:
        return [], 0, 0

    def completion_key(item):
        index, episode = item
        final = episode[-1]
        phase_total = as_int(final, "phase_total")
        phase_ratio = as_int(final, "phase") / phase_total if phase_total > 0 else 0.0
        return phase_ratio, as_int(final, "phase"), index

    selected_index, selected = max(enumerate(episodes), key=completion_key)
    return selected, selected_index + 1, len(episodes)


def max_of(rows, key):
    return max((as_float(row, key) for row in rows), default=0.0)


def percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def tracking_edge_stats(rows, target_key, error_key, band_width=0.10):
    valid_rows = [
        row for row in rows
        if has_metric(row, target_key)
        and has_metric(row, error_key)
        and as_float(row, "expert_spray_action", -1.0) > 0.0
    ]
    if not valid_rows:
        return None
    targets = [as_float(row, target_key) for row in valid_rows]
    target_min = min(targets)
    target_max = max(targets)
    bands = {
        "min": [row for row in valid_rows if as_float(row, target_key) <= target_min + band_width],
        "max": [row for row in valid_rows if as_float(row, target_key) >= target_max - band_width],
    }
    result = {}
    for side, band_rows in bands.items():
        errors = [as_float(row, error_key) for row in band_rows]
        absolute = [abs(value) for value in errors]
        result[side] = {
            "count": len(errors),
            "signed_mean": sum(errors) / max(1, len(errors)),
            "mae": sum(absolute) / max(1, len(absolute)),
            "p90": percentile(absolute, 0.90),
        }
    return result


def infer_stage(csv_path: Path, final_row):
    name = csv_path.name.lower()
    mode = str(final_row.get("mode", "")).upper()
    if "frozen_policy" in name:
        return "transfer_policy"
    if "pure_teacher" in name or mode == "PURE_TEACHER":
        return "teacher"
    if "ppo" in name:
        return "ppo"
    if "bc" in name:
        return "bc"
    if mode == "POLICY_ONLY":
        return "policy"
    return "policy"


def passed_decision_for_stage(stage: str):
    if stage == "transfer_policy":
        return (
            "READY_FOR_NEXT_CURVATURE_OR_PARTITION_VALIDATION",
            "Freeze this zero-shot transfer result; do not run BC or PPO unless the transfer gate fails.",
        )
    if stage == "transfer_teacher":
        return (
            "READY_FOR_FROZEN_POLICY_TRANSFER",
            "Replay the frozen source-curvature policy on this course before any BC or PPO.",
        )
    if stage == "teacher":
        return (
            "READY_FOR_SAFE_BC_WARMUP",
            "Run safe BC warmup, then recheck policy-only replay before PPO.",
        )
    if stage == "ppo":
        return (
            "READY_FOR_NEXT_CURVATURE_VALIDATION",
            "Freeze this candidate and validate the next curvature/partition course.",
        )
    return (
        "READY_FOR_SHORT_PPO",
        "Run a short low-learning-rate PPO polish and recheck policy-only replay.",
    )


def summarize_for_compare(args, csv_path: Path):
    all_rows = read_rows(csv_path)
    if not all_rows:
        raise RuntimeError(f"No metric rows found: {csv_path}")
    rows, selected_episode, episode_count = select_best_episode(all_rows)
    final = rows[-1]
    stage = infer_stage(csv_path, final) if args.stage == "auto" else args.stage
    on_rows = [row for row in rows if row.get("spray") == "ON"]
    cmd_invalid_rows = [row for row in rows if row.get("spray") == "CMD_INVALID"]
    edge_missed = {
        "u-": as_float(final, "edge_u_min_missed"),
        "u+": as_float(final, "edge_u_max_missed"),
        "v-": as_float(final, "edge_v_min_missed"),
        "v+": as_float(final, "edge_v_max_missed"),
    }
    edge_high = {
        "u-": as_float(final, "edge_u_min_high"),
        "u+": as_float(final, "edge_u_max_high"),
        "v-": as_float(final, "edge_v_min_high"),
        "v+": as_float(final, "edge_v_max_high"),
    }
    core_missed = {}
    if has_metric(final, "edge_u_min_core_missed"):
        core_missed = {
            "u-": as_float(final, "edge_u_min_core_missed"),
            "u+": as_float(final, "edge_u_max_core_missed"),
            "v-": as_float(final, "edge_v_min_core_missed"),
            "v+": as_float(final, "edge_v_max_core_missed"),
        }
    worst_edge_side, worst_edge_value = max(edge_missed.items(), key=lambda item: item[1])
    worst_high_side, worst_high_value = max(edge_high.items(), key=lambda item: item[1])
    if core_missed:
        worst_core_side, worst_core_value = max(core_missed.items(), key=lambda item: item[1])
    else:
        worst_core_side, worst_core_value = worst_edge_side, worst_edge_value
    final_phase = as_int(final, "phase")
    phase_total = as_int(final, "phase_total")
    phase_ratio = final_phase / phase_total if phase_total > 0 else 0.0
    peak_footprint_outside_on = max_of(on_rows, "footprint_outside")
    peak_edge_high = max(max_of(rows, key) for key in [
        "edge_u_min_high",
        "edge_u_max_high",
        "edge_v_min_high",
        "edge_v_max_high",
    ])
    edge_overpaint_keys = [
        "edge_u_min_overpaint",
        "edge_u_max_overpaint",
        "edge_v_min_overpaint",
        "edge_v_max_overpaint",
    ]
    core_overpaint_keys = [
        "edge_u_min_core_overpaint",
        "edge_u_max_core_overpaint",
        "edge_v_min_core_overpaint",
        "edge_v_max_core_overpaint",
    ]
    peak_edge_overpaint = max(max_of(rows, key) for key in edge_overpaint_keys)
    has_core_overpaint = any(has_metric(final, key) for key in core_overpaint_keys)
    peak_edge_core_overpaint = (
        max(max_of(rows, key) for key in core_overpaint_keys) if has_core_overpaint else 0.0
    )
    active_seam = has_active_seam(final)
    failures = []
    if as_float(final, "painted") < args.min_painted:
        failures.append("painted")
    if as_float(final, "overpaint") > args.max_final_overpaint:
        failures.append("overpaint")
    if as_float(final, "edge_missed") > args.max_final_edge_missed:
        failures.append("edge")
    if worst_core_value > args.max_final_edge_core_missed:
        failures.append(f"core:{worst_core_side}")
    if phase_ratio < args.min_phase_ratio:
        failures.append("phase")
    if len(cmd_invalid_rows) / max(1, len(rows)) > args.max_cmd_invalid_ratio:
        failures.append("cmd")
    if peak_footprint_outside_on > args.max_peak_footprint_outside:
        failures.append("outside")
    if args.max_peak_edge_high is not None and peak_edge_high > args.max_peak_edge_high:
        failures.append("edge_high")
    if peak_edge_overpaint > args.max_peak_edge_overpaint:
        failures.append("edge_overpaint")
    if has_core_overpaint and peak_edge_core_overpaint > args.max_peak_edge_core_overpaint:
        failures.append("edge_core_overpaint")
    if active_seam and as_float(final, "seam0_missed") > args.max_final_seam_missed:
        failures.append("seam_missed")
    seam_excess = as_float(final, "seam0_overpaint") - args.max_final_seam_overpaint
    seam_borderline = False
    if active_seam and seam_excess > 0.0:
        if stage == "transfer_policy" and seam_excess <= args.transfer_seam_overpaint_grace:
            seam_borderline = True
        else:
            failures.append("seam_overpaint")
    return {
        "csv": csv_path.name,
        "stage": stage,
        "painted": as_float(final, "painted"),
        "overpaint": as_float(final, "overpaint"),
        "edge_missed": as_float(final, "edge_missed"),
        "worst_edge": f"{worst_edge_side}:{worst_edge_value:.1f}",
        "worst_core": f"{worst_core_side}:{worst_core_value:.1f}",
        "corner_missed": as_float(final, "corner_missed"),
        "peak_outside": peak_footprint_outside_on,
        "peak_edge_high": peak_edge_high,
        "peak_edge_overpaint": peak_edge_overpaint,
        "peak_edge_core_overpaint": peak_edge_core_overpaint,
        "seam_missed": as_float(final, "seam0_missed") if active_seam else 0.0,
        "seam_overpaint": as_float(final, "seam0_overpaint") if active_seam else 0.0,
        "cmd_invalid": len(cmd_invalid_rows),
        "phase": phase_ratio,
        "episode": f"{selected_episode}/{episode_count}",
        "decision": "REVIEW" if failures else "PASS",
        "reasons": ",".join(failures or (["borderline:seam_overpaint"] if seam_borderline else [])),
    }


def print_compare(args, csv_paths):
    summaries = [summarize_for_compare(args, path) for path in csv_paths]
    headers = [
        "csv",
        "stage",
        "painted",
        "over",
        "edge",
        "worst_edge",
        "worst_core",
        "corner",
        "outside",
        "edge_high",
        "edge_over",
        "core_over",
        "seam_missed",
        "seam_over",
        "cmd",
        "phase",
        "episode",
        "decision",
        "reasons",
    ]
    print(",".join(headers))
    for row in summaries:
        values = [
            row["csv"],
            row["stage"],
            f"{row['painted']:.2f}",
            f"{row['overpaint']:.2f}",
            f"{row['edge_missed']:.2f}",
            row["worst_edge"],
            row["worst_core"],
            f"{row['corner_missed']:.1f}",
            f"{row['peak_outside']:.2f}",
            f"{row['peak_edge_high']:.2f}",
            f"{row['peak_edge_overpaint']:.2f}",
            f"{row['peak_edge_core_overpaint']:.2f}",
            f"{row['seam_missed']:.2f}",
            f"{row['seam_overpaint']:.2f}",
            str(row["cmd_invalid"]),
            f"{row['phase']:.3f}",
            row["episode"],
            row["decision"],
            row["reasons"],
        ]
        print(",".join(values))


def main():
    args = parse_args()
    csv_paths = [Path(path) for path in args.csv]
    if args.compare or len(csv_paths) > 1:
        print_compare(args, csv_paths)
        return

    csv_path = csv_paths[0]
    all_rows = read_rows(csv_path)
    if not all_rows:
        raise RuntimeError(f"No metric rows found: {csv_path}")
    rows, selected_episode, episode_count = select_best_episode(all_rows)

    final = rows[-1]
    stage = infer_stage(csv_path, final) if args.stage == "auto" else args.stage
    edge_high_keys = [
        "edge_u_min_high",
        "edge_u_max_high",
        "edge_v_min_high",
        "edge_v_max_high",
    ]
    on_rows = [row for row in rows if row.get("spray") == "ON"]
    cmd_invalid_rows = [row for row in rows if row.get("spray") == "CMD_INVALID"]
    peak_edge_high = max(max_of(rows, key) for key in edge_high_keys)
    core_high_keys = [
        "edge_u_min_core_high",
        "edge_u_max_core_high",
        "edge_v_min_core_high",
        "edge_v_max_core_high",
    ]
    has_core_high = any(has_metric(final, key) for key in core_high_keys)
    peak_edge_core_high = max(max_of(rows, key) for key in core_high_keys) if has_core_high else 0.0
    edge_overpaint_keys = [
        "edge_u_min_overpaint",
        "edge_u_max_overpaint",
        "edge_v_min_overpaint",
        "edge_v_max_overpaint",
    ]
    core_overpaint_keys = [
        "edge_u_min_core_overpaint",
        "edge_u_max_core_overpaint",
        "edge_v_min_core_overpaint",
        "edge_v_max_core_overpaint",
    ]
    peak_edge_overpaint = max(max_of(rows, key) for key in edge_overpaint_keys)
    has_core_overpaint = any(has_metric(final, key) for key in core_overpaint_keys)
    peak_edge_core_overpaint = (
        max(max_of(rows, key) for key in core_overpaint_keys) if has_core_overpaint else 0.0
    )
    active_seam = has_active_seam(final)
    peak_seam_high = max_of(rows, "seam0_high") if active_seam else 0.0
    peak_seam_overpaint = max_of(rows, "seam0_overpaint") if active_seam else 0.0
    peak_footprint_outside_raw = max_of(rows, "footprint_outside")
    peak_footprint_outside_on = max_of(on_rows, "footprint_outside")
    peak_overpaint = max_of(rows, "overpaint")
    final_phase = as_int(final, "phase")
    phase_total = as_int(final, "phase_total")
    phase_ratio = final_phase / phase_total if phase_total > 0 else 0.0

    print(f"[INFO] CSV: {csv_path}")
    print(f"[INFO] Stage: {stage}")
    print(f"[INFO] Rows: {len(rows)} selected from {len(all_rows)}")
    if episode_count > 1:
        print(f"[INFO] Episodes: {episode_count}; selected={selected_episode} (highest phase completion)")
    print(f"[INFO] Spray rows: ON={len(on_rows)} CMD_INVALID={len(cmd_invalid_rows)}")
    print(f"[FINAL] step={as_int(final, 'step')} phase={final_phase}/{phase_total} ({phase_ratio:.3f})")
    print(
        "[FINAL] "
        f"painted={as_float(final, 'painted'):.2f}% "
        f"overpaint={as_float(final, 'overpaint'):.2f}% "
        f"edge_missed={as_float(final, 'edge_missed'):.2f}% "
        f"mean/max={as_float(final, 'mean_film'):.3f}/{as_float(final, 'max_film'):.3f}"
    )
    print(
        "[FINAL_EDGE] "
        f"missed u-/u+/v-/v+="
        f"{as_float(final, 'edge_u_min_missed'):.1f}/"
        f"{as_float(final, 'edge_u_max_missed'):.1f}/"
        f"{as_float(final, 'edge_v_min_missed'):.1f}/"
        f"{as_float(final, 'edge_v_max_missed'):.1f}%"
    )
    print(
        "[FINAL_EDGE] "
        f"high u-/u+/v-/v+="
        f"{as_float(final, 'edge_u_min_high'):.1f}/"
        f"{as_float(final, 'edge_u_max_high'):.1f}/"
        f"{as_float(final, 'edge_v_min_high'):.1f}/"
        f"{as_float(final, 'edge_v_max_high'):.1f}%"
    )
    print(
        "[FINAL_EDGE] "
        f"overpaint u-/u+/v-/v+="
        f"{as_float(final, 'edge_u_min_overpaint'):.1f}/"
        f"{as_float(final, 'edge_u_max_overpaint'):.1f}/"
        f"{as_float(final, 'edge_v_min_overpaint'):.1f}/"
        f"{as_float(final, 'edge_v_max_overpaint'):.1f}%"
    )
    edge_missed = {
        "u-": as_float(final, "edge_u_min_missed"),
        "u+": as_float(final, "edge_u_max_missed"),
        "v-": as_float(final, "edge_v_min_missed"),
        "v+": as_float(final, "edge_v_max_missed"),
    }
    edge_high = {
        "u-": as_float(final, "edge_u_min_high"),
        "u+": as_float(final, "edge_u_max_high"),
        "v-": as_float(final, "edge_v_min_high"),
        "v+": as_float(final, "edge_v_max_high"),
    }
    worst_missed_side, worst_missed_value = max(edge_missed.items(), key=lambda item: item[1])
    worst_high_side, worst_high_value = max(edge_high.items(), key=lambda item: item[1])
    print(
        "[BOTTLENECK_EDGE] "
        f"missed={worst_missed_side}:{worst_missed_value:.1f}% "
        f"high={worst_high_side}:{worst_high_value:.1f}%"
    )
    core_missed = {}
    worst_core_side = None
    worst_core_value = None
    if has_metric(final, "edge_u_min_core_missed"):
        core_missed = {
            "u-": as_float(final, "edge_u_min_core_missed"),
            "u+": as_float(final, "edge_u_max_core_missed"),
            "v-": as_float(final, "edge_v_min_core_missed"),
            "v+": as_float(final, "edge_v_max_core_missed"),
        }
        core_high = {
            "u-": as_float(final, "edge_u_min_core_high"),
            "u+": as_float(final, "edge_u_max_core_high"),
            "v-": as_float(final, "edge_v_min_core_high"),
            "v+": as_float(final, "edge_v_max_core_high"),
        }
        core_overpaint = {
            "u-": as_float(final, "edge_u_min_core_overpaint"),
            "u+": as_float(final, "edge_u_max_core_overpaint"),
            "v-": as_float(final, "edge_v_min_core_overpaint"),
            "v+": as_float(final, "edge_v_max_core_overpaint"),
        }
        core_mean = {
            "u-": as_float(final, "edge_u_min_core_mean"),
            "u+": as_float(final, "edge_u_max_core_mean"),
            "v-": as_float(final, "edge_v_min_core_mean"),
            "v+": as_float(final, "edge_v_max_core_mean"),
        }
        worst_core_side, worst_core_value = max(core_missed.items(), key=lambda item: item[1])
        print(
            "[FINAL_EDGE_CORE] "
            f"missed u-/u+/v-/v+="
            f"{core_missed['u-']:.1f}/{core_missed['u+']:.1f}/"
            f"{core_missed['v-']:.1f}/{core_missed['v+']:.1f}%"
        )
        print(
            "[FINAL_EDGE_CORE] "
            f"mean u-/u+/v-/v+="
            f"{core_mean['u-']:.3f}/{core_mean['u+']:.3f}/"
            f"{core_mean['v-']:.3f}/{core_mean['v+']:.3f} "
            f"high={core_high['u-']:.1f}/{core_high['u+']:.1f}/"
            f"{core_high['v-']:.1f}/{core_high['v+']:.1f}%"
        )
        if has_core_overpaint:
            print(
                "[FINAL_EDGE_CORE] "
                f"overpaint u-/u+/v-/v+="
                f"{core_overpaint['u-']:.1f}/{core_overpaint['u+']:.1f}/"
                f"{core_overpaint['v-']:.1f}/{core_overpaint['v+']:.1f}%"
            )
        print(
            "[BOTTLENECK_EDGE_CORE] "
            f"missed={worst_core_side}:{worst_core_value:.1f}% "
            f"corner_missed={as_float(final, 'corner_missed'):.1f}% "
            f"corner_high={as_float(final, 'corner_high'):.1f}% "
            f"corner_mean={as_float(final, 'corner_mean'):.3f}"
        )
    if active_seam:
        seam_cells = as_int(final, "seam0_cells", 0)
        seam_overpaint_cells = as_int(final, "seam0_overpaint_cells", 0)
        cell_suffix = (
            f" cells={seam_overpaint_cells}/{seam_cells}"
            if seam_cells > 0
            else ""
        )
        print(
            "[FINAL_SEAM0] "
            f"missed={as_float(final, 'seam0_missed'):.2f}% "
            f"above_nominal={as_float(final, 'seam0_high'):.2f}% "
            f"overpaint={as_float(final, 'seam0_overpaint'):.2f}% "
            f"mean/max={as_float(final, 'seam0_mean'):.3f}/{as_float(final, 'seam0_max'):.3f}"
            f"{cell_suffix}"
        )
    print(
        "[PEAK] "
        f"footprint_outside_on={peak_footprint_outside_on:.2f}% "
        f"footprint_outside_raw={peak_footprint_outside_raw:.2f}% "
        f"overpaint={peak_overpaint:.2f}% "
        f"edge_above_nominal={peak_edge_high:.2f}% "
        f"edge_overpaint={peak_edge_overpaint:.2f}%"
        + (f" edge_core_above_nominal={peak_edge_core_high:.2f}%" if has_core_high else "")
        + (f" edge_core_overpaint={peak_edge_core_overpaint:.2f}%" if has_core_overpaint else "")
        + (f" seam0_above_nominal={peak_seam_high:.2f}%" if active_seam else "")
        + (f" seam0_overpaint={peak_seam_overpaint:.2f}%" if active_seam else "")
    )
    if has_metric(final, "track_u_error_m"):
        u_tracking = tracking_edge_stats(rows, "target_u_m", "track_u_error_m")
        v_tracking = tracking_edge_stats(rows, "target_v_m", "track_v_error_m")
        if u_tracking is not None:
            print(
                "[TRACK_U_MM] "
                f"u- mean/mae/p90={u_tracking['min']['signed_mean'] * 1000.0:.1f}/"
                f"{u_tracking['min']['mae'] * 1000.0:.1f}/{u_tracking['min']['p90'] * 1000.0:.1f} "
                f"u+ mean/mae/p90={u_tracking['max']['signed_mean'] * 1000.0:.1f}/"
                f"{u_tracking['max']['mae'] * 1000.0:.1f}/{u_tracking['max']['p90'] * 1000.0:.1f}"
            )
        if v_tracking is not None:
            print(
                "[TRACK_V_MM] "
                f"v- mean/mae/p90={v_tracking['min']['signed_mean'] * 1000.0:.1f}/"
                f"{v_tracking['min']['mae'] * 1000.0:.1f}/{v_tracking['min']['p90'] * 1000.0:.1f} "
                f"v+ mean/mae/p90={v_tracking['max']['signed_mean'] * 1000.0:.1f}/"
                f"{v_tracking['max']['mae'] * 1000.0:.1f}/{v_tracking['max']['p90'] * 1000.0:.1f}"
            )

    failures = []
    borderline_failures = []
    if as_float(final, "painted") < args.min_painted:
        failures.append(f"final painted < {args.min_painted:.1f}%")
    if as_float(final, "overpaint") > args.max_final_overpaint:
        failures.append(f"final overpaint > {args.max_final_overpaint:.1f}%")
    edge_missed_excess = as_float(final, "edge_missed") - args.max_final_edge_missed
    if edge_missed_excess > 0.0:
        message = f"final edge_missed > {args.max_final_edge_missed:.1f}%"
        if stage in ("bc", "policy") and edge_missed_excess <= args.bc_borderline_edge_grace:
            borderline_failures.append(message)
        else:
            failures.append(message)
    use_core_edge = args.edge_decision_mode == "core" or (
        args.edge_decision_mode == "auto" and bool(core_missed)
    )
    if use_core_edge and worst_core_value is not None:
        core_excess = worst_core_value - args.max_final_edge_core_missed
        if core_excess > 0.0:
            message = f"worst core edge side missed {worst_core_side} > {args.max_final_edge_core_missed:.1f}%"
            if stage in ("bc", "policy") and core_excess <= args.bc_borderline_core_grace:
                borderline_failures.append(message)
            else:
                failures.append(message)
    elif worst_missed_value > args.max_final_edge_side_missed:
        failures.append(
            f"worst edge side missed {worst_missed_side} > {args.max_final_edge_side_missed:.1f}%"
        )
    if args.max_corner_missed is not None and has_metric(final, "corner_missed"):
        if as_float(final, "corner_missed") > args.max_corner_missed:
            failures.append(f"corner_missed > {args.max_corner_missed:.1f}%")
    if phase_ratio < args.min_phase_ratio:
        failures.append(f"replay incomplete: phase ratio < {args.min_phase_ratio:.2f}")
    cmd_invalid_ratio = len(cmd_invalid_rows) / max(1, len(rows))
    if cmd_invalid_ratio > args.max_cmd_invalid_ratio:
        failures.append(f"CMD_INVALID row ratio > {args.max_cmd_invalid_ratio:.2f}")
    if peak_footprint_outside_on > args.max_peak_footprint_outside:
        failures.append(f"peak footprint_outside_on > {args.max_peak_footprint_outside:.1f}%")
    if args.max_peak_edge_high is not None and peak_edge_high > args.max_peak_edge_high:
        failures.append(f"peak edge_high > {args.max_peak_edge_high:.1f}%")
    if (
        args.max_peak_edge_core_high is not None
        and has_core_high
        and peak_edge_core_high > args.max_peak_edge_core_high
    ):
        failures.append(f"peak edge_core_high > {args.max_peak_edge_core_high:.1f}%")
    if peak_edge_overpaint > args.max_peak_edge_overpaint:
        failures.append(f"peak edge_overpaint > {args.max_peak_edge_overpaint:.1f}%")
    if has_core_overpaint and peak_edge_core_overpaint > args.max_peak_edge_core_overpaint:
        failures.append(
            f"peak edge_core_overpaint > {args.max_peak_edge_core_overpaint:.1f}%"
        )
    if active_seam and as_float(final, "seam0_missed") > args.max_final_seam_missed:
        failures.append(f"final seam0_missed > {args.max_final_seam_missed:.1f}%")
    seam_excess = as_float(final, "seam0_overpaint") - args.max_final_seam_overpaint
    if active_seam and seam_excess > 0.0:
        message = f"final seam0_overpaint > {args.max_final_seam_overpaint:.1f}%"
        if stage == "transfer_policy" and seam_excess <= args.transfer_seam_overpaint_grace:
            borderline_failures.append(
                f"{message} within {args.transfer_seam_overpaint_grace:.2f} pp grid-quantization grace"
            )
        else:
            failures.append(message)

    if failures:
        print("[DECISION] SAFETY_REVIEW_REQUIRED")
        for failure in failures:
            print(f"[REASON] {failure}")
        print("[NEXT] Tune the expert course or BC safety before PPO expansion.")
    else:
        for failure in borderline_failures:
            print(f"[BORDERLINE] {failure}")
        if borderline_failures and stage in ("bc", "policy"):
            decision = "BORDERLINE_POLICY_REVIEW"
            next_step = (
                "Compare the teacher-policy gap and visual film pattern; "
                "prefer targeted BC or process tuning before PPO."
            )
        else:
            decision, next_step = passed_decision_for_stage(stage)
        print(f"[DECISION] {decision}")
        print(f"[NEXT] {next_step}")


if __name__ == "__main__":
    main()
