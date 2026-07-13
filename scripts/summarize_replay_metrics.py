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
        choices=("auto", "teacher", "bc", "ppo", "policy"),
        default="auto",
        help="Replay stage used to choose the next recommendation.",
    )
    parser.add_argument("--min_painted", type=float, default=90.0)
    parser.add_argument("--max_final_overpaint", type=float, default=0.6)
    parser.add_argument("--max_peak_footprint_outside", type=float, default=0.0)
    parser.add_argument("--max_peak_edge_high", type=float, default=4.0)
    parser.add_argument("--max_peak_edge_core_high", type=float, default=4.0)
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


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return list(reader)


def max_of(rows, key):
    return max((as_float(row, key) for row in rows), default=0.0)


def infer_stage(csv_path: Path, final_row):
    name = csv_path.name.lower()
    mode = str(final_row.get("mode", "")).upper()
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
    rows = read_rows(csv_path)
    if not rows:
        raise RuntimeError(f"No metric rows found: {csv_path}")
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
    if peak_edge_high > args.max_peak_edge_high:
        failures.append("edge_high")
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
        "cmd_invalid": len(cmd_invalid_rows),
        "phase": phase_ratio,
        "decision": "REVIEW" if failures else "PASS",
        "reasons": ",".join(failures),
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
        "cmd",
        "phase",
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
            str(row["cmd_invalid"]),
            f"{row['phase']:.3f}",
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
    rows = read_rows(csv_path)
    if not rows:
        raise RuntimeError(f"No metric rows found: {csv_path}")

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
    peak_footprint_outside_raw = max_of(rows, "footprint_outside")
    peak_footprint_outside_on = max_of(on_rows, "footprint_outside")
    peak_overpaint = max_of(rows, "overpaint")
    final_phase = as_int(final, "phase")
    phase_total = as_int(final, "phase_total")
    phase_ratio = final_phase / phase_total if phase_total > 0 else 0.0

    print(f"[INFO] CSV: {csv_path}")
    print(f"[INFO] Stage: {stage}")
    print(f"[INFO] Rows: {len(rows)}")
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
        print(
            "[BOTTLENECK_EDGE_CORE] "
            f"missed={worst_core_side}:{worst_core_value:.1f}% "
            f"corner_missed={as_float(final, 'corner_missed'):.1f}% "
            f"corner_high={as_float(final, 'corner_high'):.1f}% "
            f"corner_mean={as_float(final, 'corner_mean'):.3f}"
        )
    print(
        "[PEAK] "
        f"footprint_outside_on={peak_footprint_outside_on:.2f}% "
        f"footprint_outside_raw={peak_footprint_outside_raw:.2f}% "
        f"overpaint={peak_overpaint:.2f}% "
        f"edge_high={peak_edge_high:.2f}%"
        + (f" edge_core_high={peak_edge_core_high:.2f}%" if has_core_high else "")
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
    if peak_edge_high > args.max_peak_edge_high:
        failures.append(f"peak edge_high > {args.max_peak_edge_high:.1f}%")
    if has_core_high and peak_edge_core_high > args.max_peak_edge_core_high:
        failures.append(f"peak edge_core_high > {args.max_peak_edge_core_high:.1f}%")

    if failures:
        print("[DECISION] SAFETY_REVIEW_REQUIRED")
        for failure in failures:
            print(f"[REASON] {failure}")
        print("[NEXT] Tune the expert course or BC safety before PPO expansion.")
    else:
        for failure in borderline_failures:
            print(f"[BORDERLINE] {failure}")
        decision, next_step = passed_decision_for_stage(stage)
        print(f"[DECISION] {decision}")
        print(f"[NEXT] {next_step}")


if __name__ == "__main__":
    main()
