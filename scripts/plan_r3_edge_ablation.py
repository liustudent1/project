"""Emit R3 pure-teacher edge-process ablation commands.

This script does not run Isaac Lab.  It prints a reproducible command sheet for
the R3 edge-process study so the expensive simulation remains user-controlled.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Variant:
    key: str
    title: str
    output: str
    notes: str
    course_args: tuple[str, ...]
    episode_length_s: float | None = None


def parse_args():
    parser = argparse.ArgumentParser(description="Plan R3 edge ablation commands.")
    parser.add_argument("--conda", default=r"D:\miniconda\Scripts\conda.exe")
    parser.add_argument("--env", default="env_isaaclab")
    parser.add_argument("--isaaclab", default=r"D:\IsaacLab\isaaclab.bat")
    parser.add_argument("--checkpoint", default=r"D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt")
    parser.add_argument("--paint_deposit_rate", type=float, default=0.0408)
    parser.add_argument("--episode_length_s", type=float, default=64.0)
    parser.add_argument("--metrics_interval", type=int, default=10)
    parser.add_argument("--edge_metric_band_fraction", type=float, default=0.08)
    parser.add_argument(
        "--footprint_containment_margin",
        type=float,
        default=0.0,
        help="Extra containment margin used by play.py. Keep 0 for course-ablation so path clearance is tested directly.",
    )
    parser.add_argument(
        "--output",
        default="docs/r3_edge_ablation_commands_20260713.md",
        help="Markdown file to write. Use '-' to print only.",
    )
    return parser.parse_args()


def command_prefix(args):
    return f'& "{args.conda}" run --no-capture-output -n {args.env} "{args.isaaclab}" -p'


def base_course_args(output: str):
    return [
        "scripts\\generate_curved_surface_course.py",
        "--output", output,
        "--radius", "3.0",
        "--rows", "13",
        "--margin_mode", "footprint",
        "--footprint_margin_clearance", "0.001",
        "--total_steps", "2835",
        "--target_spray_speed", "0.4236",
        "--line_profile", "uniform",
        "--entry_hold_steps", "40",
        "--turn_steps", "14",
        "--turn_spray_mode", "edge_on",
        "--terminal_off_steps", "80",
    ]


def variants():
    base = "curved_surfaces/cylinder_r3_mid_rows13_ablation"
    return [
        Variant(
            "A",
            "current_baseline",
            f"{base}_A_current_baseline_v1",
            "当前 R3 单次 raster 基线：footprint margin 0.001，转弯保持 edge_on。",
            tuple(),
        ),
        Variant(
            "B",
            "zero_clearance",
            f"{base}_B_zero_clearance_v1",
            "将 footprint clearance 降到 0，观察边缘覆盖提升与越界/厚涂风险。",
            ("--footprint_margin_clearance", "0.000"),
        ),
        Variant(
            "C",
            "edge_slow_profile",
            f"{base}_C_edge_slow_profile_v1",
            "不加补喷 pass，只在主 raster 行端减速，分离速度/驻留对边缘膜厚的影响。",
            ("--line_profile", "smoothstep_edge_slow"),
        ),
        Variant(
            "D",
            "turn_spray_off",
            f"{base}_D_turn_spray_off_v1",
            "转弯关枪，对照开关枪边界是否造成边缘/角点漏喷。",
            ("--turn_spray_mode", "off"),
        ),
        Variant(
            "E",
            "u_edge_fast_pass",
            f"{base}_E_u_edge_fast_pass_v1",
            "主 raster 后追加左右边快速补喷，验证 u 边补喷收益与过厚风险。",
            (
                "--edge_pass_repeats", "1",
                "--edge_pass_axes", "u",
                "--edge_pass_sides", "left,right",
                "--edge_pass_speed_scale", "4.0",
            ),
            76.0,
        ),
        Variant(
            "F",
            "all_edge_fast_pass",
            f"{base}_F_all_edge_fast_pass_v1",
            "主 raster 后追加四边快速补喷，验证完整边界补喷是否引入不可接受厚涂。",
            (
                "--edge_pass_repeats", "1",
                "--edge_pass_axes", "both",
                "--edge_pass_sides", "left,right,top,bottom",
                "--edge_pass_speed_scale", "4.0",
            ),
            76.0,
        ),
        Variant(
            "G",
            "turn_pulse_50",
            f"{base}_G_turn_pulse_50_v1",
            "A 基线上仅在每次侧边转弯的中间 50% 步数开枪，降低行端重复沉积。",
            (
                "--turn_spray_mode", "edge_pulse",
                "--turn_spray_fraction", "0.50",
            ),
        ),
        Variant(
            "H",
            "turn_pulse_75",
            f"{base}_H_turn_pulse_75_v1",
            "A 基线上仅在每次侧边转弯的中间 75% 步数开枪，保留更多侧边覆盖。",
            (
                "--turn_spray_mode", "edge_pulse",
                "--turn_spray_fraction", "0.75",
            ),
        ),
    ]


def replace_arg(tokens: list[str], key: str, value: str):
    if key in tokens:
        idx = tokens.index(key)
        tokens[idx + 1] = value
    else:
        tokens.extend([key, value])


def build_course_command(args, variant: Variant):
    tokens = base_course_args(variant.output)
    extra = list(variant.course_args)
    for idx in range(0, len(extra), 2):
        replace_arg(tokens, extra[idx], extra[idx + 1])
    return " ".join([command_prefix(args), *tokens])


def build_convert_command(args, variant: Variant):
    return " ".join([
        command_prefix(args),
        "vision\\convert_obj_to_usd.py",
        "--block",
        variant.output,
        "--headless",
    ])


def csv_name(variant: Variant):
    return f"logs\\replay_metrics\\r3_edge_ablation_{variant.key}_{variant.title}_pure_teacher.csv"


def build_play_command(args, variant: Variant):
    episode_length_s = variant.episode_length_s or args.episode_length_s
    return " ".join([
        command_prefix(args),
        "scripts\\play.py",
        "--block",
        variant.output,
        "--checkpoint",
        f'"{args.checkpoint}"',
        "--episode_length_s",
        f"{episode_length_s:.1f}",
        "--enable_phase_tracking",
        "--phase_max_stall_steps",
        "12",
        "--speed_compensated_deposit",
        "--enable_surface_geometry_obs",
        "--disable_invalid_spray_termination",
        "--expert_action_blend",
        "1.0",
        "--paint_deposit_rate",
        f"{args.paint_deposit_rate:.4f}",
        "--require_contained_footprint",
        "--footprint_containment_margin",
        f"{args.footprint_containment_margin:.3f}",
        "--edge_metric_band_fraction",
        f"{args.edge_metric_band_fraction:.3f}",
        "--metrics_export_path",
        csv_name(variant),
        "--metrics_export_interval",
        str(args.metrics_interval),
        "--progress_interval",
        "100",
        "--smooth_paint_vis",
        "--stop_on_phase_complete",
        "--phase_complete_hold_steps",
        "80",
        "--hold_final_frame",
    ])


def build_summary_command(variant: Variant):
    return " ".join([
        "python",
        "scripts\\summarize_replay_metrics.py",
        "--csv",
        csv_name(variant),
        "--stage",
        "teacher",
        "--edge_decision_mode",
        "core",
    ])


def render_markdown(args):
    lines = [
        "# R3 Edge Process Ablation Commands",
        "",
        "This command sheet is generated by `scripts/plan_r3_edge_ablation.py`.",
        "Run the commands externally in PowerShell.  The script only plans commands and does not start Isaac Lab.",
        "",
        "PowerShell note: copy only the command line inside each code block. Do not copy the closing ``` fence.",
        "",
        "## Variants",
        "",
    ]
    for variant in variants():
        lines.extend([
            f"### {variant.key}. {variant.title}",
            "",
            variant.notes,
            "",
            "Generate course:",
            "",
            "```powershell",
            build_course_command(args, variant),
            "```",
            "",
            "Convert OBJ to USD:",
            "",
            "```powershell",
            build_convert_command(args, variant),
            "```",
            "",
            "Pure teacher replay:",
            "",
            "```powershell",
            build_play_command(args, variant),
            "```",
            "",
            "Summarize:",
            "",
            "```powershell",
            build_summary_command(variant),
            "```",
            "",
        ])
    compare_csvs = " ".join(csv_name(variant) for variant in variants())
    lines.extend([
        "## Compare All Results",
        "",
        "After all CSV files are generated, run:",
        "",
        "```powershell",
        " ".join([
            "python",
            "scripts\\summarize_replay_metrics.py",
            "--compare",
            "--csv",
            compare_csvs,
            "--stage",
            "teacher",
            "--edge_decision_mode",
            "core",
        ]),
        "```",
        "",
        "Recommended decision rule: if pure teacher fails on edge/core metrics, tune the expert course before BC or PPO.",
        "",
    ])
    return "\n".join(lines)


def main():
    args = parse_args()
    text = render_markdown(args)
    if args.output == "-":
        print(text)
        return
    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    print(f"[INFO] Wrote command sheet: {output_path}")


if __name__ == "__main__":
    main()
