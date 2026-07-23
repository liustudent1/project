from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from planning.candidate_archive import CandidateLoader
from planning.global_plan_archive import GlobalPlanLoader
from planning.robot_exporter import RobotExporter


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and replay an exported global plan from fixed Home."
    )
    parser.add_argument("--plan", required=True, help="Global plan export directory.")
    parser.add_argument(
        "--backend",
        choices=("archive", "isaac"),
        default="archive",
        help="archive validates saved arrays; isaac replays absolute joint targets in physics.",
    )
    parser.add_argument(
        "--candidate_archive",
        default=None,
        help="Override the candidate archive path stored in selected_candidates.json.",
    )
    parser.add_argument("--thickness_tolerance", type=float, default=1.0e-10)
    parser.add_argument("--robot_csv", default=None)
    parser.add_argument(
        "--block",
        default=None,
        help="Override the workpiece block stored in the plan archive.",
    )
    parser.add_argument("--settle_steps", type=int, default=20)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    plan_loader = GlobalPlanLoader(args.plan)
    loaded = plan_loader.load()
    archive_path = (
        Path(args.candidate_archive)
        if args.candidate_archive
        else (Path(args.plan) / loaded.candidate_archive_reference).resolve()
    )
    candidate_loader = CandidateLoader(archive_path)
    plan_loader.validate_home_and_transitions(loaded)
    comparison = plan_loader.validate_archive_replay(loaded, candidate_loader)
    if comparison.max_abs_error > args.thickness_tolerance:
        raise RuntimeError(
            f"predicted/replayed thickness mismatch: max={comparison.max_abs_error:.6e} "
            f"rmse={comparison.rmse:.6e}"
        )
    if args.robot_csv:
        RobotExporter().export_csv(loaded, args.robot_csv)
    if args.backend == "isaac":
        from isaaclab.app import AppLauncher

        app_launcher = AppLauncher(
            headless=args.headless,
            device=args.device,
        )
        simulation_app = app_launcher.app
        try:
            from envs.region_autonomous.isaac_global_replay import (
                replay_global_plan_in_isaac,
            )

            result = replay_global_plan_in_isaac(
                loaded,
                plan_directory=args.plan,
                candidate_cells=candidate_loader.global_cells,
                block_reference=args.block,
                settle_steps=max(0, args.settle_steps),
                device=args.device,
            )
        finally:
            simulation_app.close()
        print(
            "[ISAAC-REPLAY] "
            f"steps={result.step_count} joint_rmse={result.joint_rmse:.6f} "
            f"joint_max={result.joint_max_abs_error:.6f} "
            f"collision_steps={result.collision_steps} "
            f"spray_sync_errors={result.spray_sync_error_steps}"
        )
        print(
            "[ISAAC-REPLAY] "
            f"original/isaac rmse={result.original_vs_isaac.rmse:.6e} "
            f"max={result.original_vs_isaac.max_abs_error:.6e}; "
            f"offline/isaac rmse={result.offline_vs_isaac.rmse:.6e}"
        )
    trajectory = loaded.trajectory.trajectory
    print(
        f"[GLOBAL-PLAN] plan_id={loaded.plan_id} solver={loaded.plan.solver} "
        f"candidates={len(loaded.selected_candidates)} steps={trajectory.step_count}"
    )
    print(
        f"[GLOBAL-PLAN] Home start/end verified; transition spray=OFF; "
        f"thickness max_error={comparison.max_abs_error:.3e} rmse={comparison.rmse:.3e}"
    )


if __name__ == "__main__":
    main()
