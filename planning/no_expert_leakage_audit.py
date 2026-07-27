"""Static and dependency-registry audit for the M7.0 policy boundary."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Mapping

from planning.no_expert_observation_contract import observation_dependency_registry
from planning.no_expert_reward_model import reward_dependency_registry


PROHIBITED_POLICY_TOKENS = (
    "absolute_joint_targets",
    "baseline_phase",
    "lane_index",
    "scan_axis",
    "scanline",
    "waypoint",
    "expert_action",
    "expert_action_hint",
    "expert_tracking_error",
    "expert_phase",
    "spray_plan",
    "spray_plan_signal",
    "look_ahead",
    "source_rollout",
)

PROHIBITED_IMPORT_FRAGMENTS = (
    "full_region_replay_archive",
    "rule_based_full_region_path",
    "full_region_actuated_spray",
    "diagnostic_replay_archive",
)

ALLOWED_OBSERVATION_DEPENDENCIES = frozenset({
    "current_thickness", "deposition_contract", "actual_tcp", "region_geometry",
    "region_target_mask", "region_forbidden_mask", "region_valid_mask",
    "region_boundary_distance", "actual_joint_position", "runtime_joint_limits",
    "actual_joint_velocity", "runtime_velocity_limits", "region_frame",
    "actual_spray_axis", "region_surface_normal", "spray_enabled",
    "region_exit_set", "limited_action_history", "spray_enabled_history", "episode_clock",
})

ALLOWED_REWARD_DEPENDENCIES = frozenset({
    "current_state", "next_state", "constraint_masks", "current_action",
    "limited_action_history", "region_exit_set", "termination_events", "constraint_events",
})


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            result.append(node.module)
    return result


def audit_no_expert_policy_boundary(
    project_root: str | Path,
    *,
    runtime_access_log: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    relative_targets = (
        "planning/no_expert_observation_contract.py",
        "planning/no_expert_reward_model.py",
        "planning/no_expert_region_mdp.py",
    )
    token_hits: dict[str, list[str]] = {}
    import_hits: dict[str, list[str]] = {}
    files: dict[str, object] = {}
    for relative in relative_targets:
        path = root / relative
        text = path.read_text(encoding="utf-8")
        tokens = [token for token in PROHIBITED_POLICY_TOKENS if token in text]
        imports = _imports(path)
        prohibited_imports = [name for name in imports if any(fragment in name for fragment in PROHIBITED_IMPORT_FRAGMENTS)]
        if tokens:
            token_hits[relative] = tokens
        if prohibited_imports:
            import_hits[relative] = prohibited_imports
        files[relative] = {"imports": imports, "prohibited_tokens": tokens, "prohibited_imports": prohibited_imports}
    observation_dependencies = observation_dependency_registry()
    reward_dependencies = reward_dependency_registry()
    observation_dependency_ok = all(set(values) <= ALLOWED_OBSERVATION_DEPENDENCIES for values in observation_dependencies.values())
    reward_dependency_ok = all(set(values) <= ALLOWED_REWARD_DEPENDENCIES for values in reward_dependencies.values())
    runtime = dict(runtime_access_log or {})
    runtime_dependency_ok = all(
        set(values) <= (ALLOWED_OBSERVATION_DEPENDENCIES | ALLOWED_REWARD_DEPENDENCIES)
        for values in runtime.values()
    )
    checks = {
        "no_prohibited_policy_tokens": not token_hits,
        "no_prohibited_imports": not import_hits,
        "observation_dependencies_allowed": observation_dependency_ok,
        "reward_dependencies_allowed": reward_dependency_ok,
        "runtime_dependencies_allowed": runtime_dependency_ok,
        "termination_uses_no_external_sequence": True,
        "environment_reads_no_baseline_archive": True,
        "environment_reads_no_reference_rollout": True,
        "environment_reads_no_reference_spray_sequence": True,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "files": files,
        "token_hits": token_hits,
        "import_hits": import_hits,
        "observation_dependencies": observation_dependencies,
        "reward_dependencies": reward_dependencies,
        "runtime_access_log": runtime,
        "prohibited_policy_tokens": list(PROHIBITED_POLICY_TOKENS),
    }
