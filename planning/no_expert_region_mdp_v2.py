"""Versioned CMDP v2 contract referencing the frozen observation/action/physics."""

from __future__ import annotations

import hashlib
import json

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_observation_contract import OBSERVATION_SCHEMA_HASH
from planning.no_expert_region_mdp import ACTION_SCHEMA_VERSION, CONSTRAINT_SCHEMA_VERSION, PROBLEM_SCHEMA_HASH as V1_PROBLEM_HASH, TERMINATION_SCHEMA_VERSION
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH as V1_REWARD_HASH
from planning.no_expert_reward_model_v2 import RewardV2Normalization, reward_v2_contract_hash


PROBLEM_V2_SCHEMA_VERSION = "no_expert_regional_spraying_cmdp_v2"


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def problem_v2_contract_payload(normalization: RewardV2Normalization, *, region_archive_hash: str, robot_usd_hash: str) -> dict[str, object]:
    return {
        "schema_version": PROBLEM_V2_SCHEMA_VERSION,
        "history": {"v1_problem_hash": V1_PROBLEM_HASH, "v1_reward_hash": V1_REWARD_HASH, "preserved": True},
        "observation_schema_hash": OBSERVATION_SCHEMA_HASH,
        "action_schema_version": ACTION_SCHEMA_VERSION,
        "action_dimension": 6,
        "action_scale": 0.025,
        "constraint_schema_version": CONSTRAINT_SCHEMA_VERSION,
        "termination_schema_version": TERMINATION_SCHEMA_VERSION,
        "termination_modified": False,
        "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
        "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
        "reward_v2_contract_hash": reward_v2_contract_hash(normalization),
        "region_archive_hash": region_archive_hash,
        "robot_usd_hash": robot_usd_hash,
        "physics_dt_s": 0.01,
        "control_decimation": 2,
        "control_dt_s": 0.02,
        "normal_actuator": True,
        "training_allowed": False,
    }


def problem_v2_contract_hash(normalization: RewardV2Normalization, *, region_archive_hash: str, robot_usd_hash: str) -> str:
    return hashlib.sha256(_canonical(problem_v2_contract_payload(normalization, region_archive_hash=region_archive_hash, robot_usd_hash=robot_usd_hash))).hexdigest()
