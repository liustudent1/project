"""Gate M7.2R binding-v2 contract; transition execution remains the frozen v1 binding."""

from __future__ import annotations

import hashlib
import json

from envs.region_autonomous.no_expert_isaac_binding import BINDING_SCHEMA_VERSION as V1_BINDING_SCHEMA_VERSION, binding_contract_hash as v1_binding_contract_hash, binding_contract_payload as v1_binding_contract_payload, IsaacBindingConfig
from planning.no_expert_observation_contract import OBSERVATION_SCHEMA_HASH
from planning.no_expert_region_mdp_v2 import problem_v2_contract_hash
from planning.no_expert_reward_model_v2 import RewardV2Normalization, reward_v2_contract_hash


BINDING_V2_SCHEMA_VERSION = "no_expert_regional_spraying_isaac_env_v2"


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def binding_v2_contract_payload(config: IsaacBindingConfig, normalization: RewardV2Normalization) -> dict[str, object]:
    v1 = v1_binding_contract_payload(config)
    return {
        "schema_version": BINDING_V2_SCHEMA_VERSION,
        "history": {"v1_binding_schema_version": V1_BINDING_SCHEMA_VERSION, "v1_binding_hash": v1_binding_contract_hash(config), "preserved": True},
        "problem_v2_hash": problem_v2_contract_hash(normalization, region_archive_hash=config.region_archive_hash, robot_usd_hash=config.robot_usd_hash),
        "reward_v2_hash": reward_v2_contract_hash(normalization),
        "observation_schema_hash": OBSERVATION_SCHEMA_HASH,
        "environment": v1["environment"],
        "robot": v1["robot"],
        "actuator": v1["actuator"],
        "region": v1["region"],
        "step_order": v1["step_order"],
        "deposition_updates_per_control_step": 1,
        "reward_mode": "v2_diagnostic_components_only",
        "final_reward_weights_frozen": False,
        "training_allowed": False,
        "physical_confirmation_pending": v1["physical_confirmation_pending"],
    }


def binding_v2_contract_hash(config: IsaacBindingConfig, normalization: RewardV2Normalization) -> str:
    return hashlib.sha256(_canonical(binding_v2_contract_payload(config, normalization))).hexdigest()
