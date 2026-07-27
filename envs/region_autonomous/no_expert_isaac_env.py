"""App-dependent ManagerBased environment shell for the M7.1 binding."""

from __future__ import annotations

import torch

from isaaclab.envs import mdp
from isaaclab.managers import (
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewardTerm,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.utils import configclass

from envs.region_autonomous.isaac_env import RegionAutonomousIsaacEnv, RegionAutonomousIsaacEnvCfg
from envs.region_autonomous.no_expert_isaac_binding import reject_training_until_reward_weights_are_frozen
from planning.no_expert_observation_contract import OBSERVATION_DIM


def _manager_observation(env) -> torch.Tensor:
    binding = getattr(env, "m71_binding", None)
    if binding is None:
        return torch.zeros((env.num_envs, OBSERVATION_DIM), dtype=torch.float32, device=env.device)
    _, vector = binding._observation(binding._actual_state())
    return vector.unsqueeze(0)


def _diagnostic_zero_reward(env) -> torch.Tensor:
    return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)


@configclass
class NoExpertIsaacObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        no_expert_state = ObsTerm(func=_manager_observation)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class NoExpertIsaacRewardsCfg:
    diagnostic_components_only = RewardTerm(func=_diagnostic_zero_reward, weight=1.0)


@configclass
class NoExpertIsaacTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class NoExpertRegionIsaacEnvCfg(RegionAutonomousIsaacEnvCfg):
    observations: NoExpertIsaacObservationsCfg = NoExpertIsaacObservationsCfg()
    rewards: NoExpertIsaacRewardsCfg = NoExpertIsaacRewardsCfg()
    terminations: NoExpertIsaacTerminationsCfg = NoExpertIsaacTerminationsCfg()


class NoExpertRegionIsaacEnv(RegionAutonomousIsaacEnv):
    """ManagerBased environment whose public step is the M7.1 binding."""

    def step(self, action: torch.Tensor):
        binding = getattr(self, "m71_binding", None)
        if binding is None:
            raise RuntimeError("attach NoExpertIsaacBinding before stepping the M7.1 environment")
        result = binding.step(action)
        terminated = torch.tensor(
            [result.termination.category in {"success", "safety_failure"}],
            dtype=torch.bool,
            device=self.device,
        )
        timed_out = torch.tensor(
            [result.termination.category == "timeout"], dtype=torch.bool, device=self.device
        )
        diagnostic_reward = torch.zeros(1, dtype=torch.float32, device=self.device)
        self.extras["m71_raw_reward_components"] = result.reward_components.as_dict()
        return {"policy": result.observation}, diagnostic_reward, terminated, timed_out, self.extras

    @staticmethod
    def enable_training() -> None:
        reject_training_until_reward_weights_are_frozen()
