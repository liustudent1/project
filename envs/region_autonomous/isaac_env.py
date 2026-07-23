from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.envs import mdp
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewardTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.utils import configclass

from envs.env_cfg import PaintingSceneCfg
from envs.region_autonomous import isaac_terms
from envs.region_autonomous.isaac_actions import (
    AbsoluteJointTargetSprayActionCfg,
    JointDeltaSprayActionCfg,
)
from envs.region_autonomous.first_task import (
    DEFAULT_PART_ID,
    DEFAULT_REGION_ARCHIVE_ROOT,
    DEFAULT_REGION_ID,
    RectangularRegionTaskSpec,
)


@configclass
class RegionAutonomousActionsCfg:
    spatial_control = JointDeltaSprayActionCfg(
        asset_name="robot",
        joint_names=["move1", "move2", "move3", "rotate1", "rotate2"],
    )


@configclass
class AbsoluteReplayActionsCfg:
    spatial_control = AbsoluteJointTargetSprayActionCfg(
        asset_name="robot",
        joint_names=["move1", "move2", "move3", "rotate1", "rotate2"],
    )


@configclass
class RegionAutonomousObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        multiscale_paint = ObsTerm(
            func=isaac_terms.autonomous_multiscale_grid,
        )
        robot_process = ObsTerm(
            func=isaac_terms.autonomous_robot_vector,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RegionAutonomousEventsCfg:
    reset_autonomous = EventTerm(
        func=isaac_terms.reset_autonomous_episode,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class RegionAutonomousRewardsCfg:
    deficit_reduction = RewardTerm(
        func=isaac_terms.reward_deficit_reduction,
        weight=8.0,
    )
    useful_deposit = RewardTerm(
        func=isaac_terms.reward_useful_deposit,
        weight=1.0,
    )
    new_overpaint = RewardTerm(
        func=isaac_terms.penalty_new_overpaint,
        weight=-12.0,
    )
    forbidden_deposition_ratio = RewardTerm(
        func=isaac_terms.penalty_forbidden_deposition_ratio,
        weight=-30.0,
    )
    cross_region_deposition_ratio = RewardTerm(
        func=isaac_terms.penalty_cross_region_deposition_ratio,
        weight=-2.0,
    )
    process_validity = RewardTerm(
        func=isaac_terms.reward_process_validity,
        weight=1.0,
    )
    exit_progress = RewardTerm(
        func=isaac_terms.reward_exit_progress,
        weight=0.2,
    )
    success = RewardTerm(
        func=isaac_terms.reward_success,
        weight=25.0,
    )
    action_magnitude = RewardTerm(
        func=mdp.action_l2,
        weight=-0.002,
    )
    action_rate = RewardTerm(
        func=mdp.action_rate_l2,
        weight=-0.004,
    )
    time = RewardTerm(
        func=isaac_terms.constant_time_penalty,
        weight=-0.001,
    )


@configclass
class RegionAutonomousTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    collision = DoneTerm(
        func=isaac_terms.autonomous_collision,
    )
    success = DoneTerm(
        func=isaac_terms.autonomous_success,
    )


@configclass
class AbsoluteReplayTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class RegionAutonomousIsaacEnvCfg(ManagerBasedRLEnvCfg):
    region_archive_root = str(DEFAULT_REGION_ARCHIVE_ROOT)
    part_id = DEFAULT_PART_ID
    region_id = DEFAULT_REGION_ID
    scene: PaintingSceneCfg = PaintingSceneCfg(num_envs=1, env_spacing=5.0)
    actions: RegionAutonomousActionsCfg = RegionAutonomousActionsCfg()
    observations: RegionAutonomousObservationsCfg = RegionAutonomousObservationsCfg()
    events: RegionAutonomousEventsCfg = RegionAutonomousEventsCfg()
    rewards: RegionAutonomousRewardsCfg = RegionAutonomousRewardsCfg()
    terminations: RegionAutonomousTerminationsCfg = (
        RegionAutonomousTerminationsCfg()
    )
    episode_length_s = 48.0

    def __post_init__(self):
        self.decimation = 2
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        # GroundPlaneCfg resolves an external USD in Isaac Lab 3.0.  The fixed
        # gantry and kinematic workpiece do not require a ground collider, so
        # the archive-driven headless smoke keeps this scene fully local.
        self.scene.ground = None
        self.scene.spray_gun_sensor = None


@configclass
class AbsoluteReplayIsaacEnvCfg(RegionAutonomousIsaacEnvCfg):
    actions: AbsoluteReplayActionsCfg = AbsoluteReplayActionsCfg()
    terminations: AbsoluteReplayTerminationsCfg = (
        AbsoluteReplayTerminationsCfg()
    )


class RegionAutonomousIsaacEnv(ManagerBasedRLEnv):
    """Manager environment with paint-state update before reward computation."""

    def __init__(self, cfg: RegionAutonomousIsaacEnvCfg, *args, **kwargs):
        self.autonomous_region_task = RectangularRegionTaskSpec(
            archive_root=cfg.region_archive_root,
            part_id=cfg.part_id,
            region_id=cfg.region_id,
            require_isaac_compatible=True,
        )
        self.board_constants = self.autonomous_region_task.surface_metadata()
        conditions = self.autonomous_region_task.task_conditions
        self.autonomous_required_success_steps = int(
            conditions["exit_consecutive_steps"]
        )
        super().__init__(cfg, *args, **kwargs)

    def step(self, action: torch.Tensor):
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        is_rendering = self.sim.is_rendering
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            if (
                self._sim_step_counter % self.cfg.sim.render_interval == 0
                and is_rendering
            ):
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        if not hasattr(self, "autonomous_paint_updater"):
            raise RuntimeError(
                "RegionAutonomousIsaacEnv requires IsaacPaintStateUpdater "
                "before reset/step"
            )
        self.autonomous_paint_updater.update(self, dt=float(self.step_dt))
        isaac_terms.update_autonomous_success_streak(self)
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)

        success = isaac_terms.autonomous_success(
            self,
        )
        collision = isaac_terms.autonomous_collision(
            self,
        )
        if hasattr(self, "autonomous_rollout_recorder"):
            self.autonomous_rollout_recorder.capture_post_physics(self, action)

        if len(self.recorder_manager.active_terms) > 0:
            self.obs_buf = self.observation_manager.compute()
            self.recorder_manager.record_post_step()

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            if hasattr(self, "autonomous_rollout_recorder"):
                for env_id in reset_env_ids.tolist():
                    reason = (
                        "success"
                        if bool(success[env_id].item())
                        else "collision"
                        if bool(collision[env_id].item())
                        else "time_out"
                        if bool(self.reset_time_outs[env_id].item())
                        else "terminated"
                    )
                    self.autonomous_rollout_recorder.finalize_env(
                        self,
                        env_id,
                        success=bool(success[env_id].item()),
                        termination_reason=reason,
                    )
            self.recorder_manager.record_pre_reset(reset_env_ids)
            self._reset_idx(reset_env_ids)
            if self.has_rtx_sensors and self.cfg.num_rerenders_on_reset > 0:
                for _ in range(self.cfg.num_rerenders_on_reset):
                    self.sim.render()
            self.recorder_manager.record_post_reset(reset_env_ids)

        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_terminated,
            self.reset_time_outs,
            self.extras,
        )
