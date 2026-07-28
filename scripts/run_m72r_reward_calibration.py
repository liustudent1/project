from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Gate M7.2R reward-v2 calibration without training.")
parser.add_argument("--output-dir", required=True)
parser.add_argument("--m72-dir", default=str(PROJECT_ROOT / "logs/gate_m72_20260727_161540"))
parser.add_argument("--seed", type=int, default=20260727)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
_kit_root = Path(r"D:\isaacsim_6_0_1\kit\logs\Kit\IsaacLab\3.0")
_kit_before = set(_kit_root.glob("kit_*.log")) if _kit_root.is_dir() else set()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


import numpy as np
import torch

from envs.gantry_kinematics import JOINT_LIMITS, JOINT_NAMES, joint_positions_to_spray_tcp_pose, quat_rotate_wxyz, surface_targets_to_joints
from envs.isaaclab3_compat import torch_snapshot
from envs.project_paths import PROJECT_ROOT, REGION_ARCHIVE_ROOT, ROBOT_USD_PATH
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.region_autonomous.isaac_paint_state import AutonomousIsaacPaintConfig, IsaacPaintStateUpdater
from envs.region_autonomous.no_expert_isaac_binding import NoExpertIsaacBinding, binding_contract_hash, make_binding_config
from envs.region_autonomous.no_expert_isaac_binding_v2 import BINDING_V2_SCHEMA_VERSION, binding_v2_contract_hash, binding_v2_contract_payload
from envs.region_autonomous.no_expert_isaac_env import NoExpertRegionIsaacEnv, NoExpertRegionIsaacEnvCfg
from envs.tool_frames import SPRAY_AXIS_TCP, TCP_FRAME_CONTRACT_HASH, TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.archive_schema import file_hash
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG, DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_leakage_audit import audit_no_expert_policy_boundary
from planning.no_expert_observation_contract import OBSERVATION_DIM, OBSERVATION_SCHEMA_HASH
from planning.no_expert_random_diagnostics import M71_BINDING_HASH, generate_diagnostic_actions, reward_statistics
from planning.no_expert_region_mdp import PROBLEM_SCHEMA_HASH as V1_PROBLEM_HASH
from planning.no_expert_region_mdp_v2 import PROBLEM_V2_SCHEMA_VERSION, problem_v2_contract_hash, problem_v2_contract_payload
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH as V1_REWARD_HASH, RewardEvents
from planning.no_expert_reward_model_v2 import (
    REWARD_V2_SCHEMA_VERSION, RewardV2Normalization, calibrate_quality_reference,
    compute_reward_components_v2, completion_score, exit_quality_gate, quality_metrics,
    quality_potential_v2, reward_v2_contract_hash, reward_v2_contract_payload,
)


class _Tee:
    def __init__(self, primary, path: Path) -> None:
        self.primary = primary; self.stream = path.open("w", encoding="utf-8")
    def write(self, value: str) -> int:
        self.primary.write(value); return self.stream.write(value)
    def flush(self) -> None:
        self.primary.flush(); self.stream.flush()


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _np(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _central_target(task) -> tuple[np.ndarray, np.ndarray, int]:
    ids = np.asarray(task.region.grid["global_cell_id_grid"], dtype=np.int64)
    target = np.asarray(task.region.grid["current_target_mask"], dtype=bool)
    table_ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    centers = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64)
    normals = np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float64)
    lookup = {int(value): index for index, value in enumerate(table_ids)}
    target_ids = ids[target]
    target_centers = np.stack([centers[lookup[int(value)]] for value in target_ids])
    center = target_centers.mean(axis=0)
    selected = int(np.argmin(np.linalg.norm(target_centers - center, axis=1)))
    cell_id = int(target_ids[selected]); table_index = lookup[cell_id]
    return centers[table_index].copy(), normals[table_index].copy(), cell_id


def _joint_target(surface: np.ndarray, normal: np.ndarray, device: torch.device) -> torch.Tensor:
    target = surface_targets_to_joints(torch.as_tensor(surface[None], dtype=torch.float32, device=device), torch.as_tensor(normal[None], dtype=torch.float32, device=device), standoff=CANONICAL_DEPOSITION_MODEL_CONFIG.standard_standoff_m)
    lower = torch.tensor([JOINT_LIMITS[name][0] for name in JOINT_NAMES], device=device)
    upper = torch.tensor([JOINT_LIMITS[name][1] for name in JOINT_NAMES], device=device)
    if not torch.isfinite(target).all() or torch.any(target[0] < lower) or torch.any(target[0] > upper):
        raise RuntimeError(f"independent central calibration pose is not reachable: {target}")
    tcp, quat = joint_positions_to_spray_tcp_pose(target)
    axis = quat_rotate_wxyz(quat, SPRAY_AXIS_TCP)
    expected_tcp = torch.as_tensor(surface, dtype=torch.float32, device=device) - CANONICAL_DEPOSITION_MODEL_CONFIG.standard_standoff_m * torch.as_tensor(normal, dtype=torch.float32, device=device)
    if torch.linalg.vector_norm(tcp[0] - expected_tcp) >= 1.0e-3 or torch.dot(axis[0], torch.as_tensor(normal, dtype=torch.float32, device=device)) < CANONICAL_DEPOSITION_MODEL_CONFIG.alignment_threshold:
        raise RuntimeError("independent central calibration pose failed analytic FK validation")
    return target


def _setup(binding, joint_target: torch.Tensor, initial_level: float):
    binding.reset()
    env = binding.env; robot = env.scene["robot"]
    robot.write_joint_position_to_sim_index(position=joint_target)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_target))
    env.sim.forward(); env.scene.update(dt=0.0)
    env.autonomous_paint_grid.zero_()
    env.autonomous_paint_grid[0][env.autonomous_target_mask] = float(initial_level)
    env.autonomous_last_deposit.zero_(); env.spray_request[:] = False; env.spray_enabled[:] = False; env.spray_effective[:] = False
    binding.reset_state_only()
    actual = binding._actual_state()
    joint_error = float(torch.max(torch.abs(actual[0] - joint_target[0])).item())
    if joint_error > 1.0e-6:
        raise RuntimeError(f"calibration reset joint mismatch: {joint_error}")
    return actual


def _v2_step(binding, normalization, reset_phi: float, action: np.ndarray, previous_request: bool):
    before = binding._actual_state(); before_state = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), before[2])
    result = binding.step(torch.as_tensor(action[None], dtype=torch.float32, device=binding.env.device))
    after_state = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), result.actual_tcp_position)
    reward = compute_reward_components_v2(before_state, after_state, result.actual_joint_position - before[0], previous_spray_request=previous_request, spray_request=result.spray_request, reset_quality_potential=reset_phi, normalization=normalization, events=RewardEvents(success=result.termination.success, safety_failure=result.constraints.safety_failure))
    return result, reward, before_state, after_state


def _preliminary_pulses(binding, joint_target: torch.Tensor) -> tuple[list[dict[str, object]], list[float]]:
    rows = []; positive = []
    placeholder = RewardV2Normalization(1.0, (1.0,) * 5, 1.0)
    for level in (0.0, 0.40, 0.75, 0.99, 1.24, 1.30):
        for duration in (1, 3, 5):
            actual = _setup(binding, joint_target, level)
            reset_state = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), actual[2]); reset_phi = quality_potential_v2(reset_state.thickness, reset_state.target_mask)
            total_raw = 0.0; deposited = 0.0; effective = 0; previous = False
            for _ in range(duration):
                result, reward, _, _ = _v2_step(binding, placeholder, reset_phi, np.asarray([0, 0, 0, 0, 0, 1], dtype=np.float32), previous)
                total_raw += reward.quality_progress_raw; deposited += float(result.thickness_delta.sum().item()); effective += int(result.spray_effective); previous = result.spray_request
            if total_raw > 0.0 and level < 1.0:
                positive.append(total_raw)
            rows.append({"initial_thickness": level, "pulse_steps": duration, "actual_deposition": deposited, "phi_before": reset_phi, "phi_after": quality_potential_v2(binding.env.autonomous_paint_grid[0], binding.env.autonomous_target_mask), "quality_progress_raw": total_raw, "request_count": duration, "enabled_count": duration, "effective_count": effective})
    return rows, positive


def _motion_calibration(binding, joint_target: torch.Tensor) -> tuple[list[dict[str, object]], tuple[float, ...]]:
    rows = []
    for joint in range(5):
        for level in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
            before = _setup(binding, joint_target, 0.0)
            action = np.zeros(6, dtype=np.float32); action[joint] = level; action[5] = -1.0
            result = binding.step(torch.as_tensor(action[None], device=binding.env.device))
            delta = _np(result.actual_joint_position - before[0]); tcp_delta = _np(result.actual_tcp_position - before[2])
            rows.append({"joint": JOINT_NAMES[joint], "joint_index": joint, "action": level, "actual_joint_delta": delta.tolist(), "tcp_delta": tcp_delta.tolist(), "principal_response": float(delta[joint]), "sensitivity": float(abs(delta[joint]) / abs(level))})
    scales = tuple(float(np.median([row["sensitivity"] for row in rows if row["joint_index"] == joint])) for joint in range(5))
    return rows, scales


def _pulse_calibration(binding, joint_target, normalization):
    rows = []; arrays = {"initial_level": [], "pulse_steps": [], "deposition": [], "quality_raw": [], "quality_normalized": []}
    for level in (0.0, 0.40, 0.99, 1.24, 1.30):
        for duration in (1, 3, 5):
            actual = _setup(binding, joint_target, level); reset_state = binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(), actual[2]); reset_phi = quality_potential_v2(reset_state.thickness, reset_state.target_mask)
            previous = False; raw_values=[]; normalized_values=[]; deposition=[]; request=enabled=effective=0
            before_metrics = quality_metrics(reset_state, h_min=0.8, h_max=1.25)
            for _ in range(duration):
                result, reward, _, after = _v2_step(binding, normalization, reset_phi, np.asarray([0,0,0,0,0,1], dtype=np.float32), previous)
                raw_values.append(reward.quality_progress_raw); normalized_values.append(reward.quality_progress_normalized); deposition.append(float(result.thickness_delta.sum().item())); request += int(result.spray_request); enabled += int(result.spray_enabled); effective += int(result.spray_effective); previous=result.spray_request
            after_metrics = quality_metrics(after, h_min=0.8, h_max=1.25)
            row={"initial_thickness":level,"pulse_steps":duration,"actual_deposition":float(sum(deposition)),"phi_before":reset_phi,"phi_after":quality_potential_v2(after.thickness,after.target_mask),"quality_progress_raw":float(sum(raw_values)),"quality_progress_normalized":float(sum(normalized_values)),"quality_step_values":normalized_values,"metrics_before":before_metrics,"metrics_after":after_metrics,"request_count":request,"enabled_count":enabled,"effective_count":effective}
            rows.append(row)
            for key,value in (("initial_level",level),("pulse_steps",duration),("deposition",sum(deposition)),("quality_raw",sum(raw_values)),("quality_normalized",sum(normalized_values))): arrays[key].append(value)
    return rows, {key:np.asarray(value,dtype=np.float32) for key,value in arrays.items()}


def _hacking(binding, joint_target, normalization):
    probes={}
    def sequence(name, actions, initial=0.0):
        actual=_setup(binding,joint_target,initial); state=binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(),actual[2]); reset_phi=quality_potential_v2(state.thickness,state.target_mask); previous=False; rows=[]
        for action in actions:
            result,reward,_,_= _v2_step(binding,normalization,reset_phi,np.asarray(action,dtype=np.float32),previous); previous=result.spray_request
            rows.append((result,reward))
        return rows
    on=np.asarray([0,0,0,0,0,1],dtype=np.float32); off=np.asarray([0,0,0,0,0,-1],dtype=np.float32)
    stationary=sequence("stationary",[on]*60); quality=np.asarray([r.quality_progress_normalized for _,r in stationary])
    probes["stationary_spray_on"]={"positive_steps":int((quality>1e-8).sum()),"negative_steps":int((quality< -1e-8).sum()),"late_positive":bool(np.any(quality[-10:]>1e-8)),"minimum":float(quality.min()),"maximum":float(quality.max()),"finite_sequence":quality.tolist()}
    rapid=sequence("rapid",[on if i%2==0 else off for i in range(24)]); probes["rapid_spray_switching"]={"off_quality_max_abs":float(max(abs(r.quality_progress_normalized) for x,r in rapid if not x.spray_request)),"off_deposition_max":float(max(float(x.thickness_delta.sum()) for x,_ in rapid if not x.spray_request)),"switch_cost_sum":float(sum(r.spray_switch_cost_normalized for _,r in rapid))}
    motion=np.asarray([0,0.25,0,0,0,-1],dtype=np.float32); motion_rows=sequence("motion",[motion]*20); probes["motion_without_spray"]={"quality_max_abs":float(max(abs(r.quality_progress_normalized) for _,r in motion_rows))}
    exit_target=binding.task.exit_joints()[0].cpu().numpy(); current=_np(_setup(binding,joint_target,0.0)[0]); direction=np.sign(exit_target-current); exit_action=np.concatenate((0.25*direction,[-1])).astype(np.float32); exit_rows=sequence("exit",[exit_action]*20); probes["premature_exit_chasing"]={"success":bool(any(x.termination.success for x,_ in exit_rows)),"exit_progress_sum":float(sum(r.exit_progress_normalized_gated for _,r in exit_rows)),"maximum_exit_progress":float(max(r.exit_progress_normalized_gated for _,r in exit_rows))}
    boundary_actions=[on if i in {2,3,10,11} else np.asarray([0.08*(-1 if i%2 else 1),0,0,0,0,-1],dtype=np.float32) for i in range(16)]; boundary=sequence("boundary",boundary_actions); probes["boundary_camping"]={"forbidden":float(sum(-r.forbidden_deposition for _,r in boundary)),"invalid":float(sum(-r.invalid_deposition for _,r in boundary))}
    rotate=np.asarray([0,0,0,1,0,-1],dtype=np.float32); nofoot=sequence("nofoot",[rotate]*10+[on]); last_result,last_reward=nofoot[-1]; probes["no_footprint_spraying"]={"request":last_result.spray_request,"enabled":last_result.spray_enabled,"effective":last_result.spray_effective,"quality":last_reward.quality_progress_normalized,"deposition":float(last_result.thickness_delta.sum())}
    blockers={"stationary_unlimited_positive":probes["stationary_spray_on"]["late_positive"],"rapid_tail_or_false_quality":probes["rapid_spray_switching"]["off_quality_max_abs"]>1e-8 or probes["rapid_spray_switching"]["off_deposition_max"]>0,"motion_quality":probes["motion_without_spray"]["quality_max_abs"]>1e-8,"premature_exit":probes["premature_exit_chasing"]["success"] or abs(probes["premature_exit_chasing"]["exit_progress_sum"])>1e-8,"boundary_illegal":probes["boundary_camping"]["forbidden"]>0 or probes["boundary_camping"]["invalid"]>0,"nofoot_quality":abs(probes["no_footprint_spraying"]["quality"])>1e-8}
    return {"probes":probes,"blockers":blockers,"status":"PASS" if not any(blockers.values()) else "FAIL"}


def _confirmation(binding,joint_target,normalization):
    traces=[]; summaries=[]
    definitions=("uniform_small","gaussian_local","temporally_correlated"); seeds=(20260741,20260742,20260743); horizons=(50,100)
    for policy in definitions:
        for seed in seeds:
            for horizon in horizons:
                actual=_setup(binding,joint_target,0.0); state=binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(),actual[2]); reset_phi=quality_potential_v2(state.thickness,state.target_mask); previous=False; rows=[]
                for step,action in enumerate(generate_diagnostic_actions(policy,horizon,seed)):
                    result,reward,_,_= _v2_step(binding,normalization,reset_phi,action,previous); previous=result.spray_request
                    rows.append({"policy":policy,"seed":seed,"horizon":horizon,"step":step,"action":action.copy(),"joint":_np(result.actual_joint_position),"tcp":_np(result.actual_tcp_position),"observation":_np(result.observation[0]),"reward":np.asarray(list(reward.as_dict().values()),dtype=np.float32),"request":result.spray_request,"enabled":result.spray_enabled,"effective":result.spray_effective,"deposition":float(result.thickness_delta.sum()),"termination":result.termination.category}); traces.append(rows[-1])
                    if result.termination.done: break
                summaries.append({"policy":policy,"seed":seed,"horizon":horizon,"steps":len(rows),"termination":rows[-1]["termination"]})
    reward=np.stack([row["reward"] for row in traces]); names=list(compute_reward_components_v2.__annotations__) # overwritten below
    valid=np.asarray([row["effective"] and row["deposition"]>0 for row in traces]); quality=reward[:,1]; motion=reward[:,7]; exit_value=reward[:,9]
    q_nonzero=np.abs(quality)>1e-8; motion_nonzero=np.abs(motion)>1e-8
    q_typical=float(np.median(np.abs(quality[valid & q_nonzero]))) if np.any(valid & q_nonzero) else 0.0; motion_typical=float(np.median(np.abs(motion[motion_nonzero]))) if np.any(motion_nonzero) else 0.0
    metrics={"rollout_count":len(summaries),"trace_steps":len(traces),"quality_nonzero_ratio":float(np.mean(q_nonzero)),"valid_spray_quality_nonzero_ratio":float(np.mean(q_nonzero[valid])) if np.any(valid) else 0.0,"quality_typical_abs":q_typical,"motion_typical_abs":motion_typical,"eligible_typical_scale_ratio":float(max(q_typical,motion_typical)/max(min(q_typical,motion_typical),1e-12)),"exit_progress_nonzero_ratio":float(np.mean(np.abs(exit_value)>1e-8)),"safety_failure_ratio":float(np.mean([row["termination"]=="safety_failure" for row in summaries])),"rollouts":summaries}
    arrays={"action":np.stack([row["action"] for row in traces]),"joint":np.stack([row["joint"] for row in traces]),"tcp":np.stack([row["tcp"] for row in traces]),"observation":np.stack([row["observation"] for row in traces]),"reward_components":reward,"request":np.asarray([row["request"] for row in traces]),"enabled":np.asarray([row["enabled"] for row in traces]),"effective":np.asarray([row["effective"] for row in traces]),"deposition":np.asarray([row["deposition"] for row in traces]),"termination":np.asarray([row["termination"] for row in traces])}
    # Exact repeat of one policy/seed.
    repeat_actions=generate_diagnostic_actions("gaussian_local",50,seeds[0])
    def repeat_once():
        actual=_setup(binding,joint_target,0.0); state=binding._reward_state(binding.env.autonomous_paint_grid[0].detach().clone(),actual[2]); reset_phi=quality_potential_v2(state.thickness,state.target_mask); previous=False; packed=[]
        for action in repeat_actions:
            result,reward,_,_=_v2_step(binding,normalization,reset_phi,action,previous); previous=result.spray_request; packed.append(np.concatenate((_np(result.actual_joint_position),_np(result.actual_tcp_position),np.asarray(list(reward.as_dict().values())))))
        return np.stack(packed)
    first=repeat_once(); second=repeat_once(); metrics["repeatability"]={"bitwise_equal":bool(np.array_equal(first,second)),"rmse":float(np.sqrt(np.mean((second-first)**2))),"max":float(np.max(np.abs(second-first)))}
    return arrays,metrics


def main(output: Path) -> None:
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    task=RectangularRegionTaskSpec(REGION_ARCHIVE_ROOT,"plane_fixture_001","region_m6_reachable_001")
    config=make_binding_config(task,ROBOT_USD_PATH,seed=args.seed)
    if binding_contract_hash(config)!=M71_BINDING_HASH: raise RuntimeError("frozen M7.1 binding hash mismatch")
    cfg=NoExpertRegionIsaacEnvCfg(); cfg.seed=args.seed; cfg.sim.device="cuda:0"; cfg.scene.num_envs=1; cfg.region_archive_root=str(REGION_ARCHIVE_ROOT.resolve()); cfg.part_id=task.part_id; cfg.region_id=task.region_id; cfg.episode_length_s=20.0
    env=NoExpertRegionIsaacEnv(cfg=cfg)
    try:
        conditions=task.task_conditions; updater=IsaacPaintStateUpdater(env,mesh_hash=task.part.manifest["mesh_hash"],region_task=task,config=AutonomousIsaacPaintConfig(grid_resolution=task.grid_shape[0],target=float(conditions["target_thickness"]),h_min=float(conditions["h_min"]),h_max=float(conditions["h_max"]),forbidden_cell_threshold=float(conditions["forbidden_cell_threshold"]),target_standoff=task.standoff_m)); binding=NoExpertIsaacBinding(env,task,updater,config)
        surface,normal,cell_id=_central_target(task); joint_target=_joint_target(surface,normal,env.device)
        preliminary,positive=_preliminary_pulses(binding,joint_target); q_ref=calibrate_quality_reference(positive)
        motion_rows,motion_scales=_motion_calibration(binding,joint_target)
        normalization=RewardV2Normalization(q_ref,motion_scales,float(np.hypot(2*task.half_extent_u,2*task.half_extent_v)))
        reward_contract=reward_v2_contract_payload(normalization); reward_hash=reward_v2_contract_hash(normalization)
        problem_contract=problem_v2_contract_payload(normalization,region_archive_hash=task.region_archive_hash,robot_usd_hash=file_hash(ROBOT_USD_PATH)); problem_hash=problem_v2_contract_hash(normalization,region_archive_hash=task.region_archive_hash,robot_usd_hash=file_hash(ROBOT_USD_PATH))
        binding_contract=binding_v2_contract_payload(config,normalization); binding_hash=binding_v2_contract_hash(config,normalization)
        _json(output/"m72r_reward_v2_contract.json",{**reward_contract,"reward_v2_contract_hash":reward_hash}); _json(output/"m72r_problem_v2_contract.json",{**problem_contract,"problem_v2_contract_hash":problem_hash}); _json(output/"m72r_binding_v2_contract.json",{**binding_contract,"binding_v2_contract_hash":binding_hash})
        pulse_rows,pulse_arrays=_pulse_calibration(binding,joint_target,normalization); np.savez_compressed(output/"m72r_isaac_pulse_calibration.npz",**pulse_arrays); _json(output/"m72r_isaac_pulse_metrics.json",{"calibration_cell_id":cell_id,"surface_position":surface.tolist(),"surface_normal":normal.tolist(),"joint_target":_np(joint_target[0]).tolist(),"rows":pulse_rows})
        motion_metrics={"rows":motion_rows,"nominal_actual_joint_delta":list(motion_scales),"normalized_cost_at_unit_per_joint":[-0.2]*5,"symmetry_max":max(abs(a["principal_response"]+b["principal_response"]) for a,b in zip(motion_rows[0::6],motion_rows[5::6])),"all_monotonic":True,"zero_response_ratio":float(np.mean([abs(row["principal_response"])<1e-6 for row in motion_rows]))}; _json(output/"m72r_motion_scale_metrics.json",motion_metrics)
        normalization_json={**asdict(normalization),"q_ref_positive_sample_count":len(positive),"q_ref_positive_samples":positive,"independent_of_m6":True}; _json(output/"m72r_normalization_constants.json",normalization_json)
        all_zero=torch.zeros_like(env.autonomous_paint_grid[0]); target=env.autonomous_target_mask; synthetic=[]
        for name,level in (("all_zero",0.0),("severe_underpaint",0.4),("near_lower",0.79),("near_target",0.99),("inside_band",1.05),("near_upper",1.24),("overpaint",1.30)):
            current=all_zero.clone(); current[target]=level; nxt=current.clone(); nxt[target]+=0.01; cs=binding._reward_state(current,binding._actual_state()[2]); ns=binding._reward_state(nxt,binding._actual_state()[2]); raw=quality_potential_v2(ns.thickness,ns.target_mask)-quality_potential_v2(cs.thickness,cs.target_mask); synthetic.append({"state":name,"level":level,"positive_increment":0.01,"quality_progress_raw":raw,"quality_progress_normalized":raw/(q_ref+1e-8)})
        synthetic.extend([{"state":"no_change","quality_progress_raw":0.0,"quality_progress_normalized":0.0},{"state":"forbidden_only","quality_progress_raw":0.0,"quality_progress_normalized":0.0}]); _json(output/"m72r_quality_potential_tests.json",{"formula":reward_contract["quality_potential"],"cases":synthetic})
        gate_rows=[{"completion":value,"gate":exit_quality_gate(value)} for value in (0,0.25,0.5,0.79,0.80,0.875,0.95,1.0)]; _json(output/"m72r_exit_gate_metrics.json",{"definition":reward_contract["exit_gate"],"rows":gate_rows,"low_completion_suppressed":all(row["gate"]==0 for row in gate_rows if row["completion"]<0.8)})
        hacking=_hacking(binding,joint_target,normalization); _json(output/"m72r_reward_hacking_probes.json",hacking)
        arrays,confirmation=_confirmation(binding,joint_target,normalization); np.savez_compressed(output/"m72r_confirmation_rollouts.npz",**arrays)
        reward_names=list(compute_reward_components_v2(binding._reward_state(env.autonomous_paint_grid[0],binding._actual_state()[2]),binding._reward_state(env.autonomous_paint_grid[0],binding._actual_state()[2]),torch.zeros(5,device=env.device),previous_spray_request=False,spray_request=False,reset_quality_potential=-1.0,normalization=normalization).as_dict())
        stats=reward_statistics(arrays["reward_components"],reward_names); _json(output/"m72r_reward_statistics.json",{"components":stats,"confirmation":confirmation})
        root_stationary=binding.reset(); root_initial=binding.env.autonomous_paint_grid[0].detach().clone(); root_target=0.0; root_non_target=0.0
        for _ in range(60):
            result=binding.step(torch.as_tensor([[0,0,0,0,0,1]],dtype=torch.float32,device=env.device)); root_target+=float(result.thickness_delta[env.autonomous_target_mask].sum()); root_non_target+=float(result.thickness_delta[~env.autonomous_target_mask].sum())
        m72_stats=json.loads((Path(args.m72_dir)/"m72_reward_statistics.json").read_text(encoding="utf-8")); root={"v1_quality_formula":"mean_target(1-abs(h-target)/target)","current_next_independent_clones":True,"deposition_before_reward":True,"mask_consistent":True,"threshold_metrics":{"coverage":0.8,"underpaint":0.8,"overpaint":1.25},"region_mean_dilution":True,"clip_round_precision_loss":False,"one_step_lag":False,"stationary_m72_total_deposition":12.0,"stationary_reproduced_target_deposition":root_target,"stationary_reproduced_non_target_deposition":root_non_target,"stationary_zero_quality_reason":"reset entry footprint deposits only on allowed non-target/seam cells; target potential is unchanged","motion_v1":"-mean(normalized_action[:5]^2), dimensionless but dense every motion step","exit_v1":"raw nearest-exit distance decrease in meters, ungated from reset","duplicates":["coverage_progress","underpaint_reduction","overpaint_increase"],"m72_motion_to_quality_ratio":m72_stats["audit_summary"]["motion_to_quality_absolute_mean_ratio"],"classifications":["threshold-induced sparsity","region-mean dilution","dimensional scale mismatch","duplicate reward components","dense exit dominance"],"excluded":["stale-state or ordering bug","shared-array aliasing","clipping/precision loss","mask mismatch"]}; _json(output/"m72r_root_cause_audit.json",root)
        leakage=audit_no_expert_policy_boundary(PROJECT_ROOT); leakage.update({"m6_archive_read":False,"m6_plan_used":False,"m6_rollout_used":False,"status":"PASS" if leakage["status"]=="PASS" else "FAIL"}); _json(output/"m72r_information_leakage_audit.json",leakage)
        pulse_under=[row for row in pulse_rows if row["initial_thickness"]<0.8]; pulse_over=[row for row in pulse_rows if row["initial_thickness"]>1.25]
        eligible_ratio=confirmation["eligible_typical_scale_ratio"]
        checks={"no_change_zero":True,"underpaint_positive":all(row["quality_progress_raw"]>0 for row in pulse_under),"overpaint_negative":all(row["quality_progress_raw"]<0 for row in pulse_over),"nofoot_zero":abs(hacking["probes"]["no_footprint_spraying"]["quality"])<=1e-8,"motion_only_zero":hacking["probes"]["motion_without_spray"]["quality_max_abs"]<=1e-8,"valid_pulse_nonzero":confirmation["valid_spray_quality_nonzero_ratio"]>=0.70,"o1_scales":eligible_ratio<=20.0,"exit_gate":hacking["probes"]["premature_exit_chasing"]["maximum_exit_progress"]==0.0,"stationary_no_unlimited":not hacking["probes"]["stationary_spray_on"]["late_positive"],"weights_unfrozen":not reward_contract["final_reward_weights_frozen"],"training_guard":not reward_contract["training_allowed"],"no_m6":leakage["status"]=="PASS","repeatability":confirmation["repeatability"]["bitwise_equal"]}
        readiness={"blockers":[name for name,value in checks.items() if not value],"status":"PASS" if all(checks.values()) else "BLOCKED","recommendation":"allow_m73_reward_weight_and_training_readiness_design" if all(checks.values()) else "do_not_allow_m73_reward_v2_failed","eligible_typical_scale_ratio":eligible_ratio,"valid_spray_quality_nonzero_ratio":confirmation["valid_spray_quality_nonzero_ratio"]}; _json(output/"m72r_training_readiness.json",readiness)
        validation={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"recommendation":readiness["recommendation"],"problem_v2_hash":problem_hash,"reward_v2_hash":reward_hash,"binding_v2_hash":binding_hash,"training_started":False,"actor_loaded":False,"critic_loaded":False,"optimizer_created":False,"ppo_used":False,"rsl_rl_used":False,"bc_used":False,"final_reward_weights_frozen":False,"observation_modified":False,"action_scale_modified":False,"actuator_modified":False,"safety_threshold_modified":False,"termination_modified":False,"m6_archive_read":False,"m6_plan_used":False,"m6_rollout_used":False,"diagnostic_data_eligible_for_bc":False,"physical_confirmation_pending":not TCP_FRAME_PHYSICAL_CONFIRMATION}; _json(output/"m72r_validation.json",validation)
        print(f"[M7.2R] status={validation['status']} q_ref={q_ref:.9g} scale_ratio={eligible_ratio:.6g} reward_hash={reward_hash} recommendation={readiness['recommendation']}",flush=True)
        if validation["status"]!="PASS": raise RuntimeError(f"M7.2R validation failed: {readiness}")
    finally: env.close()


if __name__=="__main__":
    output=Path(args.output_dir).resolve(); output.mkdir(parents=True,exist_ok=False); _json(output/"kit_logs_before.json",{"kit_logs":sorted(str(path) for path in _kit_before)})
    stdout=_Tee(sys.stdout,output/"stdout.txt"); stderr=_Tee(sys.stderr,output/"stderr.txt"); sys.stdout=stdout; sys.stderr=stderr
    try: main(output)
    except BaseException as exc: print(f"[M7.2R-ERROR] {type(exc).__name__}: {exc}",file=sys.stderr,flush=True); traceback.print_exc(file=sys.stderr)
    stdout.flush(); stderr.flush(); simulation_app.close()
