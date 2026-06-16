#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import torch
import torch.nn.functional as F
from envs.gantry_kinematics import DEFAULT_KINEMATICS, surface_targets_to_joints

# ==========================================
# 1. 参数化物理配置 
# ==========================================
# 统一使用 envs/gantry_kinematics.py 中的机构尺寸:
# move1 -> Y, move2 -> X, move3 -> Z, nozzle forward -> +X.

def main():
    device = "cpu"
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    input_path = os.path.join(project_root, "data", "optimized_aco_waypoints.pt")
    if not os.path.exists(input_path):
        return
        
    waypoint_data = torch.load(input_path, map_location=device)
    positions = waypoint_data["positions"]
    normals = waypoint_data.get("normals")
    if normals is None:
        normals = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(positions.shape[0], 1)
    num_points = positions.shape[0]
    
    expert_joint_trajectory = []

    for i in range(num_points):
        target = positions[i : i + 1].float()
        normal = normals[i : i + 1].float()
        joint_target = surface_targets_to_joints(
            target_pos=target,
            target_normal=normal,
            positions_are="nozzle",
            kin=DEFAULT_KINEMATICS,
        )[0]

        # [Index 0] move1 (沿 Y)
        q0_y = max(-4.300, min(0.800, joint_target[0].item()))

        # [Index 1] move2 (沿 X)
        q1_x = max(-2.200, min(0.600, joint_target[1].item()))

        # [Index 2] move3 (沿 Z)
        q2_z = max(0.000, min(0.750, joint_target[2].item()))

        # [Index 3] rotate1 (绕 Z)
        q3_yaw = max(-3.140, min(3.140, joint_target[3].item()))

        # [Index 4] rotate2 (绕 Y)
        q4_pitch = max(-3.140, min(3.140, joint_target[4].item()))
        
        joints = torch.tensor([q0_y, q1_x, q2_z, q3_yaw, q4_pitch], dtype=torch.float32)
        expert_joint_trajectory.append(joints)

    expert_tensor = torch.stack(expert_joint_trajectory)
    
    # 轨迹时间膨胀
    target_length = 300 
    expert_tensor_unsqueezed = expert_tensor.t().unsqueeze(0) 
    interpolated_tensor = F.interpolate(expert_tensor_unsqueezed, size=target_length, mode='linear', align_corners=True)
    final_expert_tensor = interpolated_tensor.squeeze(0).t()
    
    output_path = os.path.join(project_root, "data", "expert_trajectory.pt")
    torch.save(final_expert_tensor, output_path)
    print(f"\n[SUCCESS] 解析关节轨迹已生成。")

if __name__ == "__main__":
    main()
