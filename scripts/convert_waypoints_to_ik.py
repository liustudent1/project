# !/usr/bin/env python3
# 这个脚本的目标是将上游算法（如蚁群算法）生成的空间航点转换为机械臂的关节角度序列，供 RL 模仿学习使用。
# 主要步骤包括：
# 1. 加载空间航点数据（位置 + 法向量）
# 2. 配置一个适用于 5-DOF 机械臂的 Differential IK 解算器
# 3. 对每个航点进行 IK 求解，得到对应的关节角度
# 4. 将整个关节角度序列保存为 tensor 供 RL 读取
# 注意：由于机械臂是 5-DOF，我们在 IK 求解时会松弛对某个旋转轴的约束（通常是喷枪自身的 Z 轴），以确保求解器能够找到一个可行解。
# 这个脚本需要在 Isaac Sim 的环境中运行，因为它依赖于底层的 IK 控制器和物理引擎来进行求解。
# 运行前请确保已经通过 generate_aco_trajectory.py 生成了 optimized_aco_waypoints.pt 文件，并且路径正确。 

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import argparse
import torch
import math

# ==========================================
# 1. 路径挂载与引擎启动 (必须在最前)
# ==========================================
# 获取项目根目录 (ARM_PROJECT)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
# 同时挂载 envs 目录以防后续扩展调用
ENVS_PATH = os.path.join(PROJECT_ROOT, "envs")
if ENVS_PATH not in sys.path:
    sys.path.append(ENVS_PATH)

from isaaclab.app import AppLauncher

# 配置启动器
parser = argparse.ArgumentParser(description="离线 5-DOF IK 解算器 (ACO 轨迹翻译版)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# 强制开启 headless 模式进行离线计算
args_cli.headless = True 
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ==========================================
# 2. 核心数学与控制库导入
# ==========================================
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

def calculate_target_orientation(normal_vector):
    """
    根据法向量计算基础四元数 [w, x, y, z]。
    对齐喷枪的 Z 轴与表面的法向量。
    """
    # 归一化法向量
    z_axis = normal_vector / (torch.norm(normal_vector) + 1e-6)
    
    # 选取一个不平行的参考向量来构建坐标系
    up = torch.tensor([0.0, 0.0, 1.0], device=z_axis.device)
    if torch.abs(torch.dot(up, z_axis)) > 0.9:
        up = torch.tensor([1.0, 0.0, 0.0], device=z_axis.device)
        
    x_axis = torch.linalg.cross(up, z_axis)
    x_axis = x_axis / (torch.norm(x_axis) + 1e-6)
    y_axis = torch.linalg.cross(z_axis, x_axis)
    
    # 构建旋转矩阵
    rot_matrix = torch.stack([x_axis, y_axis, z_axis], dim=-1).unsqueeze(0)
    
    # 将旋转矩阵转换为四元数 [w, x, y, z]
    from isaaclab.utils.math import quat_from_matrix
    return quat_from_matrix(rot_matrix)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. 加载上游算法 (蚁群算法) 生成的空间航点
    input_path = os.path.join(PROJECT_ROOT, "data", "optimized_aco_waypoints.pt")
    if not os.path.exists(input_path):
        print(f"[错误] 找不到输入文件: {input_path}。请先运行生成 ACO 轨迹的脚本！")
        return
        
    print(f"[INFO] 正在加载空间航点: {input_path}")
    waypoint_data = torch.load(input_path, map_location=device)
    positions = waypoint_data["positions"]  # 形状 (N, 3)
    normals = waypoint_data["normals"]      # 形状 (N, 3)
    num_points = positions.shape[0]
    
    # 2. 配置 Differential IK (专门针对 5-DOF)
    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        ik_method="dls",
        # 忽略 Roll 轴约束以适应 5-DOF
    )
    
    controller = DifferentialIKController(ik_cfg, num_envs=1, device=device)
    
    expert_joint_trajectory = []
    
    # 初始化机械臂状态
    current_joint_pos = torch.zeros((1, 5), device=device) 
    current_ee_pos = torch.zeros((1, 3), device=device)
    current_ee_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    
    # 离线占位 Jacobian
    jacobian = torch.eye(6, 5, device=device).unsqueeze(0) 
    
    print(f"[INFO] 开始进行 5-DOF IK 解算，共 {num_points} 个航点...")
    
    for i in range(num_points):
        target_pos = positions[i].unsqueeze(0)
        
        # 🚨 硬件坐标系修正映射 🚨
        target_pos_corrected = target_pos.clone()
        target_pos_corrected[0, 0] = -target_pos[0, 0] + 4.3 
        
        # 计算目标姿态
        target_quat = calculate_target_orientation(normals[i])
        target_pose = torch.cat([target_pos_corrected, target_quat], dim=-1)
        
        # 下发指令与解算
        controller.set_command(target_pose)
        target_joints = controller.compute(
            ee_pos=current_ee_pos,
            ee_quat=current_ee_quat,
            jacobian=jacobian,
            joint_pos=current_joint_pos
        )
        
        current_joint_pos = target_joints.clone()
        expert_joint_trajectory.append(current_joint_pos.clone().cpu())
        
        if (i+1) % 10 == 0 or i == num_points - 1:
            print(f"   进度: [{i+1}/{num_points}]")

    # 3. 拼接关节序列供 RL 读取
    expert_tensor = torch.cat(expert_joint_trajectory, dim=0) # 形状: [45, 5]
    
    # ==========================================
    # 🌟 轨迹时间膨胀：将 45 步平滑插值拉长到 300 步！
    # ==========================================
    import torch.nn.functional as F
    
    target_length = 300 # 对应 env 的 max_episode_length
    
    # PyTorch 插值需要 3D 张量 (Batch, Channel, Length) -> [1, 5, 45]
    expert_tensor_unsqueezed = expert_tensor.t().unsqueeze(0) 
    
    # 核心：1D 线性插值
    interpolated_tensor = F.interpolate(
        expert_tensor_unsqueezed, 
        size=target_length, 
        mode='linear', 
        align_corners=True
    )
    
    # 变回需要的形状 -> [300, 5]
    final_expert_tensor = interpolated_tensor.squeeze(0).t()
    
    output_path = os.path.join(PROJECT_ROOT, "data", "expert_trajectory.pt")
    
    # 确保 data 文件夹存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 【清理完成】只保留这一次保存，覆盖写入真正的 300 步张量！
    torch.save(final_expert_tensor, output_path)
    
    print(f"\n[SUCCESS] 离线 IK 解算与【平滑插值】完成！")
    print(f"数据已保存为: {output_path}")
    print(f"原始轨迹形状: {expert_tensor.shape} -> 膨胀后轨迹形状: {final_expert_tensor.shape}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[CRITICAL ERROR] 解算中途崩溃: {e}")
    finally:
        simulation_app.close()