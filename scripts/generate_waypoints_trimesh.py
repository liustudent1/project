# 生成喷涂航点的脚本，使用射线投射法从网格模型表面获取目标位姿
# 1. 加载网格模型，获取包围盒范围
# 2. 在 X-Y 平面上生成 Z 字形扫描路径
# 3. 从高处向下发射射线，获取与表面的交点和法向量
# 4. 计算喷枪目标位姿，结合靶距和法向量，保存为 Tensor 供统一运动学脚本读取
# 注意：生成的航点是 suboptimal 的，主要用于测试 IK 求解器和训练环境的正确性，后续会替换为更专业的路径规划算法生成更优的航点序列。
# 运行前请确保安装了 trimesh 库：pip install trimesh
# 生成的航点文件 suboptimal_waypoints.pt 包含两个键：positions (N, 3) 和 normals (N, 3)，分别表示每个航点的 XYZ 坐标和对应的法向量方向。
# 生成的航点文件 suboptimal_waypoints.pt 可被 generate_expert_via_ik.py 读取；
# 该脚本现在使用 envs.gantry_kinematics，不再使用 Link_5 Differential IK。

import trimesh
import numpy as np
import torch

def generate_zigzag_waypoints(mesh_path, step_size=0.05, standoff_distance=0.2):
    """
    使用射线投射法生成喷涂航点
    :param step_size: 光栅扫描的步长 (米)，相当于喷幅重叠率
    :param standoff_distance: 喷枪 TCP 距离工件表面的恒定靶距 (米)
    """
    print(f"[INFO] 正在加载网格模型: {mesh_path}")
    mesh = trimesh.load(mesh_path, force='mesh')
    
    # 1. 获取包围盒，确定扫描范围
    bounds = mesh.bounds
    min_bounds, max_bounds = bounds[0], bounds[1]
    
    # 2. 生成 X-Y 平面的 Z 字形扫描网格
    x_coords = np.arange(min_bounds[0], max_bounds[0], step_size)
    y_coords = np.arange(min_bounds[1], max_bounds[1], step_size)
    
    ray_origins = []
    # 构造 Z 字形 (Zig-zag) 路径
    for i, x in enumerate(x_coords):
        current_y = y_coords if i % 2 == 0 else y_coords[::-1]
        for y in current_y:
            # 从模型正上方 (Z轴高处) 向下发射射线
            ray_origins.append([x, y, max_bounds[2] + 1.0]) 
            
    ray_origins = np.array(ray_origins)
    ray_directions = np.tile([0, 0, -1], (len(ray_origins), 1)) # 全部垂直向下
    
    # 3. 批量射线求交
    print(f"[INFO] 正在发射 {len(ray_origins)} 条射线获取表面信息...")
    locations, index_ray, index_tri = mesh.ray.intersects_location(
        ray_origins=ray_origins,
        ray_directions=ray_directions
    )
    
    # 4. 计算喷枪目标位姿 (结合靶距和法向量)
    face_normals = mesh.face_normals[index_tri]
    
    target_positions = []
    target_normals = []
    
    for loc, normal in zip(locations, face_normals):
        # 喷枪目标位置 = 表面点 + 法向量方向 * 靶距
        target_pos = loc + normal * standoff_distance
        target_positions.append(target_pos)
        target_normals.append(-normal) # 喷嘴方向应该与法向量反向(对准表面)
        
    # 保存为 Tensor，供后续 IK 脚本读取
    target_positions = torch.tensor(np.array(target_positions), dtype=torch.float32)
    target_normals = torch.tensor(np.array(target_normals), dtype=torch.float32)
    
    output_data = {"positions": target_positions, "normals": target_normals}
    torch.save(output_data, "suboptimal_waypoints.pt")
    print(f"[SUCCESS] 成功生成 {len(target_positions)} 个航点，已保存至 suboptimal_waypoints.pt")

if __name__ == "__main__":
    # 请替换为你导出的 obj/stl 文件路径
    # 假设工件中心在 (1.8, 2.5, 0.1) 附近
    generate_zigzag_waypoints("D:/arm_project/source/arm_project/arm_project/robots/new/mesh_cube/mesh_cube.obj")
