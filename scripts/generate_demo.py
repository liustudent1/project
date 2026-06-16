# ==============================================================================
# 工业级示教轨迹生成器 (智能适配“负号反转”坐标系)
# ==============================================================================

import torch
import numpy as np


def generate_industrial_raster_trajectory():
    print("[INFO] 🛠️ 正在计算 Y-Z 平面自上而下的喷涂轨迹 (自动处理关节负号翻转)...")

    # =================================================================
    # 1. 物理真实意图 (Physical Intent) - 以你肉眼看到的真实世界为准！
    # =================================================================
    # 假设板材真实物理位置在 X = +1.5 米
    # 我们希望龙门架往前开到 +0.7 米的位置 (给机械臂留出 0.3 米的最佳喷涂距离)
    physical_x = 0.7

    # Y 轴：我们希望它在真实的物理空间里，从 -0.5 扫射到 +1.5 (宽度 2 米)
    physical_y_min, physical_y_max = -0.5, 1.5

    # Z 轴：我们希望它在真实的物理空间里，从 0.6 下降到 0.1
    physical_z_top, physical_z_bottom = 0.6, 0.1

    row_spacing = 0.1  # 换行高度 10 厘米
    num_total_steps = 800

    # =================================================================
    # 2. 生成物理空间的路点 (自上而下扫射)
    # =================================================================
    waypoints_physical = []
    current_z = physical_z_top
    going_right = True

    while current_z >= physical_z_bottom:
        if going_right:
            waypoints_physical.append([physical_y_min, current_z])
            waypoints_physical.append([physical_y_max, current_z])
        else:
            waypoints_physical.append([physical_y_max, current_z])
            waypoints_physical.append([physical_y_min, current_z])

        current_z -= row_spacing

        if current_z >= physical_z_bottom:
            if going_right:
                waypoints_physical.append([physical_y_max, current_z])
            else:
                waypoints_physical.append([physical_y_min, current_z])

        going_right = not going_right

    waypoints_physical = np.array(waypoints_physical)

    # =================================================================
    # 3. 匀速插值计算 (生成轨迹曲线)
    # =================================================================
    total_length = sum(
        np.linalg.norm(waypoints_physical[i + 1] - waypoints_physical[i])
        for i in range(len(waypoints_physical) - 1)
    )
    trajectory = torch.zeros((num_total_steps, 5))

    current_step = 0
    for i in range(len(waypoints_physical) - 1):
        segment_length = np.linalg.norm(waypoints_physical[i + 1] - waypoints_physical[i])
        steps = int((segment_length / total_length) * num_total_steps)
        if i == len(waypoints_physical) - 2:
            steps = num_total_steps - current_step

        # 先把物理 Y 和 Z 存进矩阵
        step_slice = slice(current_step, current_step + steps)
        trajectory[step_slice, 1] = torch.linspace(waypoints_physical[i][0], waypoints_physical[i + 1][0], steps)
        trajectory[step_slice, 2] = torch.linspace(waypoints_physical[i][1], waypoints_physical[i + 1][1], steps)
        current_step += steps

    trajectory[:, 0] = physical_x  # 填入物理 X

    # =================================================================
    # 4. 坐标系负号翻转 (COORDINATE SIGN REVERSAL)
    #
    # 🔧 临时补偿：URDF 导入 USD 时关节方向被反转，导致前三个平移轴
    #    (X, Y, Z) 的电机指令方向与真实物理世界方向相差一个负号。
    #    在对 USD 文件本身做关节轴修正之前，此处将轨迹 ×-1 作为补救。
    #
    # TODO: 在 Isaac Sim URDF Importer 中勾选 "Fix Joint Origins" 重新导出
    #       USD，或手动编辑 USD 中 PhysicsJoint 的 axis 字段，即可移除此 hack。
    # =================================================================
    trajectory[:, 0:3] = -trajectory[:, 0:3]

    # 旋转轴锁定端平 (0 不受正负号影响)
    trajectory[:, 3] = 0.0
    trajectory[:, 4] = 0.0

    torch.save(trajectory, "expert_trajectory.pt")

    print("=" * 60)
    print("✅ 智能防反转轨迹已生成！")
    print(f"👉 物理意图: 龙门架 X 停在 {physical_x}，Y 扫射 [{physical_y_min}, {physical_y_max}]")
    print(f"🤖 实际灌入电机的 X 指令: {-physical_x}")
    print("=" * 60)


if __name__ == "__main__":
    generate_industrial_raster_trajectory()
