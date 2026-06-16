import os
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def generate_raster_trajectory(total_steps=300, standoff=0.35):
    """
    生成标准光栅扫描轨迹：X 轴横向来回扫、Z 轴逐行下降、Y 轴恒定靶距。

    板材：X∈[-0.5, 4.5], Y面=2.0, Z∈[0.49, 1.99]
    喷枪：Y=2.35 恒定，在 XZ 平面横扫
    """
    # 板参数 (X∈[2.0,4.0], Z∈[0.49,1.99], Y面=2.0, 靶距=0.35→喷枪Y=2.35)
    board_x_center = 1.5
    board_z_center = 1.24
    board_w = 2.5
    board_h = 1.5
    margin = 0.15
    spray_y = 2.0 + standoff  # 2.35 恒定

    x_min = board_x_center - board_w / 2 + margin  # 0.40
    x_max = board_x_center + board_w / 2 - margin  # 2.60
    z_top = board_z_center + board_h / 2 - margin  #  1.84
    z_bot = board_z_center - board_h / 2 + margin  #  0.64

    num_rows = 10

    print(f"[INFO] 生成光栅扫描轨迹：{num_rows} 行，X∈[{x_min:.2f},{x_max:.2f}]，Z∈[{z_bot:.2f},{z_top:.2f}]，Y={spray_y:.2f}恒定")

    # 生成每行端点（XZ 平面）
    row_z = np.linspace(z_top, z_bot, num_rows)
    waypoints = []
    for i, z in enumerate(row_z):
        if i % 2 == 0:
            waypoints.append([x_min, z])
            waypoints.append([x_max, z])
        else:
            waypoints.append([x_max, z])
            waypoints.append([x_min, z])

    waypoints = np.array(waypoints)  # [M, 2] — (X, Z)

    # 计算累积路径长度
    segments = np.diff(waypoints, axis=0)
    seg_lens = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cumulative[-1]
    print(f"[INFO] 光栅路径总长: {total_len:.2f}m，{len(waypoints)} 个拐点")

    # 匀速插值到 total_steps 步
    sample_dists = np.linspace(0, total_len, total_steps)
    positions = np.zeros((total_steps, 3))
    normals = np.zeros((total_steps, 3))
    seg_idx = 0

    for step_i, d in enumerate(sample_dists):
        while seg_idx < len(seg_lens) and d > cumulative[seg_idx + 1]:
            seg_idx += 1
        if seg_idx >= len(seg_lens):
            seg_idx = len(seg_lens) - 1

        local_d = d - cumulative[seg_idx]
        t = local_d / seg_lens[seg_idx] if seg_lens[seg_idx] > 0 else 0.0
        t = np.clip(t, 0.0, 1.0)

        xz = (1 - t) * waypoints[seg_idx] + t * waypoints[seg_idx + 1]
        # (X, Y=2.35恒定, Z)
        positions[step_i] = [xz[0], spray_y, xz[1]]

    # 法向量指向 -Y 方向（喷枪正对板材）
    normals[:] = [0.0, -1.0, 0.0]

    # 保存
    output_data = {
        "positions": torch.tensor(positions, dtype=torch.float32),
        "normals": torch.tensor(normals, dtype=torch.float32),
    }

    output_path = os.path.join(PROJECT_ROOT, "data", "optimized_aco_waypoints.pt")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(output_data, output_path)
    print(f"[SUCCESS] 光栅扫描轨迹已保存至 {output_path}")
    print(f"  形状: positions {positions.shape}, normals {normals.shape}")
    print(f"  X 范围: [{positions[:,0].min():.3f}, {positions[:,0].max():.3f}]")
    print(f"  Y 范围: [{positions[:,1].min():.3f}, {positions[:,1].max():.3f}] (恒定)")
    print(f"  Z 范围: [{positions[:,2].min():.3f}, {positions[:,2].max():.3f}]")


if __name__ == "__main__":
    generate_raster_trajectory(total_steps=300, standoff=0.35)
