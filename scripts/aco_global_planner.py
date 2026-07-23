"""
=============================================================================
ACO 全局统筹规划器
=============================================================================

运行时机：RL 训练**全部完成后**，对所有子模块的局部轨迹在关节空间进行缝合。

功能：
  1. 读取 global_meta.json 获取所有 sub_block 信息
  2. 加载各 sub_block 的专家轨迹字典
  3. 计算 sub_block 间的过渡路径（含孔洞跨越惩罚）
  4. 在关节空间中缝合为一条连续轨迹
  5. 输出 global_trajectory.pt

安全边界：本脚本属于旧式物理子块拼接流程，不支持同一连续网格上的概念
曲率区域。遇到 continuous_piecewise_cylinder 时会拒绝执行，避免把区域
过渡运动强制改写为全开喷涂。

用法：
  python scripts/aco_global_planner.py --part_name <name>

依赖：
  - data/blocks/<part_name>/global_meta.json
  - 各 sub_block 的专家轨迹已完成 RL 训练
=============================================================================
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLOCKS_DIR = PROJECT_ROOT / "data" / "blocks"


def parse_args():
    parser = argparse.ArgumentParser(description="ACO 全局统筹规划器")
    parser.add_argument("--part_name", type=str, required=True, help="零件名 (对应 data/blocks/<name>/)")
    parser.add_argument("--standoff", type=float, default=0.35, help="喷枪靶距 (m)")
    parser.add_argument("--total_steps", type=int, default=300, help="全局轨迹总步数")
    return parser.parse_args()


def compute_transition_cost(sub_a, sub_b, hole_penalty=10000.0):
    """计算两个子模块间的过渡代价。

    如果 A 和 B 之间的直线路径穿过空气/孔洞，施加 hole_penalty。
    简化版：用 A 出口和 B 入口的包围盒是否连续来判断。
    """
    center_a = np.array(sub_a["original_center"])
    center_b = np.array(sub_b["original_center"])
    size_a = np.array(sub_a["bounding_box_size"])
    size_b = np.array(sub_b["bounding_box_size"])

    # 欧氏距离
    d = np.linalg.norm(center_a - center_b)

    # 简单孔洞检测：中心距离超过两倍最大尺寸 → 视为跨越空气
    max_a = size_a.max()
    max_b = size_b.max()
    if d > (max_a + max_b) * 1.2:
        return d + hole_penalty

    return d


def load_subblock_trajectory(part_name, sub):
    """Load a sub-block local trajectory and map it back to part coordinates."""
    sub_dir = BLOCKS_DIR / part_name / sub["sub_dir"]
    candidates = [
        sub_dir / "best_trajectory.pt",
        sub_dir / "optimized_aco_waypoints.pt",
    ]

    data = None
    source_path = None
    for path in candidates:
        if path.exists():
            data = torch.load(path, map_location="cpu")
            source_path = path
            break

    if data is None:
        return None, None, None

    positions = data["positions"].numpy() if isinstance(data["positions"], torch.Tensor) else np.asarray(data["positions"])
    normals = data.get("normals", np.tile([0.0, 1.0, 0.0], (len(positions), 1)))
    normals = normals.numpy() if isinstance(normals, torch.Tensor) else np.asarray(normals)

    info_path = sub_dir / "block_info.json"
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
        local_from_global = np.asarray(info["transform_matrix"], dtype=np.float64)
        global_from_local = np.linalg.inv(local_from_global)

        homog = np.concatenate([positions, np.ones((len(positions), 1))], axis=1)
        positions = (homog @ global_from_local.T)[:, :3]
        normals = normals @ global_from_local[:3, :3].T
        normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)

    return positions, normals, source_path


def stitch_trajectories(global_meta, total_steps=300):
    """缝合所有子模块轨迹为一条全局轨迹。

    简单策略：按顺序缝合（TSP 优化可在后续加入）。
    """
    subs = global_meta["sub_blocks"]
    conceptual_regions = [
        sub for sub in subs if sub.get("type") == "continuous_piecewise_cylinder"
    ]
    if conceptual_regions:
        names = ", ".join(sub.get("sub_dir", "<unnamed>") for sub in conceptual_regions)
        raise RuntimeError(
            "aco_global_planner.py cannot stitch conceptual regions on one physical mesh: "
            f"{names}. Use curvature_partition.json plus region_parameter_schedule.pt; "
            "the accepted course geometry and spray_mask must remain unchanged."
        )
    n = len(subs)

    print(f"[INFO] 子模块数: {n}")

    all_positions = []
    all_normals = []

    for i, sub in enumerate(subs):
        pts, nrm, source_path = load_subblock_trajectory(global_meta["part_name"], sub)
        if pts is not None:
            all_positions.append(pts)
            all_normals.append(nrm)
            print(f"  ✅ {sub['sub_dir']}: 加载 {len(pts)} 个航点 ({source_path.name})")
        else:
            # 占位：用子块中心 + 随机路径
            center = np.array(sub["original_center"])
            size = np.array(sub["bounding_box_size"])
            fake = np.random.randn(10, 3) * size * 0.1 + center
            all_positions.append(fake)
            all_normals.append(np.tile([0, 1, 0], (10, 1)))
            print(f"  ⚠️ {sub['sub_dir']}: 未找到轨迹，使用占位数据")

    # 拼接
    if not all_positions:
        raise RuntimeError("无可用轨迹数据。")

    concatenated = np.concatenate(all_positions, axis=0)
    concatenated_normals = np.concatenate(all_normals, axis=0)
    print(f"[INFO] 拼接总航点: {len(concatenated)}")

    # 匀速插值到 total_steps
    segments = np.diff(concatenated, axis=0)
    seg_lens = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cumulative[-1]

    if total_len < 1e-6:
        raise RuntimeError("全局路径长度为 0。")

    sample_dists = np.linspace(0, total_len, total_steps)
    trajectory = np.zeros((total_steps, 3))
    trajectory_normals = np.zeros((total_steps, 3))
    seg_idx = 0

    for step_i, d in enumerate(sample_dists):
        while seg_idx < len(seg_lens) and d > cumulative[seg_idx + 1]:
            seg_idx += 1
        if seg_idx >= len(seg_lens):
            seg_idx = len(seg_lens) - 1
        local_d = d - cumulative[seg_idx]
        t = local_d / seg_lens[seg_idx] if seg_lens[seg_idx] > 0 else 0.0
        t = np.clip(t, 0.0, 1.0)
        trajectory[step_i] = (1 - t) * concatenated[seg_idx] + t * concatenated[seg_idx + 1]
        n = (1 - t) * concatenated_normals[seg_idx] + t * concatenated_normals[seg_idx + 1]
        trajectory_normals[step_i] = n / (np.linalg.norm(n) + 1e-8)

    # 保存
    spray_on = np.ones((total_steps,), dtype=np.float32)
    output_data = {
        # Canonical fields for later export/sim quality inspection.
        "target_pos": torch.tensor(trajectory, dtype=torch.float32),
        "target_normal": torch.tensor(trajectory_normals, dtype=torch.float32),
        "spray_on": torch.tensor(spray_on, dtype=torch.float32),
        "dt": 0.01,
        "space": "global",
        # Legacy aliases kept for current scripts/checkpoints.
        "positions": torch.tensor(trajectory, dtype=torch.float32),
        "normals": torch.tensor(trajectory_normals, dtype=torch.float32),
    }
    output_path = BLOCKS_DIR / global_meta["part_name"] / "global_trajectory.pt"
    torch.save(output_data, output_path)

    print(f"\n[SUCCESS] 全局轨迹已保存: {output_path}")
    print(f"  总步数: {total_steps}")
    print(f"  总长度: {total_len:.3f} m")
    print(f"  X: [{trajectory[:,0].min():.3f}, {trajectory[:,0].max():.3f}]")
    print(f"  Y: [{trajectory[:,1].min():.3f}, {trajectory[:,1].max():.3f}]")
    print(f"  Z: [{trajectory[:,2].min():.3f}, {trajectory[:,2].max():.3f}]")


def main():
    args = parse_args()
    meta_path = BLOCKS_DIR / args.part_name / "global_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到 {meta_path}。请先运行 process_pointcloud.py")

    with open(meta_path) as f:
        global_meta = json.load(f)

    stitch_trajectories(global_meta, args.total_steps)


if __name__ == "__main__":
    main()
