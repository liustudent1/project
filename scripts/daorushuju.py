import torch
import pandas as pd
import numpy as np

def convert_csv_to_pt(csv_path="human_demo.csv", save_path="expert_trajectory.pt"):
    """
    将外部算法或人工示教的 CSV 转换为 Isaac Lab RL 可用的 PT 张量
    """
    print(f"正在读取外部示教文件: {csv_path} ...")
    
    # 1. 读取 CSV 文件 (假设没有表头，或者你手动跳过表头)
    # 假设列顺序就是: X, Y, Z, RX, RY
    try:
        df = pd.read_csv(csv_path, header=None)
    except FileNotFoundError:
        print("❌ 找不到 CSV 文件，请检查路径！")
        return

    # 2. 提取数据为 Numpy 数组
    raw_data = df.values
    
    # 3. 数据清洗与核对 (确保是 5 个自由度)
    if raw_data.shape[1] != 5:
        raise ValueError(f"❌ 数据维度错误！期望 5 列，实际检测到 {raw_data.shape[1]} 列。")
        
    # 4. (可选) 如果采集的频率和仿真的频率不同，在这里使用 scipy.interpolate 进行插值重采样
    # ...
    
    # 5. 转换为 PyTorch FloatTensor
    trajectory_tensor = torch.tensor(raw_data, dtype=torch.float32)
    
    # 6. 保存为 RL 环境所需的标准格式
    torch.save(trajectory_tensor, save_path)
    
    print("="*50)
    print("✅ 外部数据接入成功！")
    print(f"轨迹总帧数: {trajectory_tensor.shape[0]} 步")
    print(f"数据格式: {trajectory_tensor.shape}")
    print(f"已生成训练专用文件: {save_path}")
    print("现在你可以直接运行 train.py 进行模仿学习了！")
    print("="*50)

if __name__ == "__main__":
    # 你只需要把真机/算法的数据存为 human_demo.csv 放同级目录即可
    convert_csv_to_pt(csv_path="human_demo.csv")