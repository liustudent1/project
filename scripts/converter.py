# 这个脚本用于将 CSV 格式的示教数据转换为 PyTorch Tensor，并保存为 .pt 文件，供训练脚本使用。
# 你只需要把真机/算法的数据存为 CSV 文件放在 data_source 文件夹里，然后运行这个脚本即可。
# CSV 文件应该没有表头，且每行包含 5 个数值，分别对应 X, Y, Z, RX, RY 五个自由度的关节位置。
# 例如，你可以命名你的 CSV 文件为 workpiece_A_raster.csv，然后在脚本末尾调用 build_expert_data("workpiece_A_raster") 来生成 expert_trajectory.pt。
# 注意：生成的 expert_trajectory.pt 将直接被 train.py 读取，所以请确保文件名和路径正确无误！
# 你也可以根据需要修改 build_expert_data 函数来添加数据清洗、插值重采样等功能，以适应不同来源的示教数据。

import pandas as pd
import torch
import os

# def build_expert_data(csv_name):
#     # 1. 加载 CSV
#     df = pd.read_csv(f"data_source/{csv_name}.csv", header=None)
#     # 2. 转换为 Tensor 并移动到 GPU (假设你用的是 cuda:0)
#     traj_tensor = torch.tensor(df.values, dtype=torch.float32).cuda()
#     # 3. 保存为统一的名称，供训练脚本读取
#     torch.save(traj_tensor, "expert_trajectory.pt")
#     print(f"✅ 转换完成！当前训练将使用来自 {csv_name} 的示教数据。")
# # 使用示例：只需改这一个字符串
# build_expert_data("workpiece_A_raster")

def convert_csv_to_pt(csv_file="joint_data.csv", output_file="expert_trajectory.pt"):
    print(f"📥 正在读取外部数据: {csv_file}")
    
    if not os.path.exists(csv_file):
        print(f"❌ 找不到文件 {csv_file}，请检查路径！")
        return

    # 1. 读取 CSV (假设没有表头，纯 5 列数字)
    df = pd.read_csv(csv_file, header=None)
    raw_data = df.values
    
    # 2. 核心安检：确保是 5 个自由度
    if raw_data.shape[1] != 5:
        print(f"❌ 维度错误！期望 5 列关节数据，实际有 {raw_data.shape[1]} 列。")
        return
        
    # 3. 转换为 PyTorch 张量
    # 注意：这里直接转为 float32，这是神经网络最喜欢的格式
    trajectory_tensor = torch.tensor(raw_data, dtype=torch.float32)
    
    # 4. 保存为 .pt 文件
    torch.save(trajectory_tensor, output_file)
    
    print("="*50)
    print("✅ 工业数据转化成功！")
    print(f"总帧数 (步骤): {trajectory_tensor.shape[0]} 步")
    print(f"已生成训练引擎专用文件: {output_file}")
    print("="*50)

if __name__ == "__main__":
    convert_csv_to_pt("joint_data.csv", "expert_trajectory.pt")