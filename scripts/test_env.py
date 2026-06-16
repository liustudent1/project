# 测试环境脚本
# 这个脚本用于测试我们之前定义的 PaintingEnvCfg 环境配置是否能够正确加载和运行。它会创建环境实例，执行一些随机动作，并观察环境的响应。
# 请确保在运行这个脚本之前已经正确设置了环境配置，并且你的 USD 文件路径是正确的。

import argparse
import math

from isaaclab.app import AppLauncher

# 1. 初始化 IsaacLab 仿真 App (必须在导入其他模块前执行)
parser = argparse.ArgumentParser(description="Test Painting Robot Environment.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. 导入必要的库和刚才写的配置
import torch
from isaaclab.envs import ManagerBasedRLEnv

from envs.env_cfg import PaintingEnvCfg


def main():
    # 实例化配置和环境
    cfg = PaintingEnvCfg()
    # ✅ 安全：测试环境仅需 4 个并行环境
    cfg.scene.num_envs = 4
    env = ManagerBasedRLEnv(cfg=cfg)

    print(f"[INFO] 环境加载成功！动作空间维度: {env.action_manager.total_action_dim}")
    print(f"[INFO] 并行环境数: {env.num_envs}")
    print("[INFO] 按 Ctrl+C 停止测试")

    count = 0
    max_steps = 1000  # ✅ 安全：最多 1000 步后自动退出

    # 3. 仿真主循环
    while simulation_app.is_running() and count < max_steps:
        with torch.inference_mode():
            # 每 200 步重置一次环境
            if count % 200 == 0:
                env.reset()
                print("[INFO] 环境已重置")

            # 生成随机动作 (测试关节是否能正常响应)
            # 这里生成服从标准正态分布的随机张量作为关节目标位置
            # 注释掉下面这行随机动作
            # random_actions = torch.randn(env.num_envs, env.action_manager.total_action_dim, device=env.device)

            # 改成全 0 动作，让它保持原位
            # zero_actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
            # env.step(zero_actions)

            # 【新加这一行】强行调用一下传感器，逼迫底层渲染射线！
            if count % 50 == 0:
                print(f"当前步数: {count}，射线正在扫描...")

            # 步进环境
            # env.step(random_actions)
            count += 1

            # # ================= 新增：平滑扫射测试 =================
            # # 利用 count 生成一个随时间缓慢变化的数值 (正弦波，幅度为 2.0 弧度/米)
            # t = count * 0.015
            # sweep_val = torch.sin(torch.tensor(t, device=env.device)) * 2.0

            # # 让 64 个机器人的所有关节都同步执行这个平滑动作
            # sweep_actions = sweep_val.expand(env.num_envs, env.action_manager.total_action_dim)

            # env.step(sweep_actions)
            # =====================================================
            # =================
            # 生成一个时间变量
            t = count * 0.015
            # 生成 5 个自由度各自的动作 (假设前3个是移动，后2个是旋转)
            # 我们让移动副动 3 米，旋转副动 1.5 弧度 (约85度)
            # 拼装成一个包含 5 个数值的张量 (请根据你真实的关节顺序调整！)
            # 这里的顺序假设是：[移动X, 移动Y, 移动Z, 旋转1, 旋转2]
            action_array = [
                math.sin(t) * 0.5,     # X 轴跑 3 米
                math.sin(t * 1.2) * 0.5,  # Y 轴跑 2 米 (频率稍微错开一点，看着更生动)
                math.sin(t * 1.5) * 0.5,  # Z 轴上下 1 米
                math.sin(t) * 1.5,     # 旋转 1
                math.sin(t) * 1.5,     # 旋转 2
            ]

            sweep_val = torch.tensor(action_array, device=env.device)
            # 动作空间 6 维：5 关节 + 1 喷枪开关
            sweep_actions = sweep_val.repeat(env.num_envs, 1)
            # 第 6 维 (喷枪开关) 始终为 1 (开启喷枪)
            if sweep_actions.shape[1] < 6:
                trigger = torch.ones(env.num_envs, 1, device=env.device)
                sweep_actions = torch.cat([sweep_actions, trigger], dim=1)

            # env.step(sweep_actions)
            # ================= 新增：接收环境反馈并打印计分板 =================
            # env.step() 会返回 5 个极其重要的数据：
            # obs: 观察数据 (喷枪位置、关节角度等)
            # rewards: 64个机器人的得分
            # terminated: 是否因为撞毁/失败而终止
            # truncated: 是否因为超时而终止
            # info: 其他日志信息
            _, rewards, _, _, _ = env.step(sweep_actions)

            # 为了防止满屏刷屏，我们每 10 步播报一次 0 号机器人的得分
            if count % 10 == 0:
                # rewards[0] 就是第 0 号机器人的实时得分
                current_score = rewards[0].item()

                # 弄个显眼的打印格式
                if current_score > 1.2:  # 基础存活分是 1.0 左右，超过 1.2 说明射线打中目标发奖金了！
                    print(f"🎯 [命中目标!] 步数: {count:04d} | 0号机器人狂赚: {current_score:.4f} 分 🚀🚀🚀")
                else:
                    print(f"   [正在寻找...] 步数: {count:04d} | 当前底薪: {current_score:.4f} 分")
            # ===============================================================

    # 关闭环境
    print(f"[INFO] 测试完成，共 {count} 步。正常退出。")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
