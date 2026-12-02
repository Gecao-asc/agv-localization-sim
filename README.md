# agv-localization-sim

基于粒子滤波（MCL）的仓库 AGV 定位仿真系统（Python）。
项目一 [agv-navigation-sim](https://github.com/Gecao-asc/agv-navigation-sim) 的姊妹篇：
项目一回答"路怎么走"（规划与控制，默认位姿真值已知），本项目回答"我在哪"——
取消真值假设，只用带噪里程计 + 模拟 2D 激光雷达做 Monte Carlo 定位，
并把估计位姿回馈 Pure Pursuit 构成定位—规划—控制闭环。

> 施工中：按 14 天计划推进，本 README 在 D14 补齐实验结果与演示图。
