"""仿真主循环（规划书 §4.1，D6 起逐步拼装，D12 完成三模式开关）。

每步顺序：Pure Pursuit(真值) -> 运动学真值积分 -> 里程计增量 ->
每 update_every_steps 步: 生成扫描 -> MCL.step -> 记录三位姿与误差。
实验四把控制输入来源做成参数 control_source in {"truth", "odom", "mcl"}。
真值只许进"生成扫描/增量"与"评估"两处，禁止进 MCL 的任何输入（规划书 §16 头号风险）。
"""

from __future__ import annotations


def run_episode(*args, **kwargs):
    raise NotImplementedError("TODO (D6 起): 按文件头顺序拼装主循环。")
