# 算法与环境

[English](../algorithm.md) · **简体中文** · [选择训练任务](../../README.zh-CN.md#选择训练任务)

## 机型配置

| 机器人 | PPO | SuperMimic |
| --- | --- | --- |
| G1 | [wbc/config/g1](../../src/tasks/wbc/config/g1/) | [wbc_supermimic/config/g1](../../src/tasks/wbc_supermimic/config/g1/) |
| R1 | [wbc/config/r1](../../src/tasks/wbc/config/r1/) | [wbc_supermimic/config/r1](../../src/tasks/wbc_supermimic/config/r1/) |
| H2 | [wbc/config/h2](../../src/tasks/wbc/config/h2/) | [wbc_supermimic/config/h2](../../src/tasks/wbc_supermimic/config/h2/) |
| RP1 | [wbc/config/rp1](../../src/tasks/wbc/config/rp1/) | [wbc_supermimic/config/rp1](../../src/tasks/wbc_supermimic/config/rp1/) |

每个目录中的 `env_cfgs.py` 配置环境，`rl_cfg.py` 配置训练参数。PPO 和 SuperMimic 共用[跟踪环境](../../src/tasks/wbc/config/common.py)。SuperMimic 在对应机型的 WBC 环境上[添加世界模型训练目标](../../src/tasks/wbc_supermimic/config/common.py)。Dense 和 Sparse 共用同一套机型配置。

例如，要让 H2 的两种算法共用一项奖励调整，可以修改 [H2 的 WBC 环境](../../src/tasks/wbc/config/h2/env_cfgs.py)。只对 SuperMimic 生效的修改，放在[对应的 H2 环境](../../src/tasks/wbc_supermimic/config/h2/env_cfgs.py)的 `with_supermimic` 调用之后。

从头训练时，两种算法都使用 [H2 的探索噪声配置](../../src/tasks/wbc/config/h2/rl_cfg.py)，将髋膝关节的初始动作标准差减半。加 `--agent.hip-knee-std-scale 1.0` 可让所有关节使用相同的初始值。续训时恢复检查点中已学到的标准差。

RP1 的 PPO 和 SuperMimic 在稠密、稀疏任务中共用[初始动作标准差 0.5](../../src/tasks/wbc/config/rp1/rl_cfg.py)。28 个关节从相同的值开始，随后各自学习标准差。这样能减小训练初期踝部和上肢的目标角度波动，同时保留 PartyMimic 的 PD 增益和动作缩放。续训时恢复检查点中已学到的标准差。

在 Take102 单动作、单种子、4,096 个环境的 SuperMimic 稠密训练中，每 250 轮评测一次 EMA 策略，持续到第 4,000 轮。初始标准差为 0.5 时首次完整通过在第 1,000 轮，为 1.0 时在第 2,750 轮。这组结果仅覆盖上述动作和训练设置。

## 策略输入

策略每 20 ms 为每个可控关节输出一个目标角偏移。参考窗口取当前帧前后的 `[-8, -4, -2, 0, 1, 2, 3, 4]` 帧，超出片段的部分取最近的边界帧。

| 机型 | 本体历史 | Dense 参考 | Sparse 参考 | 双腕、双踝反馈 | Actor 输入 Dense / Sparse |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 535 | 304 | 360 | 288 | 1127 / 1183 |
| R1 | 450 | 264 | 360 | 288 | 1002 / 1098 |
| H2 | 535 | 304 | 360 | 288 | 1127 / 1183 |
| RP1 | 518 | 296 | 360 | 288 | 1102 / 1166 |

Dense 参考包含骨盆位姿和关节角，Sparse 参考包含骨盆、双腕和双踝的位姿。

两种策略的 Critic 都读取完整参考动作。分析 Critic 的力矩观测时，按 MuJoCo 的 `actuator_trnid` 核对关节顺序。部署 Actor 无需力矩输入。

## 奖励与终止

参考坐标系和终止判定使用骨盆，`tracking/root_*` 奖励跟踪躯干。Unitree 使用 `pelvis` 和 `torso_link`，RP1 使用 `base_link` 和 `waist_yaw_link`。

[仿真环境](../../src/tasks/wbc/wbc_env_cfg.py)分别计算动作跟踪和运动质量两组奖励。训练初期逐步增加踝加速度和脚底净空代价，同时降低足端腾空奖励。

防蹭地奖励以每只脚碰撞体的最低点计算离地高度。目标取参考高度，最高 2 厘米。只惩罚低于目标的部分，差值除以 5 厘米后取双脚均方，默认权重为 3.0。

骨盆高度误差超过 0.25 m 或骨盆竖轴的 Z 分量误差超过 0.8 时判为失败。动作结束或骨盆水平偏差连续 27 步达到 0.37 m 时记为超时。训练时可以从动作中途开始，完整动作的完成率请看[闭环评测](evaluation.md)。

## 策略更新

- [PPO](../../src/tasks/wbc/rl/algorithms/ppo.py) 每轮采集 32 步，按奖励组计算 GAE。默认每个训练 epoch 结束时检查各小批次 KL 的第 90 百分位数，超过目标值的两倍就停止本轮更新。
- [SuperMimic](../../src/tasks/wbc_supermimic/rl/algorithms/supermimic.py) 每轮采集一步，用回放中的连续窗口训练世界模型，预测运动状态、接触和踝加速度。预热后，策略从回放状态出发展开 32 步想象轨迹，通过可微正向运动学计算[跟踪奖励](../../src/tasks/wbc_supermimic/mdp/imagined_rewards.py)并更新 Actor。
