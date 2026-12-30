# 训练指南

[English](../training.md) · **简体中文** · [快速开始](../../README.zh-CN.md#快速开始)

## 单卡训练

选择[任务 ID 和训练模块](../../README.zh-CN.md#选择训练任务)。PPO 默认训练 4,000 轮，SuperMimic 默认训练 24,000 轮，每张 GPU 默认运行 4,096 个环境。以下示例使用自带的舞蹈动作训练 G1 五点跟踪策略。

```bash
uv run python -m scripts.wbc_supermimic.train \
  --task Unitree-G1-WBC-SuperMimic-Sparse --log-dir logs/sparse
```

Unitree 机型可将任务 ID 中的 `G1` 换成 `R1` 或 `H2`。训练 [RoboParty RP1](data.md#roboparty-rp1) 时，将 `Unitree-G1` 换成 `RoboParty-RP1`。省略 `--motion-config` 时默认加载对应机型的 [Take102](data.md#take102)。训练自己的数据时，传入对应机型的[动作源 YAML](data.md#动作源)。

每次训练使用新的日志目录。加 `--dry-run True` 可以打印最终配置，此时尚未读取动作文件或启动仿真。加 `--num-envs 32 --stop-after 2` 可以用少量环境检查数据加载和仿真。SuperMimic 需要更多步数积累回放数据后才开始更新策略。

## 多卡训练

两个入口都支持 `torchrun`。[准备好 G1 动作库](data.md#partymimic)后，运行以下命令启动四个进程，共用一个输出目录。

```bash
uv run torchrun --standalone --nproc-per-node=4 -m scripts.wbc_supermimic.train \
  --task Unitree-G1-WBC-SuperMimic --motion-config configs/local/g1.yaml \
  --log-dir logs/dense
```

大型动作源可以设置 `shard: true` 来缩短加载时间、减少每个进程的内存开销。每个进程都需要从每个源中获取可用动作。文件数少于进程数的源请关闭分片。

## 编译缓存

PPO 和 SuperMimic 默认把编译缓存写入项目的 `.cache/compiled/`，按 Python、PyTorch、Triton 和 Warp 版本分目录。用 `WBC_CACHE_ROOT` 可指定其他缓存目录。GPU 架构、软件版本或张量形状变化时，部分内核可能重新编译。SuperMimic 的 CUDA Graph 每次启动都要重新预热和捕获。

## 检查训练状态

训练指标保存在运行目录的 `metrics.jsonl`，实际使用的环境和训练配置保存在 `params/env.yaml` 和 `params/agent.yaml`。

| 指标 | 如何判断 |
| --- | --- |
| `env/nonfinite_rows_total`、`env/diverged_rows_total` | 增长时参考[训练数据检查](data.md#训练数据检查)排查 |
| `opt/grad_norm.actor` | PPO 的 Actor 梯度范数 |
| `world_model/updates` | SuperMimic 积累足够的回放数据后开始增长 |
| `fit_policy/actor_grad_norm` | 世界模型预热并开始策略更新后出现 |
| `train/stats/success` | 从采样起点跟踪到动作末尾的回合占比。完整动作的完成率见[闭环评测](evaluation.md) |

## 保存与恢复

每 1,000 轮和训练结束时保存检查点。`checkpoint_latest.pt` 指向最新快照。

以下命令从[快速开始](../../README.zh-CN.md#快速开始)保存的 PPO 检查点继续训练 1,000 轮。请使用可信的检查点，保持任务和网络结构一致。如果原来使用自定义动作源，请再次传入相同的 `--motion-config`。恢复 SuperMimic 时会重建回放缓冲区和仿真状态。

```bash
uv run python -m scripts.wbc.train --task Unitree-G1-WBC \
  --checkpoint logs/train/checkpoint_latest.pt \
  --max-iterations 1000 --log-dir logs/ppo-resumed
```
