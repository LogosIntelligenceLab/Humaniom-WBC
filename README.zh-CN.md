# Humaniom-WBC

[English](README.md) · **简体中文** · [技术博客](https://logosintelligence.ai/research/humaniom-wbc/) · [Hugging Face](https://huggingface.co/SuLvXiangXin/Humaniom-WBC-G1-v1.0) · [部署工作台](https://github.com/LogosIntelligenceLab/Sim2real-Workbench)

Humaniom-WBC 是人形机器人全身控制框架，支持 Unitree G1、R1、H2 和 RoboParty RP1。你可以在 MuJoCo Warp 中训练动作跟踪策略，导出 ONNX 模型，并在 MuJoCo 中进行闭环评测。

**PPO** 直接从仿真轨迹学习。**SuperMimic** 训练世界模型，用预测的轨迹更新策略。两种算法共用动作数据、跟踪环境、奖励和终止条件。详见[算法与环境](docs/zh-CN/algorithm.md)。

## 快速开始

使用 Linux x86-64、Python 3.11 和 [uv](https://docs.astral.sh/uv/)。请在仓库根目录运行以下命令。首次执行 `uv run` 时会安装项目依赖，即使只用 CPU 评测，也会安装 CUDA 版 PyTorch。

### 在 CPU 上试用 G1 预训练策略

**Humaniom-WBC-G1-v1.0** 是用 SuperMimic 训练的 Unitree G1 Dense 策略。下载 EMA 版 ONNX 模型和配套配置，即可用仓库自带的 [Take102 舞蹈](docs/zh-CN/data.md#take102)进行闭环评测。

```bash
uvx --from huggingface_hub hf download SuLvXiangXin/Humaniom-WBC-G1-v1.0 \
  policy.onnx policy.yaml --local-dir checkpoints/g1-pretrained
uv run python -m scripts.wbc.eval_sim2real --device cpu \
  --policy checkpoints/g1-pretrained/policy.yaml \
  --motions examples/g1 --output-dir logs/g1-pretrained
```

在 `logs/g1-pretrained/summary.json` 中查看完成情况和跟踪误差。我们还用 CPU 跑了 [MotionDecode 完整评测](https://huggingface.co/SuLvXiangXin/Humaniom-WBC-G1-v1.0#motiondecode-evaluation)，该策略完成了 228 段动作中的 220 段。

### 训练 G1 策略

训练需要支持 BF16 的 NVIDIA GPU。锁文件指定了 CUDA 12.8 版 PyTorch。运行以下命令，用同一段舞蹈训练 G1 策略。

```bash
uv sync --locked
uv run python -m scripts.wbc.train --task Unitree-G1-WBC --log-dir logs/train
```

每款机器人都附带一段约 29 秒的示例动作，省略 `--motion-config` 即可使用。训练指标写入 `logs/train/metrics.jsonl`，`logs/train/checkpoint_latest.pt` 指向最新检查点。每次训练请使用新的日志目录。

## 选择训练任务

Unitree 机型可将任务 ID 中的 `G1` 换成 `R1` 或 `H2`。训练 [RoboParty RP1](docs/zh-CN/data.md#roboparty-rp1) 时，将 `Unitree-G1` 换成 `RoboParty-RP1`。参考输入也由任务 ID 指定。

| 算法 | 训练模块 | Dense 任务 ID | Sparse 任务 ID |
| --- | --- | --- | --- |
| PPO | `scripts.wbc.train` | `Unitree-G1-WBC` | `Unitree-G1-WBC-Sparse` |
| SuperMimic | `scripts.wbc_supermimic.train` | `Unitree-G1-WBC-SuperMimic` | `Unitree-G1-WBC-SuperMimic-Sparse` |

- **Dense** 跟踪骨盆位姿和全部关节角。
- **Sparse** 跟踪骨盆、双腕和双踝的位姿，适合五点遥操作。

两种任务都使用完整的机器人动作训练，环境会自动提取 Sparse 所需的五个目标。每张 GPU 默认运行 4,096 个环境。PPO 默认训练 4,000 轮，SuperMimic 默认训练 24,000 轮。

使用 PPO 训练时，建议增加每张 GPU 上的环境数，以获得更好的训练效果。

## 多动作训练

训练 G1 时，可以从 [PartyMimic 动作库](https://roboparty.github.io/PartyMimic/#data)入手。它提供的公开方案可构建 10,745 段动作，共约 41 小时。按照[数据准备指南](docs/zh-CN/data.md#partymimic)可以构建完整动作库，也可以先用 40 段 LAFAN1 动作。完整方案需要申请 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 访问权限。

构建完整动作库后，将下面的配置保存为 `configs/local/g1.yaml`。Humaniom-WBC 可直接读取这些 mjlab NPZ 文件。

```yaml
sources:
  motions:
    path: data/PartyMimic/data/motions/g1_mix
    layout: mjlab_g1
    weight: 1.0
    shard: true
```

使用[自己的 NPZ 数据](docs/zh-CN/data.md#动作源)时，将 `path` 指向对应机型的文件或目录。原生 `qpos` 文件无需填写 `layout`，单个文件请去掉 `shard`。G1 动作需要先重定向到 R1、H2 或 RP1 才能用于对应机型。

```bash
uv run python -m scripts.wbc_supermimic.train \
  --task Unitree-G1-WBC-SuperMimic --motion-config configs/local/g1.yaml \
  --log-dir logs/g1-multi
```

### 单机多卡训练

将 `--nproc-per-node` 设为 GPU 数量。以下示例在单机 4 张 GPU 上共运行 16,384 个环境。

```bash
uv run torchrun --standalone --nproc-per-node=4 -m scripts.wbc_supermimic.train \
  --task Unitree-G1-WBC-SuperMimic --motion-config configs/local/g1.yaml \
  --log-dir logs/g1-4gpu
```

训练 PPO 时，按上表同时替换训练模块和任务 ID。数据分片、编译缓存、训练指标和断点恢复见[训练指南](docs/zh-CN/training.md)。

## 导出 ONNX 与评测

导出快速开始中训练的检查点。脚本会用 32 组输入对比 PyTorch 和 ONNX Runtime 的输出，结果写入 `validation.json`。请将 `policy.yaml` 和 `policy.onnx` 放在同一目录。

```bash
uv run python -m scripts.wbc.export \
  --checkpoint logs/train/checkpoint_latest.pt --output-dir logs/deploy
```

G1 默认使用 [Sim2Real](https://github.com/EGalahad/sim2real) 的 228 段 MotionDecode 动作评测。R1、H2 和 RP1 请使用[对应机型的自定义动作](docs/zh-CN/evaluation.md#自定义动作)。

```bash
uv run python -m scripts.wbc.eval_sim2real.download
uv run python -m scripts.wbc.eval_sim2real \
  --policy logs/deploy/policy.yaml --output-dir logs/eval
```

在 `logs/eval/summary.json` 的 `motiondecode` 中查看完成数和跟踪误差。逐条结果见 `motions.csv`。与[官方动作跟踪排行榜](https://haoyangweng.pages.dev/sim2real/zh-Hans/leaderboard/)对比全身位置误差时，请勾选四组动作。后端差异、CPU 评测和计分规则见[评测说明](docs/zh-CN/evaluation.md)。

<details>
<summary>开发与测试</summary>

```bash
uv run ruff check .
uv run ruff format --check .
uv run python -m pytest -q
```

在支持 BF16 和 CUDA Graph 的 NVIDIA GPU 上运行完整测试，包括 GPU 仿真、训练和断点恢复。

```bash
WBC_TEST_TRAINING=1 uv run python -m pytest -q
```

</details>

## 引用

如果你的研究使用了 Humaniom-WBC，欢迎引用技术博客或相关论文。

**[技术博客](https://logosintelligence.ai/research/humaniom-wbc/)**

```bibtex
@misc{gu2026humaniomwbcblog,
  title        = {{Humaniom-WBC}: A Unified System for High-Fidelity Humanoid Whole-Body Data Collection},
  author       = {Gu, Chun and Song, Nan and Zhang, Juntong and Li, Jingyu and Wei, Xiaofei and Zhang, Li},
  year         = {2026},
  howpublished = {Technical blog},
  url          = {https://logosintelligence.ai/research/humaniom-wbc/}
}
```

**[SMR 论文](https://logosintelligencelab.github.io/SMR/)**

```bibtex
@article{gu2026smr,
  title   = {{SMR}: Learning Streaming Motion Retargeting from Human Motion Semantics},
  author  = {Gu, Chun and Zhang, Juntong and Li, Jingyu and Zhang, Li},
  journal = {arXiv preprint},
  year    = {2026}
}
```

**Humaniom-WBC 论文（即将发布）**

```bibtex
@article{gu2027humaniomwbc,
  title   = {{Humaniom-WBC}: A Unified System for High-Fidelity Humanoid Whole-Body Data Collection},
  author  = {Gu, Chun and Song, Nan and Zhang, Juntong and Li, Jingyu and Wei, Xiaofei and Zhang, Li},
  journal = {arXiv preprint},
  year    = {2027}
}
```

## 致谢

Built on [MimicLite](https://github.com/EGalahad/mimic-lite), [SuperMimic](https://github.com/HybridRobotics/supermimic), [Sim2Real](https://github.com/EGalahad/sim2real), [mjlab](https://github.com/mujocolab/mjlab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), and [Unitree RL mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab).

[Apache License 2.0](LICENSE)
