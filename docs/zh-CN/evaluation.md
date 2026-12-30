# ONNX 导出与 Sim2Real 评测

[English](../evaluation.md) · **简体中文** · [快速开始](../../README.zh-CN.md#快速开始)

## G1 评测集

在仓库根目录运行以下命令，下载并校验 [Sim2Real 固定版本](https://github.com/EGalahad/sim2real/blob/0ea97bb67b5135a1c671bf3ed3ad80fcd32554b7/scripts/tracking_experiment/manifests/motiondecode.json)的四组 MotionDecode 动作（共 228 条）。

```bash
uv run python -m scripts.wbc.eval_sim2real.download
```

默认目录为 `data/eval/motiondecode/`。重复运行会跳过校验通过的文件。使用其他目录时，下载和评测命令都加上 `--datasets-root <目录>`。

G1 的 CPU 和 GPU 评测均采用 [Sim2Real 的关节扭矩上限](https://github.com/EGalahad/sim2real/blob/0ea97bb67b5135a1c671bf3ed3ad80fcd32554b7/sim2real/config/robots/g1.py#L235-L265)。髋关节俯仰和侧摆为 88 N·m，腕关节俯仰和偏航为 5 N·m。训练仍使用原有的 Mode 15 参数。

所有机型在编译模型前设置关节转子惯量和摩擦力，重置时执行一次前向动力学计算，初始化约束求解器。G1 参考动作先用 FP32 重采样到 50 Hz，再对关节角、各身体的世界位置和四元数分别做 FP16 量化。参考轨迹的局部位移和末端旋转保留 Sim2Real 的 FP16 中间运算，骨盆朝向按首帧校准。策略输入仍为 FP32。

部署 R1、H2 和 RP1 的 Dense 策略时，请检查导出的 `policy.yaml`。若 `motion.heading` 为 `twist`，将参考骨盆四元数的 `(w, 0, 0, z)` 分量归一化得到朝向，倒置时的处理见 [twist_yaw_quat](../../src/tasks/wbc/utils/math.py)。没有该字段的旧策略和 G1 仍使用坐标轴投影。

`summary.json` 记录物理后端、ONNX Runtime 版本、GPU 批大小和 G1 对照的 Sim2Real 版本。与历史权重比较时，应使用同一版评测器和相同参数重新评测。即使使用同一权重，接触动作的闭环轨迹也可能因数值差异而分叉。[正式榜单](https://haoyangweng.pages.dev/sim2real/zh-Hans/leaderboard/)以官方评测脚本为准。

## GPU 并行评测

默认使用 MuJoCo Warp 和 ONNX Runtime CUDA，每批最多 96 条动作。显存不足时可加 `--batch-size 32`。首次使用或更新依赖后，先运行 `uv sync --locked`。

```bash
uv run python -m scripts.wbc.export \
  --checkpoint logs/train/checkpoint_latest.pt --output-dir logs/deploy

uv run python -m scripts.wbc.eval_sim2real \
  --policy logs/deploy/policy.yaml --output-dir logs/eval
```

也可以直接在 GPU 上评测 PyTorch 检查点，跳过导出。导出和直接评测默认使用当前 Actor。使用 SuperMimic 的 EMA 权重时，在含 `--checkpoint` 的命令中加 `--ema`。

```bash
uv run python -m scripts.wbc.eval_sim2real \
  --checkpoint logs/train/checkpoint_latest.pt --output-dir logs/eval-pt
```

## CPU 评测

CPU 模式使用和 [Sim2Real 排行榜](https://github.com/EGalahad/sim2real/blob/0ea97bb67b5135a1c671bf3ed3ad80fcd32554b7/docs/tutorials/cross-codebase-evaluation.md) 相同的 MuJoCo 和 CPU ONNX Runtime，逐条运行。两种模式共用计分规则，物理求解和浮点精度差异可能影响闭环结果。比较策略时建议使用同一模式。

```bash
uv run python -m scripts.wbc.eval_sim2real --device cpu \
  --policy logs/deploy/policy.yaml --output-dir logs/eval-cpu
```

## 自定义动作

用 `--motions` 指定与策略机型匹配的 NPZ 文件或目录。R1、H2 和 RP1 必须指定此参数，例如将 R1 策略导出到 `logs/r1-deploy` 后，运行以下命令。评测 H2 时请换成 H2 策略，并使用 `--motions examples/h2`。RP1 策略使用 `--motions examples/rp1`。

```bash
uv run python -m scripts.wbc.eval_sim2real \
  --policy logs/r1-deploy/policy.yaml --motions examples/r1 --output-dir logs/eval-r1
```

自定义评测从 NPZ 文件或上级目录的 `manifest.json` 读取[动作元数据](data.md#机型与关节顺序)，不会读取训练 YAML。评测缺少名称的 mjlab 文件前，请先在清单中提供关节名和刚体名。

## ONNX 接口

部署时将 `policy.yaml` 和 `policy.onnx` 放在同一目录。`validation.json` 记录导出时 ONNX 与 PyTorch 的数值差异。GPU 评测只在内存中添加批次维度，导出的接口保持不变。

| 策略 | 一维 FP32 输入，按顺序传入 | 输出 |
| --- | --- | --- |
| G1 Dense | `policy[535]`、`command[304]`、`feedback[288]` | `action[29]` |
| G1 Sparse | `policy[535]`、`sparse_command[360]`、`feedback[288]` | `action[29]` |
| R1 Dense | `policy[450]`、`command[264]`、`feedback[288]` | `action[24]` |
| R1 Sparse | `policy[450]`、`sparse_command[360]`、`feedback[288]` | `action[24]` |
| H2 Dense | `policy[535]`、`command[304]`、`feedback[288]` | `action[29]` |
| H2 Sparse | `policy[535]`、`sparse_command[360]`、`feedback[288]` | `action[29]` |
| RP1 Dense | `policy[518]`、`command[296]`、`feedback[288]` | `action[28]` |
| RP1 Sparse | `policy[518]`、`sparse_command[360]`、`feedback[288]` | `action[28]` |

模型内置归一化。关节按 `policy_joint_names` 排列，目标角为 `default_joint_pos + action_scale * action`。

## 结果

- `summary.json` 的 `motiondecode` 汇总完整评测。先看 `completed`，再看误差。`body_mm` 对四组等权平均，`wrist_mm` 仅对 Locomotion 和 Manipulation 两组等权平均。
- `groups` 分组统计，`all` 对所有动作等权平均。`motions.csv` 记录每条动作的完成情况、有效帧数和误差。
- 骨盆高度误差超过 0.30 m 或竖轴 Z 分量误差超过 0.8 时判为失败。位置误差消除骨盆水平位移和航向，保留高度。每条动作独立统计失败前的帧，首帧就失败时保留首帧。

`--limit 1` 每组只跑一条。部分评测和自定义评测只输出 `groups` 和 `all`。用 `--save-trajectories` 保存轨迹，`--delay-ms` 设置 5 ms 整数倍的控制延迟。
