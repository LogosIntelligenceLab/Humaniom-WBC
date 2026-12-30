# 动作数据

[English](../data.md) · **简体中文** · [快速开始](../../README.zh-CN.md#快速开始)

Dense 和 Sparse 训练都需要对应机型的完整动作。环境从完整姿态提取 Sparse 所需的骨盆、双腕和双踝目标。重定向和训练应使用一致的 MJCF，尤其要核对关节限位和足底碰撞几何。切换模型后需要重新生成对应表和动作缓存。

## Take102

`examples/<机型>/take102.npz` 包含 1,457 帧，帧率为 50 Hz。原始动作来自 [Unitree Take102](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/g1_29dof/dance_102/G1_Take_102.bvh_60hz.csv)。R1 和 H2 的示例由 [UMR](https://github.com/hanyang9/UMR) 重定向得到。

## PartyMimic

[PartyMimic](https://github.com/Roboparty/PartyMimic) 提供了 G1 动作库的构建流程。数据准备在它自己的仓库中完成。Humaniom-WBC 可直接读取生成的 NPZ，训练时无需导入 PartyMimic。

在 Humaniom-WBC 根目录运行以下命令，先准备 [LAFAN1 的 40 段动作](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1)。

```bash
mkdir -p data configs/local
git clone https://github.com/Roboparty/PartyMimic.git data/PartyMimic
(
  set -e
  cd data/PartyMimic
  uv sync
  bash tools/download_data.sh
  bash tools/data/build_library.sh lafan
)
```

将以下配置保存为 `configs/local/g1.yaml`。文件中未提供名称时，`layout` 用来声明骨盆索引和关节顺序。

```yaml
sources:
  motions:
    path: data/PartyMimic/data/motions/g1/lafan
    layout: mjlab_g1
    weight: 1.0
    shard: true
```

[完整动作库](https://roboparty.github.io/PartyMimic/#data)共 10,745 段，约 41 小时。请先申请 [BONES-SEED 访问权限](https://huggingface.co/datasets/bones-studio/seed)，并查看各数据源的使用条款。[构建脚本](https://github.com/Roboparty/PartyMimic/blob/main/tools/data/build_library.sh)会下载约 23.5 GB 的 BONES 压缩包，还需要为解压和动作文件预留空间。完成 LAFAN1 步骤后，在 Humaniom-WBC 根目录运行以下命令。

```bash
uvx --from huggingface_hub hf auth login
(
  set -e
  cd data/PartyMimic
  bash tools/data/build_library.sh bones kungfu xtreme mix
)
```

将 `path` 改为 `data/PartyMimic/data/motions/g1_mix`，保留 `layout: mjlab_g1`。混合目录使用符号链接，请保留原始文件。两个目录都可以使用[多动作训练命令](../../README.zh-CN.md#多动作训练)。这些动作只适用于 G1。PartyMimic 的 RP1 和 Unitree R1 是两款不同的机器人。

### RoboParty RP1

使用 [PartyMimic 的 28 自由度 RP1](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/rp1)，不含 DH116S 手。仓库内的 MJCF 包含外观网格和固定的手掌、脚尖跟踪点。网格仅用于显示，不参与碰撞或惯性计算。RP1 的 Take102 由 G1 示例通过 MuJoCo 逆运动学重定向得到，可直接训练。

要使用 PartyMimic 的 RP1 动作库，请将以下配置保存为 `configs/local/rp1.yaml`。示例路径指向 PartyMimic 仓库自带的跪姿和爬行动作。按照[上游说明](https://github.com/Roboparty/PartyMimic#partymimic-motion-tracking-g1-rp1)重定向完整动作库后，可将路径改为 `data/PartyMimic/data/motions/rp1_mix`。

```yaml
sources:
  motions:
    path: data/PartyMimic/assets/motions/kneel_crawl/rp1
    layout: mjlab_rp1
    weight: 1.0
```

```bash
uv run python -m scripts.wbc_supermimic.train \
  --task RoboParty-RP1-WBC-SuperMimic --motion-config configs/local/rp1.yaml \
  --log-dir logs/rp1-multi
```

## 动作源

`path` 可以指向单个 NPZ 文件，也可以指向递归加载的目录。将以下配置保存为 `configs/local/motions.yaml`，训练时传入 `--motion-config configs/local/motions.yaml`。

```yaml
sources:
  walk:
    path: data/clips/walk
    weight: 0.8
    shard: true
  stand:
    path: data/clips/stand.npz
    weight: 0.2
```

- `path` 默认相对于项目根目录，也支持绝对路径。使用 `.`、`./` 或 `../` 时，相对于 YAML 所在目录解析。
- `weight` 为正数。训练器按权重选择动作源，再在该源内均匀抽帧。
- `shard: true` 让多卡进程交错分配文件，每个进程至少分到一个文件。默认每个进程加载全部文件。

## 机型与关节顺序

| 模型 | 关节数 | `qpos` 形状 | 腕部跟踪点 | 踝部跟踪点 | 示例配置 |
| --- | ---: | --- | --- | --- | --- |
| [G1](../../src/assets/robots/unitree_g1/xmls/g1-mode_13_15.xml) | 29 | `[T, 36]` | `wrist_yaw_link` | `ankle_roll_link` | [example_g1.yaml](../../configs/example_g1.yaml) |
| [R1](../../src/assets/robots/unitree_r1/xmls/r1.xml) | 24 | `[T, 31]` | `wrist_roll_link` | `ankle_roll_link` | [example_r1.yaml](../../configs/example_r1.yaml) |
| [H2](../../src/assets/robots/unitree_h2/xmls/h2.xml) | 29 | `[T, 36]` | `wrist_yaw_link` | `ankle_pitch_link` | [example_h2.yaml](../../configs/example_h2.yaml) |
| [RP1](../../src/assets/robots/roboparty_rp1/xmls/rp1.xml) | 28 | `[T, 35]` | `wrist_pitch_link` | `ankle_roll_link` | [example_rp1.yaml](../../configs/example_rp1.yaml) |

每个 NPZ 文件存一段动作，所有数值必须有限。世界坐标下的位置单位为米，非零四元数顺序为 `w, x, y, z`，关节角单位为弧度，按对应机型 MJCF 浮动基座之后的关节顺序排列。请在 NPZ 或上级目录的 `manifest.json` 中提供 `joint_names`（仅关节名）或 `qpos_names`（含前 7 个基座分量）。

### 原生 NPZ

`qpos` 的形状为 `[T, 7 + J]`。`0:3` 为骨盆位置，`3:7` 为骨盆四元数，`7:` 为关节角。文件同时包含两种格式时优先读取 `qpos`，始终要求提供关节名。

### mjlab NPZ

| 字段 | 形状 | 读取内容 |
| --- | --- | --- |
| `body_pos_w` | `[T, B, 3]` | 索引 0 的骨盆位置 |
| `body_quat_w` | `[T, B, 4]` | 索引 0 的骨盆姿态 |
| `joint_pos` | `[T, J]` | 全部关节角 |

请在关节名之外提供 `body_names`，第一个名称应为 `pelvis`（Unitree）或 `base_link`（RP1）。可以保存所有刚体，也可以只保存骨盆（`B = 1`）。缺少名称时，只有在刚体 0 是骨盆且关节列符合该机型 MJCF 顺序的情况下，才可声明 `layout: mjlab_g1` 或 `layout: mjlab_rp1`。声明与机型或已有名称冲突时会报错。加载器无法识别未标注的错序数据，也不会转换 Isaac Lab 关节顺序。

两种格式共用重采样、正向运动学和速度计算，文件中预存的速度不会参与训练。建议在 NPZ 中写入标量 `fps`。训练时依次采用 YAML 的 `fps`、NPZ 的 `fps`、NPZ 的 `timestep`（秒），缺省为 50 Hz。加载器将动作重采样到 50 Hz。默认 SuperMimic 配置要求每个进程至少有一条重采样后达到 33 帧的动作。

## 预计算分片

已有 FP16 分片时，将 YAML 与 `rank0.json`、`rank1.json` 等清单放在同一目录。训练器按进程编号选择清单。也可用 `--motion-rank-manifest 'configs/local/rank{rank}.json'` 显式指定，或用 `WBC_DATA_ROOT` 覆盖数据目录。

分片清单的 `joint_names` 必须与目标机型的 MJCF 关节顺序一致。普通 NPZ 配置请与分片清单分开存放，避免触发自动识别。已有缓存的转换参数见 `uv run python -m scripts.wbc.convert_motion_cache --help`。

## 训练数据检查

格式无效的 NPZ 会在加载时报错。平地任务在首次采样前检查每个分片。出现非有限值、单关节速度超过 50 rad/s、骨盆线速度超过 25 m/s、骨盆角速度超过 40 rad/s，或参考刚体原点低于地面 8 cm 时，整段动作退出采样。日志会按源记录排除数量和前几个动作编号。原始编号和源权重保持不变，某个源在本分片没有可用动作时停止加载。这些阈值用于筛查数据异常，不代表机器人的额定限速。

NPZ 在转为 FP16 前用浮动基座的速度检查骨盆原点。已有的 FP16 分片使用同一片段内相邻骨盆位置的差分计算线速度，骨盆线速度和角速度检查均预留量化误差。仅凭缓存无法判定的临界值会保留。

训练默认重置出现非有限值、物理状态发散或求解器溢出的环境。日志中 `env/nonfinite_rows` 和 `env/diverged_rows` 分别统计非有限行和其余异常行，`_total` 表示累计次数。用进程编号、源名称、源内动作编号和帧号回查原始分片。多次重置可能指向同一动作。
