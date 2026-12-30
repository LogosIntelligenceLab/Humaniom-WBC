# Motion data

**English** · [简体中文](zh-CN/data.md) · [Quick start](../README.md#quick-start)

Dense and Sparse both train on full motions for the target robot. Sparse targets come from the pelvis, wrists, and ankles. Retarget with the same MJCF used for training, especially the joint limits and foot collision geometry. Rebuild the retargeting correspondence and motion cache after changing models.

## Take102

Each `examples/<robot>/take102.npz` contains 1,457 frames at 50 Hz. The source is [Unitree Take102](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/g1_29dof/dance_102/G1_Take_102.bvh_60hz.csv). The R1 and H2 examples were retargeted with [UMR](https://github.com/hanyang9/UMR).

## PartyMimic

[PartyMimic](https://github.com/Roboparty/PartyMimic) provides a recipe for building a G1 motion library. Use its tools in a separate checkout to prepare the files. Humaniom-WBC reads the resulting NPZ files directly without importing PartyMimic.

From the Humaniom-WBC root, prepare the [40 LAFAN1 clips](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1) first.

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

Save this as `configs/local/g1.yaml`. The layout declaration identifies the pelvis and joint order in files that omit names.

```yaml
sources:
  motions:
    path: data/PartyMimic/data/motions/g1/lafan
    layout: mjlab_g1
    weight: 1.0
    shard: true
```

To use the [full library](https://roboparty.github.io/PartyMimic/#data) of 10,745 clips (about 41 hours), request [BONES-SEED access](https://huggingface.co/datasets/bones-studio/seed) and review each source's terms. The [build script](https://github.com/Roboparty/PartyMimic/blob/main/tools/data/build_library.sh) downloads a 23.5 GB BONES archive. Allow additional space for extraction and motion files. From the Humaniom-WBC root, run the remaining stages after LAFAN1.

```bash
uvx --from huggingface_hub hf auth login
(
  set -e
  cd data/PartyMimic
  bash tools/data/build_library.sh bones kungfu xtreme mix
)
```

Change `path` to `data/PartyMimic/data/motions/g1_mix` and keep `layout: mjlab_g1`. The mix contains symlinks, so keep the source files in place. Use the [training commands](../README.md#training-on-multiple-motions) with either directory. Only use these motions with G1 tasks. PartyMimic’s RP1 is a different robot from Unitree R1.

### RoboParty RP1

The [28-DoF RP1 from PartyMimic](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/rp1) has no DH116S hands. The bundled MJCF includes visual meshes and fixed palm and toe tracking frames. The meshes do not affect collisions or inertia. The RP1 Take102 example was retargeted from the G1 clip using MuJoCo inverse kinematics.

To train on PartyMimic’s RP1 clips, save the following as `configs/local/rp1.yaml`. This path selects the kneeling and crawling clips bundled with PartyMimic. After [retargeting the full library](https://github.com/Roboparty/PartyMimic#partymimic-motion-tracking-g1-rp1), change the path to `data/PartyMimic/data/motions/rp1_mix`.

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

## Motion sources

A source can point to one NPZ or a directory searched recursively. For example, save this as `configs/local/motions.yaml` and pass `--motion-config configs/local/motions.yaml`.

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

- `path` is relative to the project root. Absolute paths work too. Paths starting with `./` or `../` and the path `.` resolve relative to the YAML file.
- `weight` must be positive. The sampler chooses a source by weight, then a frame uniformly within that source.
- `shard: true` distributes sorted files across ranks in round-robin order. Each rank needs at least one file. By default each rank loads every file.

## Robot layouts

| Robot | Joints | `qpos` shape | Wrist link | Ankle link | Example |
| --- | ---: | --- | --- | --- | --- |
| [G1](../src/assets/robots/unitree_g1/xmls/g1-mode_13_15.xml) | 29 | `[T, 36]` | `wrist_yaw_link` | `ankle_roll_link` | [example_g1.yaml](../configs/example_g1.yaml) |
| [R1](../src/assets/robots/unitree_r1/xmls/r1.xml) | 24 | `[T, 31]` | `wrist_roll_link` | `ankle_roll_link` | [example_r1.yaml](../configs/example_r1.yaml) |
| [H2](../src/assets/robots/unitree_h2/xmls/h2.xml) | 29 | `[T, 36]` | `wrist_yaw_link` | `ankle_pitch_link` | [example_h2.yaml](../configs/example_h2.yaml) |
| [RP1](../src/assets/robots/roboparty_rp1/xmls/rp1.xml) | 28 | `[T, 35]` | `wrist_pitch_link` | `ankle_roll_link` | [example_rp1.yaml](../configs/example_rp1.yaml) |

Use one clip per NPZ. Store finite values, world positions in meters, nonzero quaternions in `w, x, y, z` order, and joint angles in radians in the robot's MJCF order after the free joint. Provide `joint_names` (joints only) or `qpos_names` (including the seven base components) in the NPZ or a parent `manifest.json`.

### Native NPZ

`qpos` has shape `[T, 7 + J]`. Columns `0:3` hold the pelvis position, `3:7` its orientation, and `7:` the joint angles. If both representations exist, `qpos` takes precedence and always requires joint names.

### mjlab NPZ

| Field | Shape | Used by the loader |
| --- | --- | --- |
| `body_pos_w` | `[T, B, 3]` | Pelvis position at body index 0 |
| `body_quat_w` | `[T, B, 4]` | Pelvis orientation at body index 0 |
| `joint_pos` | `[T, J]` | All joint angles |

Include `body_names` starting with `pelvis` (Unitree) or `base_link` (RP1). Full-body files and pelvis-only files (`B = 1`) both work. For unnamed files, declare `layout: mjlab_g1` or `layout: mjlab_rp1` only when body 0 is the pelvis and the columns follow that robot’s MJCF joint order. The loader rejects conflicting names and mismatched robots. It cannot detect permutations in unnamed data or convert Isaac Lab order.

Both formats use the same resampling, forward kinematics, and velocity calculation. Stored velocities are ignored. Training reads YAML `fps` first, then NPZ `fps`, then NPZ `timestep` in seconds, and defaults to 50 Hz. Store `fps` as a scalar when possible. Training resamples to 50 Hz. Default SuperMimic needs at least one clip of 33 or more resampled frames per rank.

## Precomputed shards

For precomputed FP16 data, place the YAML alongside `rank0.json`, `rank1.json`, and so on. Each rank loads its own manifest. Pass `--motion-rank-manifest 'configs/local/rank{rank}.json'` to select a template or set `WBC_DATA_ROOT` to relocate data. The shard's `joint_names` must match the target MJCF. Keep regular NPZ configs away from rank manifests to avoid automatic shard discovery. See `uv run python -m scripts.wbc.convert_motion_cache --help` for cache conversion.

## Training data checks

Before sampling, flat-ground training excludes a clip if any frame has nonfinite values, joint speed above 50 rad/s, pelvis speed above 25 m/s, pelvis angular speed above 40 rad/s, or a reference body origin more than 8 cm below ground. Malformed NPZ files fail at load time. The log lists the excluded count and the first few IDs for each affected source. Screening preserves original clip IDs and source weights. Training stops if any source has no usable clips on a rank. These thresholds screen data quality and do not describe rated robot limits.

For NPZ, the check uses free-joint velocity at the pelvis origin before FP16 conversion. For FP16 shards it estimates linear velocity from adjacent pelvis positions within each clip. Both pelvis speed checks allow for quantization error and retain ambiguous borderline cases.

Training resets environments with nonfinite values, divergent physics, or solver overflow. `env/nonfinite_rows` counts the first category and `env/diverged_rows` counts the others. The `_total` suffix denotes cumulative counts. Use rank, source name, source-local motion ID, and frame number to locate a problem. Multiple resets can refer to one clip.
