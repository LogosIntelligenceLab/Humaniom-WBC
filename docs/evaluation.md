# ONNX export and Sim2Real evaluation

**English** · [简体中文](zh-CN/evaluation.md) · [Quick start](../README.md#quick-start)

## G1 benchmark

From the project root, download and verify the 228 MotionDecode clips across four groups in the [pinned Sim2Real manifest](https://github.com/EGalahad/sim2real/blob/0ea97bb67b5135a1c671bf3ed3ad80fcd32554b7/scripts/tracking_experiment/manifests/motiondecode.json).

```bash
uv run python -m scripts.wbc.eval_sim2real.download
```

Files go to `data/eval/motiondecode/`. Reruns skip verified files. To relocate them, pass the same `--datasets-root <directory>` to both the downloader and evaluator.

G1 CPU and GPU evaluation use [Sim2Real torque limits](https://github.com/EGalahad/sim2real/blob/0ea97bb67b5135a1c671bf3ed3ad80fcd32554b7/sim2real/config/robots/g1.py#L235-L265), including 88 N·m for hip pitch and roll and 5 N·m for wrist pitch and yaw. Training keeps the Mode 15 settings.

For each robot, the evaluator sets armature and friction loss before model compilation and runs forward dynamics on reset to initialize the solver. It resamples G1 references to 50 Hz in FP32 and quantizes joint angles, world body positions, and quaternions separately to FP16. Local displacement and end-effector rotations follow Sim2Real’s FP16 intermediate calculations. Pelvis heading is aligned to the initial frame. Policy inputs remain FP32.

For Dense R1, H2 and RP1 policies, check `motion.heading` in the exported `policy.yaml`. When it is `twist`, compute heading from the normalized `(w, 0, 0, z)` part of the reference pelvis quaternion. See [twist_yaw_quat](../src/tasks/wbc/utils/math.py) for the inverted pose fallback. Older policies without this field and G1 keep the projected-axis heading.

`summary.json` records the physics backend, ONNX Runtime version, GPU batch size, and the Sim2Real revision for G1. Re-evaluate historical checkpoints with the same settings. Small numerical differences can change contact-rich trajectories. Use the official evaluation scripts for [leaderboard](https://haoyangweng.pages.dev/sim2real/leaderboard/) submissions.

## GPU evaluation

The default backend uses MuJoCo Warp and ONNX Runtime CUDA with up to 96 clips per batch. Set `--batch-size 32` to reduce GPU memory use. Run `uv sync --locked` before first use and after dependency updates.

```bash
uv run python -m scripts.wbc.export \
  --checkpoint logs/train/checkpoint_latest.pt --output-dir logs/deploy

uv run python -m scripts.wbc.eval_sim2real \
  --policy logs/deploy/policy.yaml --output-dir logs/eval
```

You can also evaluate a PyTorch checkpoint directly on GPU. Export and direct evaluation use the current actor by default. To use SuperMimic's exponential moving average weights, add `--ema` to the command that takes `--checkpoint`.

```bash
uv run python -m scripts.wbc.eval_sim2real \
  --checkpoint logs/train/checkpoint_latest.pt --output-dir logs/eval-pt
```

## CPU evaluation

Use an exported policy to run one motion at a time with MuJoCo and ONNX Runtime on CPU, as in the [Sim2Real evaluation guide](https://github.com/EGalahad/sim2real/blob/0ea97bb67b5135a1c671bf3ed3ad80fcd32554b7/docs/tutorials/cross-codebase-evaluation.md). Both backends use the same scoring rules. Compare policies on the same backend to control for solver and precision differences.

```bash
uv run python -m scripts.wbc.eval_sim2real --device cpu \
  --policy logs/deploy/policy.yaml --output-dir logs/eval-cpu
```

## Custom motions

Use `--motions` with an NPZ file or directory matching the policy's robot. This is required for R1, H2 and RP1. For example, after training and exporting an R1 policy to `logs/r1-deploy`, run the following command. For H2, use an H2 policy and `--motions examples/h2`. For RP1, use an RP1 policy and `--motions examples/rp1`.

```bash
uv run python -m scripts.wbc.eval_sim2real \
  --policy logs/r1-deploy/policy.yaml --motions examples/r1 --output-dir logs/eval-r1
```

Custom evaluation reads [motion metadata](data.md#robot-layouts) from NPZ files or a parent `manifest.json`. It does not read training YAML. For unnamed mjlab files, supply joint and body names in a manifest before evaluation.

## ONNX interface

Keep `policy.yaml` and `policy.onnx` together. `validation.json` reports differences between ONNX Runtime and PyTorch during export. GPU evaluation adds a batch dimension in memory only, leaving the exported interface unchanged.

| Policy | One-dimensional FP32 inputs in order | Output |
| --- | --- | --- |
| G1 Dense | `policy[535]`, `command[304]`, `feedback[288]` | `action[29]` |
| G1 Sparse | `policy[535]`, `sparse_command[360]`, `feedback[288]` | `action[29]` |
| R1 Dense | `policy[450]`, `command[264]`, `feedback[288]` | `action[24]` |
| R1 Sparse | `policy[450]`, `sparse_command[360]`, `feedback[288]` | `action[24]` |
| H2 Dense | `policy[535]`, `command[304]`, `feedback[288]` | `action[29]` |
| H2 Sparse | `policy[535]`, `sparse_command[360]`, `feedback[288]` | `action[29]` |
| RP1 Dense | `policy[518]`, `command[296]`, `feedback[288]` | `action[28]` |
| RP1 Sparse | `policy[518]`, `sparse_command[360]`, `feedback[288]` | `action[28]` |

The model includes normalization. Follow `policy_joint_names` and convert actions to joint targets with `default_joint_pos + action_scale * action`.

## Scoring

- For a complete run, check `completed` in `summary.json` under `motiondecode` before comparing errors. `body_mm` weights all four groups equally. `wrist_mm` weights only Locomotion and Manipulation equally.
- `groups` reports scores by group. `all` weights individual clips equally. `motions.csv` lists completion, valid frames, and errors for each motion.
- A clip fails when pelvis height error exceeds 0.30 m or the error in the Z component of the pelvis up axis exceeds 0.8. Position errors remove horizontal pelvis translation and heading while preserving height. Each motion is scored up to failure. If it fails immediately, its first frame is retained.

`--limit 1` runs one motion per group. Partial and custom runs report `groups` and `all` only. Use `--save-trajectories` to save trajectories and `--delay-ms` for control delay in multiples of 5 ms.
