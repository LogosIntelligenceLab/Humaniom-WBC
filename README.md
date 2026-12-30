# Humaniom-WBC

**English** · [简体中文](README.zh-CN.md) · [Blog post](https://logosintelligence.ai/research/humaniom-wbc/) · [Hugging Face](https://huggingface.co/SuLvXiangXin/Humaniom-WBC-G1-v1.0) · [Deployment Workbench](https://github.com/LogosIntelligenceLab/Sim2real-Workbench)

Humaniom-WBC trains humanoid whole-body controllers to track reference motions in MuJoCo Warp. It supports Unitree G1, R1, H2 and RoboParty RP1, with ONNX export and closed-loop evaluation in MuJoCo.

**PPO** learns from simulated trajectories. **SuperMimic** trains a world model and updates the policy on imagined trajectories. Both use the same motion data, tracking environment, rewards, and termination rules. See [Algorithms and environments](docs/algorithm.md).

## Quick start

Use Linux x86-64, Python 3.11, and [uv](https://docs.astral.sh/uv/). Run the commands below from the repository root. The first `uv run` installs the project dependencies, including the CUDA build of PyTorch, even for CPU evaluation.

### Try the pretrained G1 policy on CPU

**Humaniom-WBC-G1-v1.0** is a Dense SuperMimic policy for the Unitree G1. Download the EMA ONNX model and its matching configuration, then evaluate it on the included [Take102 dance](docs/data.md#take102).

```bash
uvx --from huggingface_hub hf download SuLvXiangXin/Humaniom-WBC-G1-v1.0 \
  policy.onnx policy.yaml --local-dir checkpoints/g1-pretrained
uv run python -m scripts.wbc.eval_sim2real --device cpu \
  --policy checkpoints/g1-pretrained/policy.yaml \
  --motions examples/g1 --output-dir logs/g1-pretrained
```

Check `logs/g1-pretrained/summary.json` for completion and tracking errors. On the full [MotionDecode benchmark](https://huggingface.co/SuLvXiangXin/Humaniom-WBC-G1-v1.0#motiondecode-evaluation), the policy completed 220 of 228 clips in our local CPU evaluation.

### Train a G1 policy

Training requires a BF16-capable NVIDIA GPU. The lockfile selects the CUDA 12.8 build of PyTorch. Run these commands to train on the same dance.

```bash
uv sync --locked
uv run python -m scripts.wbc.train --task Unitree-G1-WBC --log-dir logs/train
```

Each robot has its own 29-second example. Omit `--motion-config` to use it. Check `logs/train/metrics.jsonl` for progress and `logs/train/checkpoint_latest.pt` for the latest checkpoint. Use a fresh log directory for each run.

## Training tasks

For Unitree robots, replace `G1` with `R1` or `H2`. For [RoboParty RP1](docs/data.md#roboparty-rp1), replace `Unitree-G1` with `RoboParty-RP1`. Select the reference input through the task ID.

| Algorithm | Training module | Dense task ID | Sparse task ID |
| --- | --- | --- | --- |
| PPO | `scripts.wbc.train` | `Unitree-G1-WBC` | `Unitree-G1-WBC-Sparse` |
| SuperMimic | `scripts.wbc_supermimic.train` | `Unitree-G1-WBC-SuperMimic` | `Unitree-G1-WBC-SuperMimic-Sparse` |

- **Dense** tracks the pelvis pose and all joint angles.
- **Sparse** tracks five poses for teleoperation, one at the pelvis and one at each wrist and ankle.

Both train on full robot motions. The environment extracts the five targets for Sparse automatically. Defaults are 4,096 environments per GPU, 4,000 iterations for PPO, and 24,000 for SuperMimic.

For PPO, we recommend increasing the number of environments per GPU for better results.

## Training on multiple motions

For G1, an easy starting point is [PartyMimic’s motion library](https://roboparty.github.io/PartyMimic/#data). Its public recipe combines 10,745 clips covering about 41 hours. Follow the [data preparation guide](docs/data.md#partymimic) to build the full library or start with 40 LAFAN1 clips. The full recipe requires access to [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed).

After building the full library, save the following as `configs/local/g1.yaml`. Humaniom-WBC reads the mjlab NPZ files directly.

```yaml
sources:
  motions:
    path: data/PartyMimic/data/motions/g1_mix
    layout: mjlab_g1
    weight: 1.0
    shard: true
```

For your own [robot-specific NPZ files](docs/data.md#motion-sources), set `path` to a file or directory. Omit `layout` for native `qpos` clips and omit `shard` for single files. Retarget G1 motions before using them with R1, H2 or RP1.

```bash
uv run python -m scripts.wbc_supermimic.train \
  --task Unitree-G1-WBC-SuperMimic --motion-config configs/local/g1.yaml \
  --log-dir logs/g1-multi
```

### Multi-GPU training

Set `--nproc-per-node` to the number of GPUs. This example runs 16,384 environments across four GPUs on one machine.

```bash
uv run torchrun --standalone --nproc-per-node=4 -m scripts.wbc_supermimic.train \
  --task Unitree-G1-WBC-SuperMimic --motion-config configs/local/g1.yaml \
  --log-dir logs/g1-4gpu
```

For PPO, switch both the module and the task ID. See the [training guide](docs/training.md) for sharding, compilation, metrics, and resuming training.

## ONNX export and evaluation

Export the quick-start checkpoint. The exporter compares PyTorch and ONNX Runtime on 32 inputs and writes `validation.json`. Keep `policy.yaml` and `policy.onnx` together.

```bash
uv run python -m scripts.wbc.export \
  --checkpoint logs/train/checkpoint_latest.pt --output-dir logs/deploy
```

G1 evaluation defaults to the 228 MotionDecode clips from [Sim2Real](https://github.com/EGalahad/sim2real). For R1, H2 and RP1, use [custom motions](docs/evaluation.md#custom-motions) for the matching robot.

```bash
uv run python -m scripts.wbc.eval_sim2real.download
uv run python -m scripts.wbc.eval_sim2real \
  --policy logs/deploy/policy.yaml --output-dir logs/eval
```

Check `motiondecode` in `logs/eval/summary.json` for completion and tracking errors. See `motions.csv` for individual clips. For the [official leaderboard](https://haoyangweng.pages.dev/sim2real/leaderboard/), select all four groups when comparing body error. See [evaluation and scoring](docs/evaluation.md) for backend differences and CPU evaluation.

<details>
<summary>Development and testing</summary>

```bash
uv run ruff check .
uv run ruff format --check .
uv run python -m pytest -q
```

Run the full suite, including GPU rollouts, training, and checkpoint resumption, on an NVIDIA GPU with BF16 and CUDA Graph support.

```bash
WBC_TEST_TRAINING=1 uv run python -m pytest -q
```

</details>

## BibTeX

If you find Humaniom-WBC useful in your research, please cite the technical blog or the relevant papers.

**[Technical blog](https://logosintelligence.ai/research/humaniom-wbc/)**

```bibtex
@misc{gu2026humaniomwbcblog,
  title        = {{Humaniom-WBC}: A Unified System for High-Fidelity Humanoid Whole-Body Data Collection},
  author       = {Gu, Chun and Song, Nan and Zhang, Juntong and Li, Jingyu and Wei, Xiaofei and Zhang, Li},
  year         = {2026},
  howpublished = {Technical blog},
  url          = {https://logosintelligence.ai/research/humaniom-wbc/}
}
```

**[SMR paper](https://logosintelligencelab.github.io/SMR/)**

```bibtex
@article{gu2026smr,
  title   = {{SMR}: Learning Streaming Motion Retargeting from Human Motion Semantics},
  author  = {Gu, Chun and Zhang, Juntong and Li, Jingyu and Zhang, Li},
  journal = {arXiv preprint},
  year    = {2026}
}
```

**Humaniom-WBC paper (coming soon)**

```bibtex
@article{gu2027humaniomwbc,
  title   = {{Humaniom-WBC}: A Unified System for High-Fidelity Humanoid Whole-Body Data Collection},
  author  = {Gu, Chun and Song, Nan and Zhang, Juntong and Li, Jingyu and Wei, Xiaofei and Zhang, Li},
  journal = {arXiv preprint},
  year    = {2027}
}
```

## Acknowledgements

Built on [MimicLite](https://github.com/EGalahad/mimic-lite), [SuperMimic](https://github.com/HybridRobotics/supermimic), [Sim2Real](https://github.com/EGalahad/sim2real), [mjlab](https://github.com/mujocolab/mjlab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), and [Unitree RL mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab).

[Apache License 2.0](LICENSE)
