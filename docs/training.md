# Training

**English** · [简体中文](zh-CN/training.md) · [Quick start](../README.md#quick-start)

## Single GPU

Choose a [task ID and module](../README.md#training-tasks). PPO defaults to 4,000 iterations and SuperMimic to 24,000. Each runs 4,096 environments per GPU. For example, train a five-point G1 tracking policy on the built-in dance.

```bash
uv run python -m scripts.wbc_supermimic.train \
  --task Unitree-G1-WBC-SuperMimic-Sparse --log-dir logs/sparse
```

For Unitree robots, replace `G1` with `R1` or `H2`. For [RoboParty RP1](data.md#roboparty-rp1), replace `Unitree-G1` with `RoboParty-RP1`. Omit `--motion-config` to use the matching [Take102](data.md#take102) clip or pass a [motion source YAML](data.md#motion-sources) for that robot.

Use a new log directory for each run. Add `--dry-run True` to print the resolved configuration without loading clips or starting simulation. Use `--num-envs 32 --stop-after 2` to check data loading and simulation on a small run. SuperMimic needs more steps to fill its replay buffer and start policy updates.

## Multiple GPUs

Both modules support `torchrun`. After [preparing a G1 library](data.md#partymimic), launch four workers sharing one output directory.

```bash
uv run torchrun --standalone --nproc-per-node=4 -m scripts.wbc_supermimic.train \
  --task Unitree-G1-WBC-SuperMimic --motion-config configs/local/g1.yaml \
  --log-dir logs/dense
```

Set `shard: true` on large sources to reduce loading time and per-rank memory use. Each rank needs usable clips from each source. Leave sharding off for a source with fewer files than workers.

## Compilation cache

Both modules reuse compiled kernels under `.cache/compiled/`, grouped by Python, PyTorch, Triton, and Warp version. Set `WBC_CACHE_ROOT` to relocate the cache. Changing the GPU architecture, software versions, or tensor shapes may trigger recompilation. SuperMimic warms up and captures CUDA Graphs at each launch.

## Monitor training

Read `metrics.jsonl` in the run directory. The resolved environment and agent settings are saved in `params/env.yaml` and `params/agent.yaml`.

| Metric | Interpretation |
| --- | --- |
| `env/nonfinite_rows_total`, `env/diverged_rows_total` | Investigate increases using the [data checks](data.md#training-data-checks). |
| `opt/grad_norm.actor` | PPO actor gradient norm |
| `world_model/updates` | Increases once SuperMimic has enough replay data |
| `fit_policy/actor_grad_norm` | Appears when the policy updates after world model warmup |
| `train/stats/success` | Fraction of episodes reaching the motion end from the sampled start. Use [closed-loop evaluation](evaluation.md) for full clips. |

## Save and resume

Checkpoints are saved every 1,000 iterations and at the end of training. `checkpoint_latest.pt` points to the most recent one.

This example continues the [quick-start PPO run](../README.md#quick-start) for another 1,000 iterations. Load only trusted checkpoints and keep the task and network architecture unchanged. If the original run used custom data, pass the same `--motion-config` again. SuperMimic rebuilds the replay buffer and simulation state on resume.

```bash
uv run python -m scripts.wbc.train --task Unitree-G1-WBC \
  --checkpoint logs/train/checkpoint_latest.pt \
  --max-iterations 1000 --log-dir logs/ppo-resumed
```
