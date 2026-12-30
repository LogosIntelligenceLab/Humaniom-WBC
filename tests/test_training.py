"""Opt-in end-to-end tests. Use WBC_TEST_TRAINING=1 with a CUDA device."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from src.tasks import TASKS
from src.tasks.wbc.rl.runners.logger import JsonlLogger


def test_intermittent_updates_are_reported_once(tmp_path):
  cfg = {"algorithm": {"rnd_cfg": None}, "num_steps_per_env": 1, "log_interval": 3}
  metrics = Mock()
  metrics.pop.return_value = {}
  logger = JsonlLogger(
    str(tmp_path), cfg, {}, 1, False, 1, 0, "cpu", metrics=metrics, vecnorms={}
  )
  logger.writer = Mock()
  key = "world_model/loss"
  for i in range(4):
    logger.log(
      it=i,
      start_it=0,
      total_it=4,
      collect_time=0.1,
      learn_time=0.1,
      loss_dict={key: i + 1} if i < 2 else {},
      learning_rate=0.1,
      rnd_weight=None,
      action_std=torch.ones(1),
    )
  rows = (tmp_path / "metrics.jsonl").read_text().splitlines()
  assert [json.loads(row).get(key) for row in rows] == [1, 2, None, None]
  events = [call.args for call in logger.writer.add_scalar.call_args_list]
  assert [event for event in events if event[0] == key] == [(key, 2, 2)]


@pytest.mark.skipif(
  os.environ.get("WBC_TEST_TRAINING") != "1",
  reason="Set WBC_TEST_TRAINING=1 to run GPU training and resumption",
)
@pytest.mark.parametrize("task", TASKS)
def test_train_and_resume(task, tmp_path):
  sm = "SuperMimic" in task
  warmup = 0 if task.endswith("-Sparse") else 1
  module = "scripts.wbc_supermimic.train" if sm else "scripts.wbc.train"
  cmd = [
    sys.executable,
    "-m",
    module,
    "--task",
    task,
    "--num-envs",
    "32",
  ]
  if sm:
    cmd += [
      "--agent.algorithm.wm-batches",
      "1",
      "--agent.algorithm.wm-batch-size",
      "32",
      "--agent.algorithm.policy-batch-size",
      "32",
      "--agent.algorithm.policy-warmup-groups",
      str(warmup),
      "--agent.algorithm.replay-ratio",
      "8",
      "--agent.algorithm.replay-capacity",
      "48",
      "--agent.algorithm.compile",
      "False",
      "--agent.log-interval",
      "1",
    ]
  env = dict(
    os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MUJOCO_GL="disable"
  )
  previous = None
  completed = 0
  wm_updates = 0
  for phase, steps in (("fresh", 10 if sm else 2), ("resume", 12 if sm else 1)):
    out = tmp_path / phase
    args = [*cmd, "--stop-after", str(steps), "--log-dir", str(out)]
    if sm:
      # Switch from eager updates to CUDA graph replay on resume.
      args += ["--agent.algorithm.cuda-graph", str(phase == "resume")]
    if previous:
      args += ["--checkpoint", str(previous)]
    subprocess.run(args, env=env, check=True, cwd=Path(__file__).resolve().parents[1])
    completed += steps
    metrics = [
      json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()
    ]
    assert len(metrics) == steps
    assert metrics[-1]["env/nonfinite_rows_total"] == 0
    assert metrics[-1]["env/diverged_rows_total"] == 0
    assert metrics[-1]["env_frames"] == completed * 32 * (1 if sm else 32)
    assert metrics[-1]["performance/train_fps"] > 0
    assert 0 <= metrics[-1]["actor_std/at_floor_fraction"] <= 1
    for row in metrics:
      assert all(math.isfinite(value) for value in row.values())
      if sm:
        updated = row["world_model/updates"] > wm_updates
        assert ("world_model/loss" in row) == updated
        wm_updates = row["world_model/updates"]
    previous = out / "checkpoint_latest.pt"
    state = torch.load(previous, map_location="cpu", weights_only=True)
    assert state["completed_iterations"] == completed
    robot = task.split("-")[1].lower()
    assert state["infos"]["deployment"]["robot"] == robot
    if robot == "rp1" and phase == "fresh":
      initial = torch.load(
        out / "checkpoint_0.pt", map_location="cpu", weights_only=True
      )
      std = initial["actor_state_dict"]["distribution.std_param"]
      torch.testing.assert_close(std, torch.full((28,), 0.5))
    joints = {"r1": 24, "rp1": 28}.get(robot, 29)
    policy = 42 + 17 * joints
    dense = 8 * (9 + joints)
    target = 360 if task.endswith("-Sparse") else dense
    assert state["actor_state_dict"]["mlp.0.weight"].shape[1] == policy + target + 288
    assert (
      state["critic_state_dict"]["mlp.0.weight"].shape[1]
      == policy + dense + 492 + 2 * joints
    )
    if sm:
      assert metrics[-1]["fit_policy/actor_grad_norm"] > 0
      assert metrics[-1]["fit_policy/cuda_graph_replayed"] == int(phase == "resume")
      assert state["world_model_updates"] == (3 if phase == "fresh" else 8)
      assert state["ema_updates"] == state["world_model_updates"] - warmup
      assert state["actor_state_dict"]["normalizers.policy.ssq"].sum() > 0
    else:
      assert metrics[-1]["opt/grad_norm.actor"] > 0
      assert metrics[-1]["opt/grad_norm.critic"] > 0
