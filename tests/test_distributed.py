from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from scripts._train_common import _load_checkpoint
from src.tasks.wbc.rl.env.transition import RolloutStats
from src.tasks.wbc.rl.modules.normalization import VecNorm, check_vecnorm_divergence
from src.tasks.wbc.rl.utils.distributed import (
  average_gradients,
  common_replay_mask,
)
from src.tasks.wbc_supermimic.rl.models.dynamics import RunningNormalization
from src.tasks.wbc_supermimic.rl.storage.replay_buffer import ReplayBuffer


def _rank(rank, rendezvous):
  dist.init_process_group(
    "gloo",
    init_method=rendezvous,
    rank=rank,
    world_size=2,
    timeout=timedelta(seconds=30),
  )
  try:
    runner = Mock()
    _load_checkpoint(runner, f"checkpoint_{rank}.pt", "cpu")
    runner.load.assert_called_once_with("checkpoint_0.pt", map_location="cpu")

    parameter = torch.nn.Parameter(torch.ones(2))
    (parameter.sum() * (2 * rank + 1)).backward()
    average_gradients([parameter])
    torch.testing.assert_close(parameter.grad, torch.full((2,), 2.0))

    mask = torch.tensor([rank == 1, True, rank == 0])
    assert common_replay_mask(mask).tolist() == [False, True, False]

    # Only rank 0 has valid samples. Neither rank may enter a learner update.
    replay = ReplayBuffer(4, required_horizon=2)
    for _ in range(3):
      replay.append(
        TensorDict(
          {
            "done": torch.tensor([bool(rank)]),
            "motion_len": torch.tensor([3]),
            "motion_t": torch.tensor([rank]),
            "proprio": torch.tensor([[0.0]]),
          },
          [1],
        )
      )
    assert replay.sample(2, 8, batches=2) is None
    assert replay.starts(8, 1) is None

    stats = RolloutStats(
      SimpleNamespace(
        cfg=None,
        num_envs=1,
        device="cpu",
        reward_manager=SimpleNamespace(active_terms=(), _step_reward=torch.empty(1, 0)),
        termination_manager=SimpleNamespace(active_terms=()),
      )
    )
    for invalid, total in ((7, 7), (0, 7), (3, 10)):
      stats.nonfinite_rows = rank * invalid
      stats.diverged_rows = (1 - rank) * invalid
      assert stats.pop(distributed=True) == {
        "env/diverged_rows": invalid,
        "env/diverged_rows_total": total,
        "env/nonfinite_rows": invalid,
        "env/nonfinite_rows_total": total,
      }

    local = torch.tensor([[0.0, 1.0], [2.0, 4.0]]) + rank
    joined = torch.cat((local - rank, local - rank + 1))
    vecnorm = VecNorm(2, sync_batch=True)
    empirical = RunningNormalization(2)
    for shift in (0.0, 2.0):
      with torch.inference_mode():
        vecnorm(local + shift)
      empirical.update(local + shift)
    expected = torch.cat((joined, joined + 2.0))
    torch.testing.assert_close(empirical.mean, expected.mean(0))
    torch.testing.assert_close(empirical.std, expected.std(0, correction=0))
    torch.testing.assert_close(
      vecnorm.sum, joined.sum(0) * vecnorm.decay + (joined + 2.0).sum(0)
    )
    torch.testing.assert_close(
      vecnorm.ssq,
      joined.square().sum(0) * vecnorm.decay + (joined + 2.0).square().sum(0),
    )

    unsynced = VecNorm(1)
    unsynced(torch.tensor([[rank * 2.0]]))
    errors = dict(check_vecnorm_divergence({"shared": vecnorm, "local": unsynced}))
    assert errors["shared"] == [[0.0, 0.0], [0.0, 0.0]]
    assert errors["local"] == [[rank * 2.0, (1 - rank) * 2.0], [0.0, 0.0]]
  finally:
    dist.destroy_process_group()


def test_two_ranks_synchronize_updates_and_normalization(tmp_path):
  mp.spawn(_rank, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)
