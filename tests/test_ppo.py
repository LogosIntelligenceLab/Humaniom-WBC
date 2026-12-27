"""Check sample coverage and grouped PPO updates without a simulator."""

import math
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict
from torch.nn.parallel import DistributedDataParallel as DDP

from src.tasks.wbc.rl.algorithms.gae import GAE
from src.tasks.wbc.rl.algorithms.ppo import GroupedPPO
from src.tasks.wbc.rl.models.mlp_model import LayerNormMLP
from src.tasks.wbc.rl.modules.distribution import ReparameterizedGaussian
from src.tasks.wbc.rl.storage.rollout_storage import make_batch


def test_uneven_minibatches():
  data = TensorDict({"id": torch.arange(9).view(3, 3)}, [3, 3])
  batches = list(make_batch(data, 4))
  assert [len(batch) for batch in batches] == [3, 2, 2, 2]
  assert sorted(torch.cat(batches)["id"].tolist()) == list(range(9))


def _policy(*, multi=False, batches=1):
  torch.manual_seed(3)
  p = object.__new__(GroupedPPO)
  p.device = "cpu"
  p.is_multi_gpu, p.gpu_world_size = multi, 2 if multi else 1
  p.num_updates, p.num_mini_batches, p.num_learning_epochs = 0, batches, 1
  p.clip_param, p.max_grad_norm, p.learning_rate = 0.2, 1.0, 0.01
  p.entropy_coef_start = p.entropy_coef_end = 0.01
  p.entropy_decay_start, p.entropy_decay_end = 1, 2
  p.schedule = "adaptive"
  p.epoch_kl_early_stop = True
  p.initial_desired_kl = p.desired_kl_end = 0.01
  p.kl_lr_high_threshold_ratio = 2.0
  p.train_amp_dtype = None
  p.reward_groups = ["tracking"]
  p.vecnorms = ["x"]
  p.gae, p.reward_scales = GAE(0.99, 0.95), torch.ones(1)
  args = (TensorDict({"x": torch.zeros(1, 1)}, [1]), {"net": ["x"]}, "net", 1)
  p.actor = p._raw_actor = LayerNormMLP(*args, hidden_dims=[4])
  p.actor.distribution = ReparameterizedGaussian(1)
  p.critic = LayerNormMLP(*args, hidden_dims=[4])
  if multi:
    p.actor, p.critic = DDP(p.actor), DDP(p.critic)
  p.actor_parameters, p.critic_parameters = (
    list(p.actor.parameters()),
    list(p.critic.parameters()),
  )
  p.optimizer = torch.optim.SGD(
    [
      dict(params=p.actor_parameters, role="actor"),
      dict(params=p.critic_parameters, role="critic"),
    ],
    lr=p.learning_rate,
  )
  return p


def _batch(rank, n):
  x = (torch.arange(4).float() + rank + 1).view(1, 4, 1)
  reset = torch.arange(4).view(1, 4, 1) >= n
  return TensorDict(
    {
      "x": x,
      "is_init": reset,
      "loc": reset.float() * 100,
      "scale": torch.ones_like(x),
      "action": x * 0.2,
      "action_log_prob": reset.squeeze(-1).float() * 100 - 1.0,
      "state_value": torch.zeros_like(x),
      "next": {
        "reward": x,
        "state_value": torch.zeros_like(x),
        "terminated": torch.ones_like(reset),
        "done": torch.ones_like(reset),
        "discount": torch.ones_like(x),
      },
    },
    [1, 4],
  )


def test_chunked_values_match_full_rollout():
  p = _policy()
  p._raw_critic = p.critic
  data = _batch(0, 4)
  p.value_chunk_size = None
  expected = p._values(data)
  p.value_chunk_size = 3
  torch.testing.assert_close(p._values(data), expected)


@pytest.mark.parametrize("schedule,lr", [("fixed", 0.01), ("adaptive", 0.01 / 1.2)])
def test_kl_early_stop_is_independent_of_lr_schedule(schedule, lr):
  p = _policy()
  p.schedule, p.num_learning_epochs = schedule, 3
  metrics = p.train_policy(_batch(0, 4))
  assert metrics["actor/kl_early_stop"] == 1
  assert metrics["actor/epochs_completed"] == 1
  assert metrics["actor/lr"] == pytest.approx(lr)
  actor, critic = p.optimizer.param_groups
  assert actor["lr"] == pytest.approx(lr)
  assert critic["lr"] == 0.01


def test_reset_rows_do_not_affect_ppo():
  p = _policy()
  assert p.train_policy(_batch(0, 0))["actor/epochs_completed"] == 0
  metrics = p.train_policy(_batch(0, 2))
  expected = _policy().train_policy(_batch(0, 2)[:, :2])
  for key in ("actor/kl", "actor/clamp_ratio", "actor/kl_early_stop", "actor/lr"):
    assert metrics[key] == pytest.approx(expected[key])


def _rank(rank, rendezvous):
  dist.init_process_group(
    "gloo",
    init_method=rendezvous,
    rank=rank,
    world_size=2,
    timeout=timedelta(seconds=30),
  )
  try:
    for sizes, batches in [((1, 3), 1), ((0, 2), 4)]:
      p = _policy(multi=True, batches=batches)
      ref = _policy(batches=batches)
      td = [_batch(i, n) for i, n in enumerate(sizes)]
      combined = torch.cat(td)
      # Identical shuffles matter when comparing two sequential optimizer steps.
      torch.manual_seed(7)
      metrics = p.train_policy(td[rank])
      torch.manual_seed(7)
      expected = ref.train_policy(combined)
      for key in (
        "actor/kl",
        "actor/entropy",
        "actor/clamp_ratio",
        "critic/tracking.value_loss",
      ):
        assert math.isfinite(metrics[key])
        assert metrics[key] == pytest.approx(expected[key], abs=1e-6)
      for a, b in zip(
        p.actor_parameters + p.critic_parameters,
        ref.actor_parameters + ref.critic_parameters,
        strict=True,
      ):
        torch.testing.assert_close(a, b)
  finally:
    dist.destroy_process_group()


def test_ddp_matches_combined_batch_with_uneven_resets(tmp_path):
  mp.spawn(_rank, args=(f"file://{tmp_path / 'ppo'}",), nprocs=2)


def test_legacy_negative_std_can_recover_from_the_floor():
  dist = ReparameterizedGaussian(2)
  with torch.no_grad():
    dist.std_param.copy_(torch.tensor([-0.1, 0.25]))
  dist.project_std()
  dist.update(torch.zeros(4, 2))
  metrics = dist.metrics(("left", "right"))
  assert metrics["actor_std/at_floor_fraction"] == 0.5
  assert metrics["actor_std/left"] == pytest.approx(dist.min_std)
  assert metrics["actor_std/mean"] == pytest.approx(dist.std.mean().item())
  (-dist.std.mean()).backward()
  torch.optim.SGD(dist.parameters(), lr=0.1).step()
  assert dist.std_param[0] > dist.min_std
