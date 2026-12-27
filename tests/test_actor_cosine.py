from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from src.tasks.wbc.rl.algorithms.optim import make_optimizers
from src.tasks.wbc_supermimic.rl.algorithms.cuda_graph import CapturedUpdate
from src.tasks.wbc_supermimic.rl.algorithms.fit_policy import ImaginedPolicy
from src.tasks.wbc_supermimic.rl.algorithms.optim import (
  actor_cosine_lr,
)


def test_actor_cosine_lr():
  for i, expected in [
    (1, 3e-4),
    (6000, 3e-4),
    (12000, 2.325e-4),
    (15000, 1.65e-4),
    (24000, 3e-5),
    (24001, 3e-5),
  ]:
    assert actor_cosine_lr(i, 6000, 24000, 3e-4, 3e-5) == pytest.approx(expected)
  with pytest.raises(ValueError):
    actor_cosine_lr(1, 10, 10, 1, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graphs")
def test_changing_actor_lr_during_graph_replay():
  torch.manual_seed(9)
  actor = torch.nn.Linear(16, 8, device="cuda")
  reference = deepcopy(actor)
  ref_opts = make_optimizers(reference.parameters(), 3e-4, capturable=True)
  p = object.__new__(ImaginedPolicy)
  p.motion_window = SimpleNamespace(fetch=lambda start: start["state"])
  p.actor = actor
  p.dynamic_actor_lr = True
  p.max_grad_norm = 1.0
  p.actor_opts = make_optimizers(actor.parameters(), 3e-4, capturable=True)
  p.critic = p.dynamics = torch.nn.Identity()
  p.horizon = p.reward_scale = 1
  p.reward_groups = {}
  p.imagined_return = lambda x: (actor(x).mean(-1), (), x[:0], x[:, 0], (), None)
  p._fit_critic = lambda: torch.empty(0)
  p.captured_update = CapturedUpdate(lambda b: p._fit_policy(b["state"]))
  for i in range(1, 10):
    x = torch.randn(64, 16, device="cuda")
    lr = actor_cosine_lr(i, 4, 9, 3e-4, 0.0)
    for opt in p.actor_opts + ref_opts:
      opt.param_groups[0]["lr"] = lr
    result = p.fit_policy(TensorDict({"state": x}, [64], device=x.device))
    assert result["fit_policy/cuda_graph_replayed"] == int(i >= 4)
    reference.zero_grad(set_to_none=True)
    (-reference(x).mean(-1).mean()).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    torch.nn.utils.clip_grad_value_(reference.parameters(), 0.1)
    for opt in ref_opts:
      opt.step()
    for v, r in zip(actor.parameters(), reference.parameters(), strict=True):
      torch.testing.assert_close(v, r, rtol=1e-6, atol=1e-7)
