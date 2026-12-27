"""Check mixed-precision Critic regression in the joint policy graph."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from src.tasks.wbc.rl.algorithms.optim import make_optimizers
from src.tasks.wbc_supermimic.rl.algorithms.cuda_graph import CapturedUpdate
from src.tasks.wbc_supermimic.rl.algorithms.fit_policy import ImaginedPolicy


def _learner(actor, critic, *, capture, dynamic):
  p = object.__new__(ImaginedPolicy)
  p.motion_window = SimpleNamespace(fetch=lambda start: start["state"])
  p.actor, p.critic, p.dynamics = actor, critic, torch.nn.Identity()
  p.actor_opts = make_optimizers(actor.parameters(), 3e-4, capturable=True)
  p.critic_opts = make_optimizers(critic.parameters(), 3e-4, capturable=True)
  p._critic_mlp, p._amp_critic = critic, True
  p.dynamic_actor_lr = dynamic
  p.captured_update = CapturedUpdate(p._fit_policy) if capture else None
  p.num_learning_epochs, p.num_mini_batches = 5, 4
  p.max_grad_norm, p.reward_scale, p.horizon = 1.0, 1.0, 2
  p.gamma, p.lam = 0.99, 0.95
  p.reward_groups = {"tracking": [], "loco": []}
  p.max_group_value = torch.tensor([3.0, 2.0], device="cuda")

  def imagined(start):
    x = start["state"]
    action = actor(x)
    states = torch.stack((x, action, action + x))
    values = p._critic_mlp(states)
    returns = values[-1].sum(-1)
    data = (
      states[:-1].detach().bfloat16(),
      states[:2, :, :2].detach(),
      x[:, :2].sigmoid().T,
      values.detach(),
    )
    return returns, (), x.new_empty(0), returns, data, None

  p.imagined_return = imagined
  return p


@pytest.mark.skipif(not torch.cuda.is_bf16_supported(), reason="needs BF16 CUDA")
@pytest.mark.parametrize("dynamic", [True, False])
def test_joint_graph_matches_eager(dynamic):
  torch.manual_seed(2)
  actor = torch.nn.Linear(16, 16, device="cuda", dtype=torch.float32)
  critic = torch.nn.Linear(16, 2, device="cuda", dtype=torch.float32)
  graph = _learner(actor, critic, capture=True, dynamic=dynamic)
  eager = _learner(deepcopy(actor), deepcopy(critic), capture=False, dynamic=dynamic)
  assert type(graph.critic_opts[0]) is torch.optim.Muon
  # Python step hooks run during capture, never during replay.
  dtypes = []
  critic.register_forward_hook(lambda _, x, y: dtypes.append(y.dtype))
  steps = []
  graph.critic_opts[-1].register_step_pre_hook(
    lambda *_: steps.append(torch.cuda.is_current_stream_capturing())
  )
  for i in range(7):
    x = torch.randn(64, 16, device="cuda")
    batch = TensorDict({"state": x}, [64], device=x.device)
    if dynamic:
      for opt in graph.actor_opts + eager.actor_opts:
        opt.param_groups[0]["lr"] = 3e-4 * min(1.0, (6 - i) / 3)

    # Replay and eager must draw the same shuffled, nonidentical minibatches.
    rng = torch.cuda.get_rng_state()
    expected = eager.fit_policy(batch)
    torch.cuda.set_rng_state(rng)
    actual = graph.fit_policy(batch)
    assert actual["fit_policy/cuda_graph_replayed"] == int(i >= 3)
    for key in ("critic/tracking.value_loss", "critic/loco.value_loss"):
      assert actual[key] == pytest.approx(expected[key])
    for model, reference in ((actor, eager.actor), (critic, eager.critic)):
      for v, r in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(v, r, rtol=1e-6, atol=1e-7)
    assert graph.critic_opts[-1].state[critic.bias]["step"].item() == (i + 1) * 20
  assert steps == [False] * 60 + [True] * 20
  assert dtypes == ([torch.float32] + [torch.bfloat16] * 20) * 4
