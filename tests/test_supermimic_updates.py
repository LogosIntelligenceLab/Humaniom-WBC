import pytest
import torch

from src.tasks.wbc_supermimic.rl.algorithms.fit_policy import (
  ImaginedPolicy,
  gae_targets,
)
from src.tasks.wbc_supermimic.rl.algorithms.world_model import _optimize_step
from src.tasks.wbc_supermimic.rl.models.dynamics import Dynamics


@pytest.mark.skipif(not torch.cuda.is_bf16_supported(), reason="needs BF16 CUDA")
def test_dynamics_bf16_mlp_returns_fp32_state():
  model = Dynamics(2, 1, 3, torch.ones(2), torch.zeros(2), 0.02, 4, (16,)).cuda()
  dtypes = []
  model.net.register_forward_hook(lambda _, x, y: dtypes.append(y.dtype))
  state = torch.zeros(8, 17, device="cuda")
  state[:, 3] = 1
  action = torch.randn(8, 2, device="cuda", requires_grad=True)
  prediction = model(state, action, state[:, :1])
  assert dtypes == [torch.bfloat16]
  assert prediction.dtype == torch.float32
  prediction.sum().backward()
  assert action.grad.isfinite().all()


def test_world_model_rejects_nonfinite_gradient_before_optimizer_writes():
  model = torch.nn.Linear(1, 1, bias=False)
  torch.nn.init.zeros_(model.weight)
  opt = torch.optim.AdamW(model.parameters())
  # The loss is finite at zero, but the derivative of sqrt is not.
  with pytest.raises(RuntimeError, match="Non-finite world model"):
    _optimize_step(model.weight.sqrt().sum(), model, [opt])
  assert not opt.state
  assert model.weight.eq(0).all()


def test_critic_regression_uses_rollout_values_for_gae():
  policy = object.__new__(ImaginedPolicy)
  policy.critic = policy._critic_mlp = torch.nn.Linear(3, 2)
  policy._amp_critic = False
  policy.critic_opts = [torch.optim.SGD(policy.critic.parameters(), lr=0)]
  policy.num_learning_epochs = 1
  policy.num_mini_batches = 2
  policy.max_grad_norm = 1.0
  policy.max_group_value = torch.tensor([2.0, 3.0])
  policy.gamma, policy.lam = 0.97, 0.95
  inputs = torch.randn(4, 2, 3)
  rewards = torch.randn(4, 2, 2)
  continued = torch.rand(4, 2)
  values = torch.randn(5, 2, 2)
  target = gae_targets(values, rewards, continued, policy.gamma, policy.lam)
  expected = (policy.critic(inputs) - target.clamp(max=policy.max_group_value)).square()
  rows = []
  policy.critic.register_forward_hook(lambda _, x, y: rows.append(len(y)))
  loss = policy._fit_critic(inputs, rewards, continued, values)
  assert rows == [4, 4]
  torch.testing.assert_close(loss, expected.mean(dim=(0, 1)))
