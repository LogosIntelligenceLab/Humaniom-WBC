"""RSL-RL Gaussian with the WBC sampling and scale rules."""

import torch
from rsl_rl.modules.distribution import GaussianDistribution
from torch.distributions import Normal


class ReparameterizedGaussian(GaussianDistribution):
  min_std = 1e-6

  def sample(self):
    return self._distribution.rsample()

  def update(self, mlp_output):
    self._distribution = Normal(mlp_output, self.std_param.clamp_min(self.min_std))

  @torch.no_grad()
  def project_std(self):
    # Keep the parameter at the differentiable boundary after an optimizer step.
    self.std_param.clamp_min_(self.min_std)

  def metrics(self, joint_names):
    std = self.std_param.detach().clamp_min(self.min_std)
    values = std.tolist()
    metrics = {
      f"actor_std/{name}": value
      for name, value in zip(joint_names, values, strict=True)
    }
    metrics["actor_std/mean"] = sum(values) / len(values)
    metrics["actor_std/at_floor_fraction"] = sum(
      v <= self.min_std for v in values
    ) / len(values)
    return metrics
