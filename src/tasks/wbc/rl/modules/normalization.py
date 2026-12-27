import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils._contextlib import _DecoratorContextManager

from ..utils import distributed as aa


class VecNorm(nn.Module):
  """Reference observation moments: update on rollout, freeze during PPO.

  WBC observations are flat vectors. Keep raw EMA sums and the variance floor
  (rather than a library's different variance estimator) for numerical parity.
  """

  FROZEN = False

  def __init__(self, input_shape, decay=0.9999, *, sync_batch=False):
    super().__init__()
    self.input_shape = (
      (input_shape,) if isinstance(input_shape, int) else tuple(input_shape)
    )
    self.sync_batch = sync_batch
    self.decay = decay
    self.eps = 1e-5
    self.register_buffer("sum", torch.zeros(self.input_shape))
    self.register_buffer("ssq", torch.zeros(self.input_shape))
    self.register_buffer("count", torch.tensor(0.0))
    # Retain this scalar in the original checkpoint layout.
    self.register_buffer("count_factor", torch.tensor(1))

  def forward(self, input_vector):
    if not self.FROZEN:
      batch = input_vector.reshape(-1, *self.input_shape).float()
      sums = batch.to(self.sum.dtype).sum(0)
      squares = batch.square().to(self.ssq.dtype).sum(0)
      world = aa.get_world_size() if self.sync_batch else 1
      if world > 1:
        packed = torch.stack((sums, squares))
        dist.all_reduce(packed)
        sums, squares = packed.unbind()
      self.count.mul_(self.decay).add_(batch.shape[0] * world)
      self.sum.mul_(self.decay).add_(sums)
      self.ssq.mul_(self.decay).add_(squares)
    mean, std = self._compute()
    return (input_vector - mean) / std

  def _compute(self):
    denom = self.count.clamp_min(1.0)
    mean = self.sum / denom
    var = (self.ssq / denom - mean.pow(2)).clamp_min(self.eps)
    return mean, var.sqrt()

  class freeze(_DecoratorContextManager):
    def __enter__(self):
      self.prev_state = VecNorm.FROZEN
      VecNorm.FROZEN = True

    def __exit__(self, exc_type, exc_value, traceback):
      VecNorm.FROZEN = self.prev_state


def check_vecnorm_divergence(norms):
  """Compare all observation groups with one collective and one host transfer."""
  groups = [torch.stack(norm._compute()) for norm in norms.values()]
  local = torch.cat(groups, dim=-1)
  gathered = [torch.empty_like(local) for _ in range(aa.get_world_size())]
  dist.all_gather(gathered, local)
  diff = (torch.stack(gathered) - local).abs()
  parts = diff.split([group.size(-1) for group in groups], dim=-1)
  errors = torch.stack([part.sum(-1).T for part in parts]).tolist()
  return zip(norms, errors, strict=True)


class ObservationNormalizer(nn.Module):
  """Frozen per-group moments for the native model's inference/export path."""

  def __init__(self, norms, keys, sizes):
    super().__init__()
    self.norms = nn.ModuleList([norms[key] for key in keys])
    self.sizes = sizes

  def forward(self, value):
    normalized = []
    for norm, x in zip(self.norms, value.split(self.sizes, dim=-1), strict=True):
      mean, std = norm._compute()
      normalized.append((x - mean) / std)
    return torch.cat(normalized, dim=-1)
