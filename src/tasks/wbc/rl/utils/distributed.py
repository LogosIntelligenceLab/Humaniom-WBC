"""Collectives shared by the WBC SuperMimic learners."""

import torch
import torch.distributed as dist


def is_distributed():
  return dist.is_available() and dist.is_initialized()


def get_world_size():
  return dist.get_world_size() if is_distributed() else 1


@torch.no_grad()
def average_gradients(parameters):
  """Average before gradient clipping, including for the captured learners."""
  if get_world_size() == 1:
    return
  grads = [param.grad for param in parameters if param.requires_grad]
  flat = torch.cat([grad.reshape(-1) for grad in grads])
  dist.all_reduce(flat)
  flat.div_(dist.get_world_size())
  for grad, reduced in zip(
    grads, flat.split([grad.numel() for grad in grads]), strict=True
  ):
    grad.copy_(reduced.view_as(grad))


def common_replay_mask(mask: torch.Tensor) -> torch.Tensor:
  """Only run updates for which every rank has usable replay data."""
  if get_world_size() == 1:
    return mask
  mask = mask.int()
  dist.all_reduce(mask, op=dist.ReduceOp.MIN)
  return mask.bool()
