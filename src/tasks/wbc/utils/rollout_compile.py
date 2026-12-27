"""Configurable compilation of tensor-only rollout regions."""

from collections.abc import Callable
from types import FunctionType, MethodType

import torch


def compile_rollout_function(function: Callable, *, dynamic: bool = False) -> Callable:
  # Dynamo caches by code object. Give heterogeneous observation/reward groups
  # separate caches instead of spending one global recompile budget on all groups.
  if isinstance(function, MethodType):
    original = function.__func__
    isolated = FunctionType(
      original.__code__.replace(),
      original.__globals__,
      original.__name__,
      original.__defaults__,
      original.__closure__,
    )
    isolated.__kwdefaults__ = original.__kwdefaults__
    function = MethodType(isolated, function.__self__)
  # Use eager random kernels; fused execution need not preserve per-element draws.
  # Disable CUDA graphs to avoid output aliasing in rollout buffers.
  return torch.compile(
    function,
    fullgraph=True,
    dynamic=dynamic,
    options={"triton.cudagraphs": False, "fallback_random": True},
  )


def finite_row_masks(values, qpos, qvel, qacc, origins, overflow, ankle):
  masks = tuple(
    ~torch.isfinite(value).reshape(value.shape[0], -1).all(dim=1) for value in values
  )
  invalid = torch.zeros_like(masks[0])
  for mask in masks:
    invalid = invalid | mask
  # A diverging solver can produce enormous but finite numbers before NaNs.
  # Bound local state, including the final substep acceleration used for rewards.
  unstable = (
    (overflow != 0)
    | ~((qpos[:, :3] - origins).abs().amax(1) <= 1000)
    | ~(qpos[:, 3:].abs().amax(1) <= 1000)
    | ~(qvel.abs().amax(1) <= 1000)
    | ~(qacc.abs().amax(1) <= 1e6)
    | ~(ankle.abs().amax(1) <= 1e6)
  )
  return invalid | unstable, masks


def sanitize_rows(values: tuple[torch.Tensor, ...], invalid: torch.Tensor):
  return tuple(
    torch.where(
      invalid.reshape(invalid.shape[0], *((1,) * (value.ndim - 1))),
      torch.zeros_like(value),
      value,
    )
    for value in values
  )
