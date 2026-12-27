"""Reference parameter grouping; both optimizers are native PyTorch."""

import torch


def make_optimizers(parameters, lr, weight_decay=0.01, *, capturable=False):
  matrix, other = [], []
  for param in parameters:
    if param.requires_grad:
      (
        matrix if param.dim() == 2 and not getattr(param, "_non_muon", False) else other
      ).append(param)
  opts = []
  if matrix:
    opts.append(torch.optim.Muon(matrix, lr=lr, adjust_lr_fn="match_rms_adamw"))
  if other:
    opts.append(
      torch.optim.AdamW(
        other, lr=lr, weight_decay=weight_decay, fused=True, capturable=capturable
      )
    )
  if not opts:
    raise ValueError("No trainable parameters")
  return opts


class MuonAdamWWrapper:
  def __init__(self, parameter_groups, lr, weight_decay=0.01):
    self.optimizers = []
    for role, parameters in parameter_groups.items():
      opts = make_optimizers(parameters, lr, weight_decay)
      for opt in opts:
        for group in opt.param_groups:
          group["role"] = role
      self.optimizers.extend(opts)
    if not self.optimizers:
      raise ValueError("No trainable parameters")

  @property
  def param_groups(self):
    # load_state_dict replaces each optimizer's group dictionaries.
    return [group for opt in self.optimizers for group in opt.param_groups]

  def step(self):
    for opt in self.optimizers:
      opt.step()

  def zero_grad(self):
    for opt in self.optimizers:
      opt.zero_grad()

  def state_dict(self):
    return {
      "optimizers": [opt.state_dict() for opt in self.optimizers],
      "class": self.__class__.__name__,
    }

  def load_state_dict(self, state_dict):
    for opt, state in zip(self.optimizers, state_dict["optimizers"], strict=True):
      opt.load_state_dict(state)
