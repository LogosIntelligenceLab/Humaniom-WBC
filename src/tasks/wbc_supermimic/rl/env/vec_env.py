"""Collect SuperMimic dynamics targets before the shared WBC reset."""

import torch

from src.tasks.wbc.rl.env.vec_env import VecEnvWrapper as WbcVecEnvWrapper


class VecEnvWrapper(WbcVecEnvWrapper):
  def __init__(self, env, clip_actions=None):
    super().__init__(env, clip_actions)
    self.prediction_slices = {}
    self._binary_target_readers = []
    self.binary_dim = 0
    self.ankle_qacc = None
    for name in env.reward_manager.active_terms:
      cfg = env.reward_manager.get_term_cfg(name)
      if name == "loco/motion_quality":
        self.ankle_qacc = getattr(cfg.func, "ankle_qacc", None)
      read_targets = getattr(cfg, "binary_target_fn", None)
      if read_targets is None:
        continue
      labels = read_targets(cfg.func)
      if (
        labels.ndim != 2
        or labels.dtype != torch.bool
        or len(labels) != self.num_envs
        or labels.shape[1] == 0
      ):
        raise ValueError(
          f"Reward prediction {name!r} must return bool [num_envs, width] with width > 0."
        )
      dim = labels.shape[1]
      self.prediction_slices[name] = slice(self.binary_dim, self.binary_dim + dim)
      self._binary_target_readers.append((name, read_targets, cfg.func, dim))
      self.binary_dim += dim
    self.reset_policy = torch.zeros_like(self._obs["policy"])

  def _read_binary_targets(self):
    labels = []
    for name, read_targets, term, dim in self._binary_target_readers:
      value = read_targets(term)
      if value.shape != (self.num_envs, dim) or value.dtype != torch.bool:
        raise ValueError(
          f"Reward prediction {name!r} must return bool [{self.num_envs}, {dim}]."
        )
      labels.append(value)
    if not labels:
      return torch.empty(self.num_envs, 0, dtype=torch.bool, device=self.device)
    return torch.cat(labels, dim=-1)

  def _record_reset(self, ids, obs):
    self.reset_policy[ids] = obs["policy"][ids]

  def _record_physics(self, result):
    if self.ankle_qacc is not None:
      result["ankle_qacc"] = self.ankle_qacc.clone()

  def _record_targets(self, result, step_extras):
    result["pushed"] = step_extras["pushed"]
    result["binary_targets"] = self._read_binary_targets()

  def step(self, actions):
    self.env.extras["pushed"] = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    return super().step(actions)
