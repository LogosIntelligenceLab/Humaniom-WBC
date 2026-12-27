# MIT License
#
# Copyright (c) 2023 Botian Xu, Tsinghua University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import logging
import os

import torch
from tensordict import TensorDict


class RolloutStats:
  """Track grouped rewards and completed episodes for both learners."""

  def __init__(self, env):
    self.env = env
    self.cfg = env.cfg
    self.num_envs = env.num_envs
    self.device = env.device
    self._groups = {}
    self.stats = TensorDict({}, [self.num_envs], device=self.device)
    self._term_sums = torch.zeros_like(env.reward_manager._step_reward)
    for i, name in enumerate(env.reward_manager.active_terms):
      group, term = name.split("/", 1)
      self._groups.setdefault(group, []).append(i)
      self.stats[group, term] = self._term_sums[:, i : i + 1]
    for group in self._groups:
      self.stats[group, "return"] = torch.zeros(self.num_envs, 1, device=self.device)
    for name in env.termination_manager.active_terms:
      self.stats["termination", name] = torch.zeros(
        self.num_envs, 1, device=self.device
      )
    for key in ("success", "long_episode", "first_step_failure", "episode_len"):
      self.stats[key] = torch.zeros(self.num_envs, 1, device=self.device)
    self._keys = tuple(self.stats.keys(True, True))
    self.nonfinite_rows = self._nonfinite_total = 0
    self.diverged_rows = self._diverged_total = 0
    self._totals = torch.zeros(3 + len(self._keys), device=self.device)
    self.last_invalid = None
    self._ema_sum = torch.zeros(
      len(env.reward_manager.active_terms), device=self.device
    )
    self._ema_count = torch.zeros_like(self._ema_sum)

  def finish(self, stats, ids):
    # Read sanitized terminal rows before resetting their histories.
    values = torch.cat([stats[k] for k in self._keys], dim=1)
    self._totals[2] += len(ids)
    self._totals[3:] += values.index_select(0, ids).sum(0)

  def pop(self, distributed=False):
    # Reduce the interval count with episode stats, including ranks with no resets.
    self._totals[0] = self.nonfinite_rows
    self._totals[1] = self.diverged_rows
    self.nonfinite_rows = self.diverged_rows = 0
    if distributed:
      torch.distributed.all_reduce(self._totals)
    invalid, diverged, count, *sums = self._totals.tolist()
    self._totals.zero_()
    self._nonfinite_total += int(invalid)
    self._diverged_total += int(diverged)
    metrics = {
      "env/diverged_rows": int(diverged),
      "env/diverged_rows_total": self._diverged_total,
      "env/nonfinite_rows": int(invalid),
      "env/nonfinite_rows_total": self._nonfinite_total,
    }
    if count:
      for key, value in zip(self._keys, sums, strict=True):
        name = "/".join(key) if isinstance(key, tuple) else key
        metrics[f"train/stats/{name}"] = value / count
    return metrics

  @property
  def stats_ema(self):
    values = self._ema_sum / self._ema_count.clamp_min(1e-8)
    return {
      "reward." + name: value
      for name, value in zip(
        self.env.reward_manager.active_terms, values.tolist(), strict=True
      )
    }

  def reset(self, env_ids):
    self.stats[env_ids] = 0.0

  def update_ema(self, invalid):
    self.last_invalid = invalid
    values = self.env.reward_manager._step_reward
    keep = torch.isfinite(values)
    if invalid is not None:
      keep &= ~invalid[:, None]
    self._ema_sum.mul_(0.99).add_(torch.where(keep, values, 0.0).sum(0))
    self._ema_count.mul_(0.99).add_(keep.sum(0))

  def compute(self):
    values = self.env.reward_manager._step_reward
    result = TensorDict({}, [self.num_envs], device=self.device)
    for group, indices in self._groups.items():
      # torch.cat(...).sum preserves the reference's reduction layout.
      terms = [values[:, i : i + 1] for i in indices]
      total = (
        torch.cat(terms, 1).sum(1, keepdim=True)
        if group in self.cfg.reward_groups
        else torch.zeros(self.num_envs, 1, device=self.device)
      )
      self.stats[group, "return"].add_(total)
      if group in self.cfg.reward_groups:
        result["reward", group] = (
          total * self.env.step_dt if self.cfg.scale_rewards_by_dt else total
        )
    self._term_sums.add_(values)
    length = self.env.episode_length_buf
    terms = self.env.termination_manager
    success = (
      terms.get_term("motion_timeout")
      & ~terms.terminated
      & ~terms.get_term("pelvis_xy_timeout")
    )
    self.stats["episode_len"].copy_(length[:, None])
    self.stats["long_episode"].copy_(
      (length >= self.env.max_episode_length * 0.9)[:, None]
    )
    self.stats["first_step_failure"].copy_(((length == 1) & terms.terminated)[:, None])
    self.stats["success"].copy_(success[:, None])
    for name in terms.active_terms:
      self.stats["termination", name].copy_(terms.get_term(name)[:, None])
    result["stats"] = self.stats.clone()
    return result


def guard_transition(
  td, env, metrics, *, mode, mask_function=None, sanitize_function=None
):
  """Return reset indices and, only on faults, the invalid transition mask."""
  done = td["done"].squeeze(-1)
  if mode == "off":
    return done.nonzero().flatten(), None
  leaves = [
    (key, value)
    for key, value in td.items(True, True)
    if isinstance(value, torch.Tensor)
    and value.is_floating_point()
    and value.ndim > 0
    and value.shape[0] == td.batch_size[0]
  ]
  values = tuple(value for _, value in leaves)
  if mask_function is None:
    from src.tasks.wbc.utils.rollout_compile import finite_row_masks

    mask_function = finite_row_masks
  data = env.sim.data
  ankle = env.reward_manager.get_term_cfg("loco/motion_quality").func.ankle_qacc
  invalid, masks = mask_function(
    values, data.qpos, data.qvel, data.qacc, env.scene.env_origins, data.overflow, ankle
  )
  # A fault selects all rows for inspection, not for reset. In the common
  # case this single nonzero also supplies the reset indices to the caller.
  done_ids = (done | invalid.any()).nonzero().flatten()
  if len(done_ids) < len(done):
    return done_ids, None
  ids = invalid.nonzero().flatten()
  if not len(ids):
    return done_ids, None
  nonfinite = torch.stack(masks).any(0)
  for value in (data.qpos, data.qvel, data.qacc, ankle):
    nonfinite |= ~value.isfinite().all(1)
  count = int(nonfinite.sum())
  metrics.nonfinite_rows += count
  metrics.diverged_rows += len(ids) - count
  command = env.command_manager.get_term("motion")
  ds = command.dataset
  # Never rewind to the same failed simulation state on the following reset.
  ds.motion_ids[ids] = -1
  # Report source-local IDs in the original shard, before resetting these rows.
  for i in ids[:5].tolist():
    source = int(ds.source_ids[i])
    detail = (
      f"rank={os.environ.get('RANK', '0')} env={i} source={ds.source_names[source]} "
      f"motion={int(command.motion_ids[i] - ds.route_offsets[source])} frame={int(command.t[i]) - 1} "
      f"max_vel={float(data.qvel[i].abs().max()):.4g} "
      f"max_acc={float(data.qacc[i].abs().max()):.4g} overflow={int(data.overflow[i])}"
    )
    offenders = [key for (key, _), bad in zip(leaves, masks, strict=True) if bad[i]]
    if mode == "error":
      raise RuntimeError(f"Unstable transition: {detail}, keys={offenders}")
    logging.warning("Reset unstable transition: %s, keys=%s", detail, offenders[:5])
  if sanitize_function is None:
    from src.tasks.wbc.utils.rollout_compile import sanitize_rows

    sanitize_function = sanitize_rows
  for (key, _), value in zip(leaves, sanitize_function(values, invalid), strict=True):
    td.set(key, value)
  td["terminated"][invalid] = True
  td["truncated"][invalid] = False
  td["done"][invalid] = True
  td["discount"][invalid] = 0.0
  return done.nonzero().flatten(), invalid
