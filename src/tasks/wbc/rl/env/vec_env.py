"""Native RSL interface for grouped WBC rewards and checked transitions."""

import torch
from tensordict import TensorDict

from mjlab.rl import RslRlVecEnvWrapper
from src.tasks.wbc.utils.rollout_compile import (
  compile_rollout_function,
  finite_row_masks,
  sanitize_rows,
)

from .transition import RolloutStats, guard_transition


class VecEnvWrapper(RslRlVecEnvWrapper):
  def __init__(self, env, clip_actions=None):
    # The base constructor resets immediately; reference reset is after model init.
    self.env, self.clip_actions = env, clip_actions
    self.num_envs, self.device = env.num_envs, torch.device(env.device)
    self.max_episode_length = env.max_episode_length
    self.num_actions = env.action_manager.total_action_dim
    self._modify_action_space()
    self.metrics = RolloutStats(env)
    self.nan_guard = env.cfg.nan_guard.lower()
    if self.nan_guard not in {"sanitize", "error", "off"}:
      raise ValueError(f"Invalid nan_guard: {self.nan_guard}")
    self._finite_row_masks, self._sanitize_rows = None, None
    if "nan_guard" in env.cfg.rollout_compile and self.device.type == "cuda":
      self._finite_row_masks = compile_rollout_function(finite_row_masks)
      self._sanitize_rows = compile_rollout_function(sanitize_rows)
    self.observation_keys = list(env.observation_manager.group_obs_dim)
    self._obs = TensorDict(
      {
        key: torch.zeros(self.num_envs, *shape, device=self.device)
        for key, shape in env.observation_manager.group_obs_dim.items()
      },
      [self.num_envs],
      device=self.device,
    )
    self._obs["is_init"] = torch.ones(
      self.num_envs, 1, dtype=torch.bool, device=self.device
    )
    # Command.reset initializes WBC history. Only replay needs measurements
    # on reset, so avoid recomputing all other groups for every live row.
    manager = env.observation_manager
    compute_group = manager.compute_group

    def collect(group_name, update_history=False, env_ids=None):
      if env_ids is not None and group_name != "policy":
        return self._obs[group_name]
      return compute_group(group_name, update_history, env_ids)

    manager.compute_group = collect

  def get_observations(self):
    # The native runner calls this more than once; never sample noise here.
    return self._obs

  def reset(self, env_ids=None):
    ids = (
      torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    )
    if not len(ids):
      return self._obs, self.env.extras
    self._obs = self._obs.clone()
    obs, extras = self.env.reset(env_ids=ids)
    self.metrics.reset(ids)
    # Store real reset measurements for replay, but both actors see zeros.
    self._record_reset(ids, obs)
    for key in self.observation_keys:
      self._obs[key][ids] = 0.0
    self._obs["is_init"][ids] = True
    return self._obs, extras

  def step(self, actions):
    obs, _, _, step_extras = super().step(actions)
    result = obs.to(self.device)
    result.update(self.metrics.compute())
    result.update(
      terminated=self.env.termination_manager.terminated[:, None].clone(),
      truncated=self.env.termination_manager.time_outs[:, None].clone(),
      done=(
        self.env.termination_manager.terminated | self.env.termination_manager.time_outs
      )[:, None],
      discount=torch.ones(self.num_envs, 1, device=self.device),
    )
    if self.nan_guard != "off" and self.env.metrics_manager.active_terms:
      # These diagnostics used to reach the guard as reward-manager statistics.
      result["_metric_values"] = self.env.metrics_manager._step_values
    self._record_physics(result)
    self._record_targets(result, step_extras)
    done_ids, invalid = guard_transition(
      result,
      self.env,
      self.metrics,
      mode=self.nan_guard,
      mask_function=self._finite_row_masks,
      sanitize_function=self._sanitize_rows,
    )
    result.pop("_metric_values", None)
    result["is_init"] = torch.zeros(
      self.num_envs, 1, dtype=torch.bool, device=self.device
    )
    self.metrics.update_ema(invalid)
    self._obs = result.select(*self.observation_keys, "is_init")
    dones = result["done"].squeeze(-1)
    extras = {"transition": result}
    if done_ids.numel():
      valid = done_ids if invalid is None else done_ids[~invalid[done_ids]]
      self.metrics.finish(result["stats"], valid)
      _, reset_extras = self.reset(done_ids)
      extras["log"] = {
        key: value
        for key, value in reset_extras["log"].items()
        # The manager already averaged these over all reset rows.
        if invalid is None and key.startswith("Episode_Metrics/")
      }
    reward = torch.cat(
      [result["reward", key] for key in self.cfg.reward_groups], dim=-1
    ).sum(-1)
    return self._obs, reward, dones.long(), extras

  def _record_reset(self, ids, obs):
    """Allow a learner to read measurements before zeroing the first actor frame."""

  def _record_physics(self, result):
    """Add physical measurements that must pass through the finite-value guard."""

  def _record_targets(self, result, step_extras):
    """Read labels before auto-reset clears the reward state."""
