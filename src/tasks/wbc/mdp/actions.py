from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api import string as string_utils


def delayed_action(action_buf, delay, decimation, substep):
  index = ((delay - substep + decimation - 1) // decimation).clamp(
    0, action_buf.shape[1] - 1
  )
  return action_buf.gather(
    1, index[..., None].expand(-1, -1, action_buf.shape[-1])
  ).squeeze(1)


class JointPosition(ActionTerm):
  """Joint position controller with actuator delay and exponential smoothing."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.asset = self._entity
    self.device_index_cache = {}
    if cfg.clip is not None:
      raise ValueError("WBC delayed position actions require clip=None.")
    action_scaling = cfg.scale
    self.min_delay = cfg.min_delay
    self.max_delay = cfg.max_delay
    if not 0 <= self.min_delay <= self.max_delay:
      raise ValueError("Expected 0 <= min_delay <= max_delay.")
    self.alpha_range = cfg.alpha_range
    if isinstance(action_scaling, float):
      action_scaling = {".*": float(action_scaling)}
    (_, self.joint_names, scaling) = string_utils.resolve_matching_names_values(
      dict(action_scaling), self.asset.cfg.joint_names_simulation
    )
    self.joint_ids = torch.tensor(
      [self.asset.joint_names.index(name) for name in self.joint_names],
      device=self.device,
    )
    self.action_scaling = torch.tensor(scaling, device=self.device)
    self.names = list(self.joint_names)
    self.default_joint_pos = self.asset.data.default_joint_pos.clone()
    # Slot zero is the current action. Policy observations need the last three slots.
    delay_hist = max(3, 1 + ceil(self.max_delay / env.cfg.decimation))
    with torch.device(self.device):
      self.action_buf = torch.zeros(self.num_envs, delay_hist, self.action_dim)
      self.applied_action = torch.zeros(self.num_envs, self.action_dim)
      self.alpha = torch.ones(self.num_envs, 1)
      self.delay = torch.zeros(self.num_envs, 1, dtype=torch.long)
      self.offset = torch.zeros(self.num_envs, len(self.asset.joint_names))

  @property
  def action_dim(self) -> int:
    return len(self.joint_ids)

  def reset(self, env_ids):
    self.action_buf[env_ids] = 0
    self.applied_action[env_ids] = 0
    self.delay[env_ids] = torch.randint(
      self.min_delay, self.max_delay + 1, (len(env_ids), 1), device=self.device
    )
    alpha = torch.empty(len(env_ids), 1, device=self.device).uniform_(
      self.alpha_range[0], self.alpha_range[1]
    )
    # Sample the full zero-delay deployment path, including unfiltered commands.
    self.alpha[env_ids] = torch.where(self.delay[env_ids] == 0, 1.0, alpha)

  def process_actions(self, action: torch.Tensor):
    self.action_buf = self.action_buf.roll(1, dims=1)
    self.action_buf[:, 0] = action
    self._substep = 0

  def apply_actions(self):
    substep = self._substep
    self._substep += 1
    target = delayed_action(
      self.action_buf, self.delay, self._env.cfg.decimation, substep
    )
    self.applied_action.lerp_(target, self.alpha)
    pos_target = self.default_joint_pos + self.offset
    pos_target[:, self.joint_ids] += self.applied_action * self.action_scaling
    self.asset.set_joint_position_target(pos_target)

  @property
  def raw_action(self):
    return self.action_buf[:, 0]

  def find_names(self, names, preserve_order=False):
    return string_utils.resolve_matching_names(
      names, self.names, preserve_order=preserve_order
    )


@dataclass(kw_only=True)
class WbcJointPositionActionCfg(ActionTermCfg):
  entity_name: str = "robot"
  scale: dict[str, float] = field(default_factory=dict)
  min_delay: int = 0
  max_delay: int = 3
  alpha_range: tuple[float, float] = (0.8, 1.0)

  def build(self, env):
    return JointPosition(self, env)
