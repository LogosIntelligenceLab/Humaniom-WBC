"""Consecutive pelvis drift timeout shared by real and imagined trajectories."""

import torch

from mjlab.managers.manager_base import ManagerTermBase


def distance(pos, ref):
  return (pos[..., :2] - ref[..., :2]).norm(dim=-1)


def advance(steps, pos, ref):
  steps = (steps + 1) * (distance(pos, ref) >= 0.37)
  return steps, steps >= 27


class PelvisXYTimeout(ManagerTermBase):
  def __init__(self, cfg, env):
    super().__init__(env)
    self.cmd = env.command_manager.get_term("motion")
    self.steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

  def reset(self, env_ids):
    self.steps[env_ids] = 0

  def __call__(self, env):
    self.cmd.prepare_tracking_state()
    self.steps, timeout = advance(
      self.steps, self.cmd.robot_anchor_pos_w, self.cmd.ref_anchor_pos_w
    )
    return timeout
