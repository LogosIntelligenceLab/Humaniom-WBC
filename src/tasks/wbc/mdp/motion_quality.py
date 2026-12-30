"""Ankle acceleration and reference foot clearance penalties."""

from itertools import product

import mujoco
import numpy as np
import torch

from mjlab.managers.manager_base import ManagerTermBase
from src.tasks.wbc.utils.math import quat_rotate

from .rewards import feet_air_time


def foot_support(model, body_id):
  """Represent collision geometry by support points and spherical radii."""
  points, radii = [], []
  for index in np.flatnonzero(model.geom_bodyid == body_id):
    if not (model.geom_contype[index] or model.geom_conaffinity[index]):
      continue
    kind = model.geom_type[index]
    pos, size = model.geom_pos[index], model.geom_size[index]
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[index])
    rot = rot.reshape(3, 3)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
      points.append(pos)
      radii.append(size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
      points.extend(pos + sign * size[1] * rot[:, 2] for sign in (-1, 1))
      radii.extend((size[0], size[0]))
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
      points.extend(
        pos + rot @ (np.asarray(corner) * size) for corner in product((-1, 1), repeat=3)
      )
      radii.extend([0.0] * 8)
    else:
      raise ValueError(f"Unsupported foot collision geometry: {model.geom(index).name}")
  if not points:
    raise ValueError(f"No active collision geometry for {model.body(body_id).name}")
  return np.asarray(points), np.asarray(radii)


def support_height(pos, quat, points, radii):
  shape = (*pos.shape[:-1], points.shape[-2], 3)
  rotated = quat_rotate(quat[..., None, :].expand(*shape[:-1], 4), points.expand(shape))
  return (pos[..., 2:3] + rotated[..., 2] - radii).amin(-1)


def reference_clearance_cost(reference, actual, cap, scale):
  """Penalize only the shortfall below the capped reference sole height."""
  target = reference.clamp(0.0, cap)
  gap = (target - actual.clamp_min(0.0)).clamp_min(0.0)
  return (gap / scale).square().mean(-1)


def _ramp(env):
  update = getattr(env, "current_iter", 0) // env.cfg.quality_rollout_steps
  return min(max(update / 200.0, 0.0), 1.0)


class FadingAirTime(feet_air_time):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.ramp = torch.zeros((), device=env.device)

  def update(self):
    super().update()
    self.ramp.fill_(_ramp(self._env))

  def score(self, air_time, first_contact):
    return (1 - self.ramp) * super().score(air_time, first_contact)


class MotionQuality(ManagerTermBase):
  """Ankle acceleration and sole clearance for real and imagined steps."""

  def __init__(self, cfg, env):
    super().__init__(env)
    self.command = env.command_manager.get_term("motion")
    self.params = cfg.params
    robot = self.command.asset
    names = cfg.params["body_names"]
    rows = [robot.body_names.index(name) for name in names]
    self.rows = torch.tensor(rows, device=env.device)
    self.sim_ids = robot.data.indexing.body_ids[rows]
    self.ref_ids = torch.tensor(
      [self.command.dataset.body_names.index(name) for name in names],
      device=env.device,
    )
    support = [foot_support(env.sim.mj_model, index) for index in self.sim_ids.tolist()]
    # Duplicate an existing point when padding; it does not affect the minimum.
    width = max(len(radii) for _, radii in support)
    self.points, self.radii = (
      torch.as_tensor(
        np.stack(
          [
            np.take(values, np.minimum(np.arange(width), len(values) - 1), axis=0)
            for values in collection
          ]
        ),
        device=env.device,
        dtype=torch.float32,
      )
      for collection in zip(*support, strict=True)
    )

    self.qacc = robot.data.data.qacc[:]
    self.indices = robot.data.indexing.joint_v_adr[
      [robot.joint_names.index(name) for name in cfg.params["joint_names"]]
    ]
    self.ankle_qacc = torch.zeros((env.num_envs, len(self.indices)), device=env.device)
    self.ramp = torch.zeros((), device=env.device)

  def update(self):
    # Snapshot the last physics substep before the post-step forward and reset.
    self.ankle_qacc.copy_(self.qacc[:, self.indices])
    self.ramp.fill_(_ramp(self._env))

  def score(self, ankle_qacc, ref_pos, ref_quat, foot_pos, foot_quat, origin):
    reference = support_height(
      ref_pos[:, self.ref_ids], ref_quat[:, self.ref_ids], self.points, self.radii
    )
    actual = (
      support_height(foot_pos, foot_quat, self.points, self.radii) - origin[:, 2:3]
    )
    clearance = reference_clearance_cost(
      reference, actual, self.params["clearance_cap"], self.params["clearance_scale"]
    )
    return -self.ramp * (
      self.params["ankle_acc_weight"] * ankle_qacc.square().sum(-1)
      + self.params["clearance_weight"] * clearance
    )

  def __call__(self, env, **kwargs):
    data = self.command.asset.data.data
    motion = self.command.future_ref_motion
    frame = self.command.reward_current_step_index
    return self.score(
      self.ankle_qacc,
      motion.body_pos_w[:, frame],
      motion.body_quat_w[:, frame],
      data.xpos[:, self.sim_ids],
      data.xquat[:, self.sim_ids],
      env.scene.env_origins,
    )
