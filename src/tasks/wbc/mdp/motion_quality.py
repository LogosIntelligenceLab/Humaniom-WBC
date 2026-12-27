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


def reference_clearance_cost(reference, actual):
  target = (reference - 0.01).clamp(0.0, 0.05)
  return ((reference > 0.04) * ((target - actual) / 0.05).clamp_min(0).square()).mean(
    -1
  )


class foot_clearance_cost(ManagerTermBase):
  def __init__(self, cfg, env):
    super().__init__(env)
    self.command = env.command_manager.get_term("motion")
    robot = self.command.asset
    names = cfg.params["body_names"]
    self.sim_ids = robot.data.indexing.body_ids[
      [robot.body_names.index(name) for name in names]
    ]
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

  def __call__(self, env, **kwargs):
    data = self.command.asset.data.data
    motion = self.command.future_ref_motion
    frame = self.command.reward_current_step_index
    reference = support_height(
      motion.body_pos_w[:, frame, self.ref_ids],
      motion.body_quat_w[:, frame, self.ref_ids],
      self.points,
      self.radii,
    )
    actual = (
      support_height(
        data.xpos[:, self.sim_ids], data.xquat[:, self.sim_ids], self.points, self.radii
      )
      - env.scene.env_origins[:, 2:3]
    )
    return reference_clearance_cost(reference, actual)


def quality_ramp(update: int) -> float:
  return min(max(update / 200.0, 0.0), 1.0)


def _ramp(env):
  # PPO advances the schedule once per 32 real steps per environment.
  return quality_ramp(getattr(env, "current_iter", 0) // env.cfg.quality_rollout_steps)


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
  """Ankle acceleration and clearance costs shared by both learners."""

  def __init__(self, cfg, env):
    super().__init__(env)
    self.recipe = cfg.params["recipe"]
    self.clearance = foot_clearance_cost(cfg, env)
    robot = env.scene["robot"]
    self.qacc = robot.data.data.qacc[:]
    self.indices = robot.data.indexing.joint_v_adr[
      [robot.joint_names.index(name) for name in cfg.params["joint_names"]]
    ]
    self.rows = torch.tensor(
      [env.scene["robot"].body_names.index(n) for n in cfg.params["body_names"]],
      device=env.device,
    )
    self.ankle_qacc = torch.zeros((env.num_envs, len(self.indices)), device=env.device)
    self.ramp = torch.zeros((), device=env.device)

  def update(self):
    # Snapshot the last physics substep before the post-step forward and reset.
    self.ankle_qacc.copy_(self.qacc[:, self.indices])
    self.ramp.fill_(_ramp(self._env))

  def score(self, acceleration, clearance):
    return -self.ramp * (
      self.recipe["ankle_acc"] * acceleration + self.recipe["clearance"] * clearance
    )

  def __call__(self, env, **kwargs):
    clearance = self.clearance(env)
    ankle = self.ankle_qacc.square().sum(-1)
    self.costs = {"ankle_acc": ankle, "clearance": clearance}
    return self.score(ankle, clearance)

  def metrics(self, invalid=None):
    # Report the schedule that produced the final rollout frame.
    ramp = self.ramp.item()
    result = {"quality/feet_air_time_weight": 4.0 * (1.0 - ramp)}
    for name, cost in self.costs.items():
      weight = self.recipe[name] * ramp
      if invalid is not None:
        cost = cost[~invalid]
      raw = cost.mean().item() if cost.numel() else 0.0
      result[f"quality/raw_{name}"] = raw
      result[f"quality/weight_{name}"] = weight
      result[f"quality/weighted_{name}"] = -weight * raw
    return result
