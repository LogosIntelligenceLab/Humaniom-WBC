from __future__ import annotations

from typing import TYPE_CHECKING, List, Sequence, cast

import torch

from mjlab.managers import RewardManager, SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import ContactSensor as MJLabContactSensor
from mjlab.utils.lab_api.string import resolve_matching_names
from src.tasks.wbc.mdp.commands import RobotTracking

from .utils import cached_device_indices, find_bodies, find_sensor_bodies

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def foot_height(term, position):
  """Minimum world height of the ankle and toe on flat ground."""
  return torch.minimum(
    position[:, term.body_indices, 2], position[:, term.body2_indices, 2]
  )


class WbcRewardManager(RewardManager):
  """Keep unscaled terms and let the rollout guard handle nonfinite rewards."""

  def compute(self, dt):
    self._env.command_manager.get_term("motion").prepare_tracking_state()
    for cfg in self._term_cfgs:
      if hasattr(cfg.func, "update"):
        cfg.func.update()
    return self.compute_terms(dt)

  def compute_terms(self, dt):
    self._reward_buf.zero_()
    for index, (name, cfg) in enumerate(
      zip(self._term_names, self._term_cfgs, strict=True)
    ):
      if cfg.weight == 0.0:
        self._step_reward[:, index] = 0.0
        continue
      value = cfg.func(self._env, **cfg.params)
      self._check_term_shape(name, value)
      value = value * cfg.weight
      self._step_reward[:, index] = value
      self._episode_sums[name].add_(value)
      self._reward_buf.add_(value)
    return self._reward_buf


def joint_pos_limits(
  env, asset_cfg: SceneEntityCfg, soft_factor: float, max_soft_factor: float
):
  """Relax only the side used by the reference, retaining a margin at each stop."""
  asset = env.scene[asset_cfg.name]
  ids = cached_device_indices(asset, asset_cfg.joint_ids)
  q = asset.data.joint_pos[:, ids]
  ref = env.command_manager.get_term("motion").ref_joint_pos_asset[:, ids]
  lo, hi = asset.data.joint_pos_limits[:, ids].unbind(-1)
  mid, half = (lo + hi) * 0.5, (hi - lo) * 0.5
  lower = ref.clamp(mid - max_soft_factor * half, mid - soft_factor * half)
  upper = ref.clamp(mid + soft_factor * half, mid + max_soft_factor * half)
  return -((lower - q).relu() + (q - upper).relu()).sum(-1)


class self_collisions(ManagerTermBase):
  def __init__(self, cfg, env):
    super().__init__(env)
    self.command = env.command_manager.get_term("motion")
    sensor_name = cfg.params.get("sensor_name", "self_collision")
    force_threshold = cfg.params.get("force_threshold", 10.0)
    self.sensor_name = sensor_name
    self.force_threshold = force_threshold
    self.contact_sensor: MJLabContactSensor = self._env.scene.sensors[sensor_name]
    self.hit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def update(self):
    data = self.contact_sensor.data
    if hasattr(data, "force_history") and data.force_history is not None:
      force_mag = torch.norm(data.force_history, dim=-1)
      self.hit = (force_mag > self.force_threshold).any(dim=1).any(dim=-1)
    elif hasattr(data, "net_forces_w") and data.net_forces_w is not None:
      force_mag = torch.norm(data.net_forces_w, dim=-1)
      self.hit = (force_mag > self.force_threshold).any(dim=1)
    else:
      raise ValueError(
        f"Contact sensor {self.sensor_name} has no collision force data."
      )

  def __call__(self, env, **kwargs):
    return self.hit.float()


def self_collision_target(term: self_collisions):
  return term.hit[:, None]


def action_rate_l2(env):
  """Penalize target angle changes in radians at the policy rate."""
  action = env.action_manager.get_term("action")
  buf = action.action_buf
  return -((buf[:, 0] - buf[:, 1]) * action.action_scaling).square().sum(-1)


def action_accel_l2(env):
  """Second difference rejects alternating commands while allowing uniform motion."""
  action = env.action_manager.get_term("action")
  buf = action.action_buf
  delta = buf[:, 0] - 2 * buf[:, 1] + buf[:, 2]
  return -(delta * action.action_scaling).square().sum(-1)


def joint_vel_l2(env, asset_cfg: SceneEntityCfg):
  asset = env.scene[asset_cfg.name]
  ids = cached_device_indices(asset, asset_cfg.joint_ids)
  return -asset.data.joint_vel[:, ids].square().sum(dim=-1)


def survival(env):
  return torch.ones(env.num_envs, device=env.device)


def _current_in_contact(contact_sensor, body_ids: torch.Tensor) -> torch.Tensor:
  """Return [N, B] in-contact mask using the configured history window."""
  contact_sensor = cast(MJLabContactSensor, contact_sensor)
  data = contact_sensor.data
  force_history = getattr(data, "force_history", None)
  if force_history is not None:
    force_mag = force_history[:, body_ids].norm(dim=-1)
    return force_mag.gt(0.0).any(dim=-1)
  current_contact_time = getattr(data, "current_contact_time", None)
  if current_contact_time is not None:
    return current_contact_time[:, body_ids] > 1e-06
  raise RuntimeError("Contact sensor does not expose usable contact fields.")


class feet_air_time(ManagerTermBase):
  def __init__(self, cfg, env):
    super().__init__(env)
    body_names = cfg.params["body_names"]
    thres = cfg.params["thres"]
    height_range = cfg.params.get("height_range", (0.035, 0.155))
    time_factor_range = cfg.params.get("time_factor_range", (0.2, 2.0))
    body2_names = cfg.params.get("body2_names", None)
    self.asset = self._env.scene.entities["robot"]
    self.contact_sensor: MJLabContactSensor = self._env.scene.sensors["contact_forces"]
    (body_indices, matched_body_names) = find_bodies(self.asset, body_names)
    self.body_indices = torch.as_tensor(
      body_indices, dtype=torch.long, device=self.device
    )
    if body2_names is None:
      self.body2_indices = self.body_indices
    else:
      (body2_indices, _) = find_bodies(self.asset, body2_names)
      self.body2_indices = torch.as_tensor(
        body2_indices, dtype=torch.long, device=self.device
      )
      if len(self.body2_indices) != len(self.body_indices):
        raise ValueError("body2_names must match body_names length for feet_air_time.")
    (sensor_ids, sensor_names) = find_sensor_bodies(
      self.asset, self.contact_sensor, matched_body_names
    )
    if set(sensor_names) != set(matched_body_names):
      missing = sorted(set(matched_body_names) - set(sensor_names))
      raise RuntimeError(f"feet_air_time: missing feet in contact sensor: {missing}")
    self.sensor_body_ids = torch.as_tensor(sensor_ids, device=self.device)
    self.current_contact = torch.zeros(
      self.num_envs, len(self.sensor_body_ids), dtype=torch.bool, device=self.device
    )
    self.prev_contact = torch.zeros_like(self.current_contact)
    self.is_first_contact = torch.zeros_like(self.current_contact)
    self.current_air_time = torch.zeros_like(self.current_contact, dtype=torch.float32)
    self.reward_time = torch.zeros_like(self.current_air_time)
    self.air_ratio = torch.zeros_like(self.current_air_time)
    self.thres = thres
    if len(height_range) != 2:
      raise ValueError("height_range must have exactly two values for feet_air_time.")
    if len(time_factor_range) != 2:
      raise ValueError(
        "time_factor_range must have exactly two values for feet_air_time."
      )
    self.air_h_low = float(height_range[0])
    self.air_h_high = float(height_range[1])
    self.air_h_span = max(self.air_h_high - self.air_h_low, 1e-06)
    self.air_time_factor_low = float(time_factor_range[0])
    self.air_time_factor_high = float(time_factor_range[1])
    self.air_time_factor_span = self.air_time_factor_high - self.air_time_factor_low

  def reset(self, env_ids):
    self.current_contact[env_ids] = False
    self.prev_contact[env_ids] = False
    self.is_first_contact[env_ids] = False
    self.current_air_time[env_ids] = 0.0
    self.reward_time[env_ids] = 0.0
    self.air_ratio[env_ids] = 0.0

  def update(self):
    self.prev_contact[:] = self.current_contact
    self.current_contact[:] = _current_in_contact(
      self.contact_sensor, self.sensor_body_ids
    )
    self.is_first_contact[:] = ~self.prev_contact & self.current_contact
    feet_height = foot_height(self, self.asset.data.body_link_pos_w)
    self.air_ratio.copy_(self.height_ratio(feet_height))
    self.current_air_time += self.air_time_increment(self.air_ratio)
    self.reward_time.copy_(self.current_air_time)
    self.current_air_time.masked_fill_(self.current_contact, 0.0)

  def __call__(self, env, **kwargs):
    return self.score(self.reward_time, self.is_first_contact)

  def height_ratio(self, height):
    return ((height - self.air_h_low) / self.air_h_span).clamp(0.0, 1.0)

  def air_time_increment(self, height_ratio):
    return self._env.step_dt * (
      self.air_time_factor_low + height_ratio * self.air_time_factor_span
    )

  def score(self, air_time, first_contact):
    return ((air_time - self.thres).clamp_max(0.0) * first_contact).sum(-1)


def foot_contact_target(term: feet_air_time):
  return term.current_contact


class WindowedRootDisplacementBuffer:
  """Track XY displacement residuals without crossing episode boundaries."""

  def __init__(
    self, num_envs: int, history_steps: Sequence[int], device: torch.device | str
  ):
    self.history_steps = tuple(sorted(set((int(step) for step in history_steps))))
    if not self.history_steps or self.history_steps[0] <= 0:
      raise ValueError("history_steps must contain positive integers")
    self.capacity = self.history_steps[-1] + 1
    self.error_history = torch.zeros(num_envs, self.capacity, 2, device=device)
    self.valid_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.write_index = 0

  def reset(self, env_ids: torch.Tensor) -> None:
    self.valid_steps[env_ids] = 0

  def past_error(self) -> torch.Tensor:
    residual_sum = torch.zeros_like(self.error_history[:, 0])
    for history_step in self.history_steps:
      history_index = (self.write_index - history_step) % self.capacity
      past_error = self.error_history[:, history_index]
      valid = self.valid_steps >= history_step
      residual_sum.add_(torch.where(valid[:, None], past_error, 0.0))
    return residual_sum / len(self.history_steps)

  def update(
    self, robot_pos_xy: torch.Tensor, reference_pos_xy: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    current_error = robot_pos_xy - reference_pos_xy
    mean_residual = current_error - self.past_error()
    error = mean_residual.norm(dim=-1)
    self.error_history[:, self.write_index] = current_error
    self.write_index = (self.write_index + 1) % self.capacity
    self.valid_steps.add_(1).clamp_(max=self.capacity)
    return (error, mean_residual)


def _select_tracking_body_names(
  command_manager: RobotTracking, body_names: List[str] | str
) -> tuple[list[int], list[str]]:
  available_body_names = list(command_manager.tracking_body_names)
  (_, selected_body_names) = resolve_matching_names(body_names, available_body_names)
  assert selected_body_names, "No body names matched in tracking_body_names"
  selected_body_indices = [
    available_body_names.index(body_name) for body_name in selected_body_names
  ]
  return (selected_body_indices, selected_body_names)


class windowed_root_displacement_exp(ManagerTermBase):
  """Track windowed XY displacement and absolute world-height error."""

  def __init__(self, cfg, env):
    history_steps = cfg.params.get("history_steps", (200,))
    super().__init__(env)
    self.command = env.command_manager.get_term("motion")
    self.sigma = cfg.params.get("sigma", 0.03)
    self.body_indices_tracking, self.body_names = _select_tracking_body_names(
      self.command, cfg.params.get("body_names", self.command.tracking_body_names)
    )
    if len(self.body_names) != 1:
      raise ValueError(
        f"windowed_root_displacement_exp requires exactly one body, got {self.body_names}"
      )
    self.history = WindowedRootDisplacementBuffer(
      self.num_envs, history_steps, self.device
    )
    self.error = torch.zeros(self.num_envs, device=self.device)

  def reset(self, env_ids) -> None:
    self.history.reset(env_ids)
    self.error[env_ids] = 0.0

  def update(self) -> None:
    body_index = self.body_indices_tracking[0]
    robot_pos = self.command.robot_body_link_pos_w[:, body_index]
    reference_pos = self.command.ref_body_pos_w[:, body_index]
    (error, _) = self.history.update(robot_pos[:, :2], reference_pos[:, :2])
    self.error.copy_(
      root_displacement_error(error, robot_pos[:, 2] - reference_pos[:, 2])
    )

  def __call__(self, env, **kwargs):
    return self.score(self.error)

  def score(self, error):
    return torch.exp(-error / self.sigma)


def root_displacement_error(xy_error, height_error):
  return torch.stack((xy_error, height_error), dim=-1).norm(dim=-1)


def _get_indexes(command, available_names, selected_names):
  # Selection is resolved by mjlab; errors remain indexed in reference motion order.
  indices = [
    i
    for i, name in enumerate(available_names)
    if selected_names is None or name in selected_names
  ]
  if not indices:
    raise ValueError("No configured bodies/joints are present in the motion command")
  return cached_device_indices(command, indices)


def body_pos_local_exp(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.03
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  indices = _get_indexes(command, command.tracking_body_names, asset_cfg.body_names)
  error = command.body_pos_error_local[:, indices]
  return torch.exp(-error.mean(dim=1) / sigma)


def body_ori_exp(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.03
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  indices = _get_indexes(command, command.tracking_body_names, asset_cfg.body_names)
  error = command.body_ori_error[:, indices]
  return torch.exp(-error.mean(dim=1) / sigma)


def body_ori_local_exp(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.03
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  indices = _get_indexes(command, command.tracking_body_names, asset_cfg.body_names)
  error = command.body_ori_error_local[:, indices]
  return torch.exp(-error.mean(dim=1) / sigma)


def body_lin_vel_exp(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.03
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  indices = _get_indexes(command, command.tracking_body_names, asset_cfg.body_names)
  error = command.body_lin_vel_error[:, indices]
  return torch.exp(-error.mean(dim=1) / sigma)


def body_ang_vel_exp(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.03
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  indices = _get_indexes(command, command.tracking_body_names, asset_cfg.body_names)
  error = command.body_ang_vel_error[:, indices]
  return torch.exp(-error.mean(dim=1) / sigma)


def joint_pos_tracking_product(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.03
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  indices = _get_indexes(command, command.tracking_joint_names, asset_cfg.joint_names)
  error = command.joint_pos_error[:, indices]
  return torch.exp(-error.mean(dim=1) / sigma)


def joint_vel_tracking_product(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.03
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  indices = _get_indexes(command, command.tracking_joint_names, asset_cfg.joint_names)
  error = command.joint_vel_error[:, indices]
  return torch.exp(-error.mean(dim=1) / sigma)
