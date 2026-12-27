from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.managers import SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from src.tasks.wbc.mdp.actions import JointPosition
from src.tasks.wbc.mdp.sparse import (
  PelvisForwardKinematics,
  pack_sparse_pose,
  sparse_feedback,
)
from src.tasks.wbc.utils.math import (
  matrix_from_quat,
  quat_from_angle_axis,
  quat_from_matrix,
  quat_mul,
  quat_rotate_inverse,
)

from .transforms import (
  _body_pose_in_anchor_frame,
  _rollout_kernel,
  _spatial_motion_from_local_poses,
)
from .utils import cached_device_indices, find_joints

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def random_noise(x: torch.Tensor, std: float):
  """HEFT convention: std is a uniform half-range, not a Gaussian sigma."""
  return x + (torch.rand_like(x) * 2.0 - 1.0) * std


def add_spherical_noise(x: torch.Tensor, scale: float):
  """Uniform radius in [0, scale] with an isotropic direction."""
  direction = torch.randn_like(x)
  direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-06)
  radius = torch.rand_like(x[..., :1]) * scale
  return x + direction * radius


def perturb_quaternion(quat: torch.Tensor, scale: float):
  """Left-compose an isotropic rotation with angle uniform in +/- scale radians."""
  axis = torch.randn_like(quat[..., 1:])
  axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-06)
  angle = (torch.rand_like(quat[..., 0]) * 2.0 - 1.0) * scale
  return quat_mul(quat_from_angle_axis(angle, axis), quat)


class _History(ManagerTermBase):
  """Ring with precomputed gather indices for every possible write position."""

  def __init__(self, cfg, env, width=3, default_step=1):
    super().__init__(env)
    self.asset = env.scene.entities["robot"]
    self.noise_std = max(cfg.params.get("noise_std", 0.0), 0.0)
    self.history_steps = cfg.params.get("history_steps", [default_step])
    self.buffer_size = max(self.history_steps) + 1
    self.history_offsets = torch.as_tensor(self.history_steps, device=self.device)
    heads = torch.arange(self.buffer_size, device=self.device)
    self._indices = (
      (heads[:, None] + self.history_offsets) % self.buffer_size
    ).unbind()
    self.head = 0
    self.history_indices = self._indices[0]
    self.buffer = torch.zeros(
      self.num_envs, self.buffer_size, width, device=self.device
    )

  def update(self):
    self.head = (self.head - 1) % self.buffer_size
    self.history_indices = self._indices[self.head]
    self.buffer[:, self.head] = self._value()

  def __call__(self, env, **kwargs):
    return self.buffer[:, self.history_indices].reshape(self.num_envs, -1)


class root_ang_vel_history(_History):
  def _value(self, env_ids=None):
    value = self.asset.data.root_com_ang_vel_b
    if env_ids is not None:
      value = value[env_ids, None].expand(-1, self.buffer_size, -1)
    if self.noise_std > 0:
      value = add_spherical_noise(value, self.noise_std)
    return value

  def initialize_history(self, env_ids):
    self.buffer[env_ids] = self._value(env_ids)


class projected_gravity_history(_History):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.bias_noise_std = cfg.params.get("bias_noise_std", 0.0)
    self.bias_quat = torch.zeros((self.num_envs, 4), device=self.device)
    self.bias_quat[:, 0] = 1.0

  def _value(self, env_ids=slice(None)):
    quat = quat_mul(self.bias_quat[env_ids], self.asset.data.root_link_quat_w[env_ids])
    if self.noise_std > 0:
      quat = perturb_quaternion(quat, self.noise_std)
    gravity = torch.zeros_like(quat[..., 1:])
    gravity[..., 2] = -1.0
    value = quat_rotate_inverse(quat, gravity)
    return value / value.norm(dim=-1, keepdim=True).clamp_min(1e-06)

  def initialize_history(self, env_ids):
    bias = torch.zeros_like(self.bias_quat[env_ids])
    bias[:, 0] = 1.0
    if self.bias_noise_std > 0:
      bias = perturb_quaternion(bias, self.bias_noise_std)
    self.bias_quat[env_ids] = bias
    self.buffer[env_ids] = self._value(env_ids).unsqueeze(1)


class _JointHistory(_History):
  field: str

  def __init__(self, cfg, env):
    joint_ids, self.joint_names = find_joints(
      env.scene.entities["robot"], cfg.params.get("joint_names", ".*")
    )
    super().__init__(cfg, env, width=len(joint_ids), default_step=0)
    self.joint_ids = torch.as_tensor(joint_ids, device=self.device)

  def initialize_history(self, env_ids):
    value = getattr(self.asset.data, self.field)[env_ids[:, None], self.joint_ids]
    self.buffer[env_ids] = value.unsqueeze(1)

  def _value(self):
    value = getattr(self.asset.data, self.field)[:, self.joint_ids]
    if self.noise_std > 0:
      value = random_noise(value, self.noise_std)
    return value


class joint_pos_history(_JointHistory):
  field = "joint_pos"

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.action_manager = cast(JointPosition, env.action_manager.get_term("action"))

  def __call__(self, env, **kwargs):
    selected = self.buffer[:, self.history_indices]
    offset = self.action_manager.offset[:, self.joint_ids]
    return (selected - offset[:, None]).reshape(self.num_envs, -1)

  def current_measurement(self):
    current = self.buffer.index_select(1, self.history_indices[:1]).squeeze(1)
    return current - self.action_manager.offset[:, self.joint_ids]


class joint_vel_history(_JointHistory):
  field = "joint_vel"


def update_policy_history(env, env_ids):
  """Read post-forward state, filling only reset rows without shifting history."""
  manager = env.observation_manager
  for name in manager.active_terms.get("policy", ()):
    term = manager.get_term_cfg("policy", name).func
    if not hasattr(term, "initialize_history"):
      continue
    if env_ids is None:
      term.update()
    else:
      term.initialize_history(env_ids)


def applied_action(env):
  return env.action_manager.get_term("action").applied_action


def prev_actions(env, key: str = "action", steps: int = 1):
  return (
    env.action_manager.get_term(key).action_buf[:, :steps].reshape(env.num_envs, -1)
  )


def full_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Read simulator state in GenCoord layout, with a local root position."""
  robot = env.scene["robot"].data
  return torch.cat(
    (
      robot.root_link_pos_w - env.scene.env_origins,
      robot.root_link_quat_w,
      robot.joint_pos,
      robot.root_link_lin_vel_w,
      robot.root_link_ang_vel_w,
      robot.joint_vel,
    ),
    dim=-1,
  )


def wbc_sparse_body_pose(env, body_names):
  command = env.command_manager.get_term("motion")
  if tuple(body_names) != command.cfg.sparse_body_names:
    raise ValueError("Sparse target body order does not match the motion command")
  return pack_sparse_pose(command.sparse_target_pos, command.sparse_target_quat)


class wbc_sparse_body_error(ManagerTermBase):
  def __init__(self, cfg, env):
    super().__init__(env)
    self.command = env.command_manager.get_term("motion")
    names = tuple(cfg.params["body_names"])
    if names != self.command.cfg.sparse_body_names[1:]:
      raise ValueError("Sparse feedback must follow the non-root target body order")
    self.joint_names = self.command.asset.cfg.joint_names_simulation
    self.width = self.command.future_steps.numel() * len(names) * 9
    self.fk = PelvisForwardKinematics(
      env.sim.mj_model,
      self.command.root_body_name,
      names,
      self.joint_names,
      env.device,
      prefix="robot/",
    )

  def __call__(self, env, **kwargs):
    if not hasattr(env, "observation_manager"):
      # mjlab probes shapes before assigning the observation manager to env.
      return torch.zeros(env.num_envs, self.width, device=self.device)
    history = env.observation_manager.get_term_cfg("policy", "joint_pos_history").func
    if history.history_steps[0] != 0 or list(history.joint_names) != list(
      self.joint_names
    ):
      raise ValueError("Sparse feedback requires current-first, complete joint history")
    pos, quat = self.fk(history.current_measurement())
    return sparse_feedback(
      self.command.sparse_target_pos[:, :, 1:],
      self.command.sparse_target_quat[:, :, 1:],
      pos,
      quat,
    )


def _future_indices(command, future_steps, *, difference=False):
  available = (
    sorted(command.cfg.diff_future_steps)
    if difference
    else sorted(command.cfg.future_steps)
  )
  if future_steps is None:
    return slice(None)
  steps = [future_steps] if isinstance(future_steps, int) else list(future_steps)
  if steps == available:
    return slice(None)
  indices = [available.index(step) for step in steps]
  if getattr(command, "device_index_cache", None) is not None:
    return cached_device_indices(command, indices)
  return torch.tensor(indices, device=command.device)


def _body_indices(names, asset_cfg):
  # SceneEntityCfg has already resolved regexes; preserve motion tensor ordering.
  indices = [
    i
    for i, name in enumerate(names)
    if asset_cfg.body_names is None or name in asset_cfg.body_names
  ]
  if not indices:
    raise ValueError("No configured bodies are present in the motion command")
  return slice(None) if len(indices) == len(names) else indices


def applied_torque(env: ManagerBasedRlEnv) -> torch.Tensor:
  # Legacy Critic channel permutation. Reordering actuator columns also
  # requires migrating the privileged VecNorm and Critic input weights.
  asset = env.scene["robot"]
  indices = [asset.joint_names.index(name) for name in asset.cfg.joint_names_simulation]
  return asset.data.actuator_force[:, cached_device_indices(asset, indices)]


def ref_joint_pos_future(
  env: ManagerBasedRlEnv, future_steps=None, noise_std: float = 0.0
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  steps = _future_indices(command, future_steps)
  joint_pos = command.ref_joint_pos_future_[:, steps].reshape(env.num_envs, -1)
  if noise_std > 0.0:
    joint_pos = random_noise(joint_pos, noise_std)
  return joint_pos


def ref_root_pos_future_b(env: ManagerBasedRlEnv, future_steps=None) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  steps = _future_indices(command, future_steps)
  return command.ref_root_pos_future_b[:, steps].reshape(env.num_envs, -1)


@_rollout_kernel
def _noisy_rotation(rotation, axis, angle):
  axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-06)
  return matrix_from_quat(
    quat_mul(quat_from_angle_axis(angle, axis), quat_from_matrix(rotation))
  )


def ref_root_ori_future_b(
  env: ManagerBasedRlEnv, future_steps=None, noise_std: float = 0.0
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  steps = _future_indices(command, future_steps)
  rotation = command.ref_root_ori_future_b_matrix[:, steps]
  if noise_std > 0.0:
    if (
      not torch.compiler.is_compiling()
      and rotation.is_cuda
      and hasattr(env, "cfg")
      and "observations" in env.cfg.rollout_compile
    ):
      axis = torch.randn_like(rotation[..., 0, :])
      angle = (torch.rand_like(rotation[..., 0, 0]) * 2.0 - 1.0) * noise_std
      rotation = _noisy_rotation(rotation, axis, angle)
    else:
      rotation = matrix_from_quat(
        perturb_quaternion(quat_from_matrix(rotation), noise_std)
      )
  return rotation[:, :, :2, :].reshape(env.num_envs, -1)


def ref_body_pos_future_local(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  future_steps=None,
  noise_std: float = 0.0,
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  indices = cached_device_indices(
    command, _body_indices(command.obs_body_names, asset_cfg)
  )
  steps = _future_indices(command, future_steps)
  position = command.ref_body_pos_future_local[:, steps][:, :, indices]
  if noise_std > 0.0:
    position = add_spherical_noise(position.reshape(env.num_envs, -1, 3), noise_std)
  return position.reshape(env.num_envs, -1)


def body_spatial_error_local(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  future_steps=None,
) -> torch.Tensor:
  """Reference-to-actual spatial correction in each robot-local body frame."""
  command = env.command_manager.get_term("motion")
  bodies = cached_device_indices(
    command, _body_indices(command.tracking_body_names, asset_cfg)
  )
  steps = _future_indices(command, future_steps)
  current = command.obs_current_step_index
  future_position_w = command.ref_body_pos_future_w[:, steps][:, :, bodies]
  future_quaternion_w = command.ref_body_quat_future_w[:, steps][:, :, bodies]
  future_position, future_quaternion = _body_pose_in_anchor_frame(
    command.ref_anchor_pos_future_w[:, current, None, None],
    command.ref_anchor_quat_future_w[:, current, None, None],
    future_position_w,
    future_quaternion_w,
  )
  spatial_position, spatial_rotation = _spatial_motion_from_local_poses(
    future_position,
    matrix_from_quat(future_quaternion),
    command.robot_body_pos_local[:, bodies],
    matrix_from_quat(command.robot_body_quat_local[:, bodies]),
  )
  rotation_6d = spatial_rotation[..., :2, :].flatten(-2)
  return torch.cat([spatial_position, rotation_6d], -1).reshape(env.num_envs, -1)


def diff_body_lin_vel_future(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  future_steps=None,
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  bodies = cached_device_indices(
    command, _body_indices(command.tracking_body_names, asset_cfg)
  )
  steps = _future_indices(command, future_steps, difference=True)
  return command.diff_body_lin_vel_future[:, steps][:, :, bodies].reshape(
    env.num_envs, -1
  )


def diff_body_ang_vel_future(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  future_steps=None,
) -> torch.Tensor:
  command = env.command_manager.get_term("motion")
  bodies = cached_device_indices(
    command, _body_indices(command.tracking_body_names, asset_cfg)
  )
  steps = _future_indices(command, future_steps, difference=True)
  return command.diff_body_ang_vel_future[:, steps][:, :, bodies].reshape(
    env.num_envs, -1
  )
