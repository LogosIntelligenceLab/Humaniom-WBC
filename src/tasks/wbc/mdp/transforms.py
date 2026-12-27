import torch

from src.tasks.wbc.utils.math import (
  matrix_from_quat,
  quat_angle_magnitude,
  quat_conjugate,
  quat_from_yaw,
  quat_mul,
  quat_rotate,
  quat_rotate_inverse,
  twist_yaw_quat,
)
from src.tasks.wbc.utils.math import (
  quat_from_euler_xyz as _quat_from_euler_xyz,
)
from src.tasks.wbc.utils.math import (
  sample_uniform as _sample_uniform,
)


def projected_yaw_quat(quat: torch.Tensor) -> torch.Tensor:
  """Preserve the Sim2Real G1 dense input convention for existing clients."""
  x_axis = torch.zeros_like(quat[..., :3])
  z_axis = torch.zeros_like(x_axis)
  x_axis[..., 0] = z_axis[..., 2] = 1.0
  x = quat_rotate(quat, x_axis)
  forward = x[..., :2]
  vertical = quat_rotate(quat, z_axis)[..., :2]
  fallback = torch.where(x[..., 2:3] < 0, vertical, -vertical)
  xy = torch.where(forward.norm(dim=-1, keepdim=True) > 0.1, forward, fallback)
  return quat_from_yaw(torch.atan2(xy[..., 1], xy[..., 0]))


def sample_uniform(low, high, size, device):
  return _sample_uniform(size=size, low=low, high=high, device=device)


def quat_from_euler_xyz(roll, pitch, yaw):
  return _quat_from_euler_xyz(torch.stack([roll, pitch, yaw], dim=-1))


def _body_pose_in_anchor_frame(
  anchor_pos_w: torch.Tensor,
  anchor_quat_w: torch.Tensor,
  body_pos_w: torch.Tensor,
  body_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  anchor_pos_w_z0 = anchor_pos_w.clone()
  anchor_pos_w_z0[..., 2] = 0.0
  anchor_yaw_quat_w = twist_yaw_quat(anchor_quat_w)
  return (
    quat_rotate_inverse(anchor_yaw_quat_w, body_pos_w - anchor_pos_w_z0),
    quat_mul(quat_conjugate(anchor_yaw_quat_w).expand_as(body_quat_w), body_quat_w),
  )


def _spatial_motion_from_local_poses(
  future_position: torch.Tensor,
  future_rotation: torch.Tensor,
  current_position: torch.Tensor,
  current_rotation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return ``T(future) @ inv(T(current))`` for local body poses."""
  # These are fixed 3x3 products, not dense layers. Express them as
  # pointwise operations so Inductor can fuse them into the pose features.
  a, b, c = future_rotation.unbind(dim=-1)
  x, y, z = current_rotation.unbind(dim=-1)
  spatial_rotation = (
    a[..., None] * x[:, None, :, None, :]
    + b[..., None] * y[:, None, :, None, :]
    + c[..., None] * z[:, None, :, None, :]
  )
  spatial_position = future_position - (
    spatial_rotation * current_position[:, None, :, None, :]
  ).sum(dim=-1)
  return spatial_position, spatial_rotation


def _compute_current_tracking_state(
  ref_anchor_pos_w: torch.Tensor,
  ref_anchor_quat_w: torch.Tensor,
  robot_anchor_pos_w: torch.Tensor,
  robot_anchor_quat_w: torch.Tensor,
  ref_body_pos_w: torch.Tensor,
  ref_body_quat_w: torch.Tensor,
  robot_body_link_pos_w: torch.Tensor,
  robot_body_link_quat_w: torch.Tensor,
):
  ref_body_pos_local, ref_body_quat_local = _body_pose_in_anchor_frame(
    ref_anchor_pos_w[:, None],
    ref_anchor_quat_w[:, None],
    ref_body_pos_w,
    ref_body_quat_w,
  )
  robot_body_pos_local, robot_body_quat_local = _body_pose_in_anchor_frame(
    robot_anchor_pos_w[:, None],
    robot_anchor_quat_w[:, None],
    robot_body_link_pos_w,
    robot_body_link_quat_w,
  )
  return (
    ref_body_pos_local,
    ref_body_quat_local,
    robot_body_pos_local,
    robot_body_quat_local,
  )


def _compute_tracking_errors(
  ref_body_quat_w: torch.Tensor,
  ref_body_lin_vel_w: torch.Tensor,
  ref_body_ang_vel_w: torch.Tensor,
  ref_body_pos_local: torch.Tensor,
  ref_body_quat_local: torch.Tensor,
  robot_body_link_quat_w: torch.Tensor,
  robot_body_lin_vel_w: torch.Tensor,
  robot_body_ang_vel_w: torch.Tensor,
  robot_body_pos_local: torch.Tensor,
  robot_body_quat_local: torch.Tensor,
  ref_joint_pos: torch.Tensor,
  ref_joint_vel: torch.Tensor,
  robot_joint_pos: torch.Tensor,
  robot_joint_vel: torch.Tensor,
):
  body_pos_error_local = (ref_body_pos_local - robot_body_pos_local).norm(dim=-1)

  body_quat_diff = quat_mul(
    quat_conjugate(ref_body_quat_w),
    robot_body_link_quat_w,
  )
  body_ori_error = quat_angle_magnitude(body_quat_diff)

  body_quat_local_diff = quat_mul(
    quat_conjugate(ref_body_quat_local),
    robot_body_quat_local,
  )
  body_ori_error_local = quat_angle_magnitude(body_quat_local_diff)

  body_lin_vel_error = (ref_body_lin_vel_w - robot_body_lin_vel_w).norm(dim=-1)
  body_ang_vel_error = (ref_body_ang_vel_w - robot_body_ang_vel_w).norm(dim=-1)

  joint_pos_error = (ref_joint_pos - robot_joint_pos).abs()
  joint_vel_error = (ref_joint_vel - robot_joint_vel).abs()

  return (
    body_pos_error_local,
    body_ori_error,
    body_ori_error_local,
    body_lin_vel_error,
    body_ang_vel_error,
    joint_pos_error,
    joint_vel_error,
  )


def _compute_root_diff_obs(
  robot_root_pos_w: torch.Tensor,
  robot_root_quat_w: torch.Tensor,
  ref_root_pos_future_w: torch.Tensor,
  ref_root_quat_future_w: torch.Tensor,
):
  robot_root_pos_w_expand = robot_root_pos_w[:, None, :]
  robot_root_quat_w_expand = robot_root_quat_w[:, None, :]
  robot_root_quat_w_expand_inv = quat_conjugate(robot_root_quat_w_expand)
  ref_root_pos_future_b = quat_rotate_inverse(
    robot_root_quat_w_expand,
    ref_root_pos_future_w - robot_root_pos_w_expand,
  )
  ref_root_quat_future_b = quat_mul(
    robot_root_quat_w_expand_inv.expand_as(ref_root_quat_future_w),
    ref_root_quat_future_w,
  )
  ref_root_mat_future_b = matrix_from_quat(ref_root_quat_future_b)
  return ref_root_pos_future_b, ref_root_mat_future_b


def _compute_motion_local_obs(
  ref_anchor_pos_w: torch.Tensor,
  ref_anchor_quat_w: torch.Tensor,
  ref_body_pos_future_w: torch.Tensor,
  use_twist: bool,
):
  heading = twist_yaw_quat if use_twist else projected_yaw_quat
  origin = ref_anchor_pos_w.clone()
  origin[:, 2] = 0
  return quat_rotate_inverse(
    heading(ref_anchor_quat_w)[:, None, None],
    ref_body_pos_future_w - origin[:, None, None],
  )


def _rollout_kernel(function):
  """Delay Inductor initialization until the training cache is configured."""
  compiled = None

  def evaluate(first, *args):
    nonlocal compiled
    if not first.is_cuda:
      return function(first, *args)
    if compiled is None:
      compiled = torch.compile(function, mode="max-autotune-no-cudagraphs")
    return compiled(first, *args)

  return evaluate


_compiled_root_diff_obs = _rollout_kernel(_compute_root_diff_obs)
_compiled_motion_local_obs = _rollout_kernel(_compute_motion_local_obs)
_compiled_current_tracking_state = _rollout_kernel(_compute_current_tracking_state)
_compiled_tracking_errors = _rollout_kernel(_compute_tracking_errors)
