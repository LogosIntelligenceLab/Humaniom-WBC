"""Tensor operations shared by real observations and differentiable rollouts."""

import torch


def quat_rotate(quat: torch.Tensor, vec: torch.Tensor):
  """Apply a quaternion rotation to a vector.

  Args:
      quat: The quaternion in (w, x, y, z). Shape is (..., 4).
      vec: The vector in (x, y, z). Shape is (..., 3).

  Returns:
      The rotated vector in (x, y, z). Shape is (..., 3).
  """
  xyz = quat[..., 1:]
  t = xyz.cross(vec, dim=-1) * 2
  return vec + quat[..., 0:1] * t + xyz.cross(t, dim=-1)


def quat_rotate_inverse(quat: torch.Tensor, vec: torch.Tensor):
  """Apply an inverse quaternion rotation to a vector.

  Args:
      quat: The quaternion in (w, x, y, z). Shape is (..., 4).
      vec: The vector in (x, y, z). Shape is (..., 3).

  Returns:
      The rotated vector in (x, y, z). Shape is (..., 3).
  """
  xyz = quat[..., 1:]
  t = xyz.cross(vec, dim=-1) * 2
  return vec - quat[..., 0:1] * t + xyz.cross(t, dim=-1)


def normalize(x: torch.Tensor) -> torch.Tensor:
  return x / x.norm(dim=-1, keepdim=True).clamp(1e-6)


def quat_from_yaw(yaw: torch.Tensor):
  return torch.cat(
    [
      torch.cos(yaw / 2).unsqueeze(-1),
      torch.zeros_like(yaw).unsqueeze(-1),
      torch.zeros_like(yaw).unsqueeze(-1),
      torch.sin(yaw / 2).unsqueeze(-1),
    ],
    dim=-1,
  )


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
  """Multiply two quaternions together.

  Args:
      q1: The first quaternion in (w, x, y, z). Shape is (..., 4).
      q2: The second quaternion in (w, x, y, z). Shape is (..., 4).

  Returns:
      The product of the two quaternions in (w, x, y, z). Shape is (..., 4).

  Raises:
      ValueError: Input shapes of ``q1`` and ``q2`` are not matching.
  """
  q1, q2 = torch.broadcast_tensors(q1, q2)
  # reshape to (N, 4) for multiplication
  shape = q1.shape
  q1 = q1.reshape(-1, 4)
  q2 = q2.reshape(-1, 4)
  # extract components from quaternions
  w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
  w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
  # perform multiplication
  ww = (z1 + x1) * (x2 + y2)
  yy = (w1 - y1) * (w2 + z2)
  zz = (w1 + y1) * (w2 - z2)
  xx = ww + yy + zz
  qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
  w = qq - ww + (z1 - y1) * (y2 - z2)
  x = qq - xx + (x1 + w1) * (x2 + w2)
  y = qq - yy + (w1 - x1) * (y2 + z2)
  z = qq - zz + (z1 + y1) * (w2 - x2)

  return torch.stack([w, x, y, z], dim=-1).view(shape)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
  """Computes the conjugate of a quaternion.

  Args:
      q: The quaternion orientation in (w, x, y, z). Shape is (..., 4).

  Returns:
      The conjugate quaternion in (w, x, y, z). Shape is (..., 4).
  """
  return torch.cat((q[..., 0:1], -q[..., 1:]), dim=-1)


def quat_from_euler_xyz(rpy: torch.Tensor) -> torch.Tensor:
  """Convert rotations given as Euler angles in radians to Quaternions.

  Note:
      The euler angles are assumed in XYZ convention.

  Args:
      roll: Rotation around x-axis (in radians). Shape is (N,).
      pitch: Rotation around y-axis (in radians). Shape is (N,).
      yaw: Rotation around z-axis (in radians). Shape is (N,).

  Returns:
      The quaternion in (w, x, y, z). Shape is (N, 4).
  """
  roll, pitch, yaw = rpy.unbind(-1)
  cy = torch.cos(yaw * 0.5)
  sy = torch.sin(yaw * 0.5)
  cr = torch.cos(roll * 0.5)
  sr = torch.sin(roll * 0.5)
  cp = torch.cos(pitch * 0.5)
  sp = torch.sin(pitch * 0.5)
  # compute quaternion
  qw = cy * cr * cp + sy * sr * sp
  qx = cy * sr * cp - sy * cr * sp
  qy = cy * cr * sp + sy * sr * cp
  qz = sy * cr * cp - cy * sr * sp
  return torch.stack([qw, qx, qy, qz], dim=-1)


def quat_from_angle_axis(angle: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
  """Convert rotations given as angle-axis to quaternions.

  Args:
      angle: Rotation angle in radians. Shape ``(...,)``.
      axis: Unit rotation axis. Shape ``(..., 3)``.

  Returns:
      Quaternion in ``(w, x, y, z)``. Shape ``(..., 4)``.
  """
  theta = (angle / 2).unsqueeze(-1)
  xyz = normalize(axis) * theta.sin()
  w = theta.cos()
  return normalize(torch.cat([w, xyz], dim=-1))


def quat_angle_magnitude(quat: torch.Tensor, eps: float = 1.0e-9) -> torch.Tensor:
  """Compute the rotation angle represented by a quaternion.

  Args:
      quat: The quaternion orientation in (w, x, y, z). Shape is (..., 4).
      eps: Clamp for the scalar part to avoid undefined gradients near zero.

  Returns:
      Rotation angle in radians. Shape is (...,).
  """
  xyz_norm = torch.linalg.norm(quat[..., 1:], dim=-1)
  return 2.0 * torch.atan2(xyz_norm, quat[..., 0].abs().clamp_min(eps))


def matrix_from_quat(quaternions: torch.Tensor) -> torch.Tensor:
  """Convert rotations given as quaternions to rotation matrices.

  Args:
      quaternions: The quaternion orientation in (w, x, y, z). Shape is (..., 4).

  Returns:
      Rotation matrices. The shape is (..., 3, 3).

  Reference:
      https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py#L41-L70
  """
  r, i, j, k = torch.unbind(quaternions, -1)
  # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
  two_s = 2.0 / (quaternions * quaternions).sum(-1)

  o = torch.stack(
    (
      1 - two_s * (j * j + k * k),
      two_s * (i * j - k * r),
      two_s * (i * k + j * r),
      two_s * (i * j + k * r),
      1 - two_s * (i * i + k * k),
      two_s * (j * k - i * r),
      two_s * (i * k - j * r),
      two_s * (j * k + i * r),
      1 - two_s * (i * i + j * j),
    ),
    -1,
  )
  return o.reshape(quaternions.shape[:-1] + (3, 3))


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
  # Avoid sqrt's infinite derivative at zero, even in unselected quat branches.
  positive = x > 0.0
  return torch.where(positive, torch.where(positive, x, 1.0).sqrt(), 0.0)


def quat_from_matrix(matrix: torch.Tensor) -> torch.Tensor:
  """Convert rotation matrices to quaternions ``(w, x, y, z)``."""
  if matrix.size(-1) != 3 or matrix.size(-2) != 3:
    raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

  batch_dim = matrix.shape[:-2]
  m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
    matrix.reshape(batch_dim + (9,)), dim=-1
  )

  q_abs = _sqrt_positive_part(
    torch.stack(
      [
        1.0 + m00 + m11 + m22,
        1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22,
        1.0 - m00 - m11 + m22,
      ],
      dim=-1,
    )
  )
  quat_by_rijk = torch.stack(
    [
      torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
      torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
      torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
      torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
    ],
    dim=-2,
  )
  flr = q_abs.new_full((), 0.1)
  quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
  # Boolean indexing calls nonzero() to determine a dynamic output length,
  # synchronizing GPU observations with the host on every policy frame.
  best = q_abs.argmax(dim=-1)
  selected = torch.gather(
    quat_candidates,
    dim=-2,
    index=best[..., None, None].expand(batch_dim + (1, 4)),
  )
  return selected.squeeze(-2)


def sample_uniform(size, low: float, high: float, device: torch.device = "cpu"):
  return torch.rand(size, device=device) * (high - low) + low


def twist_yaw_quat(q: torch.Tensor) -> torch.Tensor:
  """World-Z twist stays defined when the pelvis faces straight up or down.

  At an inverted pelvis the twist is indeterminate. Use the horizontal
  orientation of its X axis there, and keep both gradient branches finite.
  """
  w, x, y, z = q.unbind(-1)
  inverted = w.square() + z.square() < 1e-4
  a = torch.where(inverted, x, w)
  b = torch.where(inverted, y, z)
  scale = (a.square() + b.square()).clamp_min(1e-8).rsqrt()
  zero = torch.zeros_like(a)
  return torch.stack((a * scale, zero, zero, b * scale), dim=-1)
