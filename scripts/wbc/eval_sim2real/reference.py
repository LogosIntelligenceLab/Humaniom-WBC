"""Sim2Real G1 observation arithmetic shared by CPU and CUDA playback."""

import numpy as np
import torch


def _yaw(q):
  # The cached FP16 quaternion is not renormalized before projecting the axes.
  w, x, y, z = q.T
  d = 2 * w**2 - 1
  a, b = d + 2 * x**2, 2 * (z * w + y * x)
  use_z = np.sqrt(a * a + b * b) <= 0.1
  sign = np.where(z * x < y * w, 1, -1).astype(q.dtype)
  a = np.where(use_z, sign * 2 * (y * w + x * z), a)
  b = np.where(use_z, sign * 2 * (y * z - x * w), b)
  half = np.arctan2(b, a) / 2
  zero = np.zeros_like(half)
  return np.stack([np.cos(half), zero, zero, np.sin(half)], axis=-1)


def _multiply(a, b):
  # Preserve the order of mixed FP16/FP32 operations in the deployment policy.
  w, x, y, z = (a[..., i] for i in range(4))
  r, i, j, k = (b[..., i] for i in range(4))
  u = (z + x) * (i + j)
  v = (w - y) * (r + k)
  t = (w + y) * (r - k)
  total = u + v + t
  h = (total + (z - x) * (i - j)) * 0.5
  stack = torch.stack if isinstance(a, torch.Tensor) else np.stack
  return stack(
    (
      h - u + (z - y) * (j - k),
      h - total + (x + w) * (i + r),
      h - v + (w - x) * (j + k),
      h - t + (z + y) * (r - i),
    ),
    -1,
  )


def dense_reference(qpos, steps, offsets):
  """Precompute the FP16 local displacement windows and per-clip yaw alignment."""
  q = qpos[:, 3:7].astype(np.float16)
  yaw = _yaw(q)
  first = np.asarray(offsets[:-1])
  inverse = _yaw(q[first].astype(np.float32))
  inverse[:, 1:] *= -1
  offset = _multiply(yaw[first], inverse)
  clip = np.repeat(np.arange(len(first)), np.diff(offsets))
  window = np.arange(len(q))[:, None] + steps
  window = np.clip(window, first[clip, None], np.asarray(offsets)[clip + 1, None] - 1)
  pos = qpos[:, :3].astype(np.float16)
  delta = pos[window]
  delta[..., :2] -= pos[:, None, :2]
  w, z = yaw[:, 0:1], yaw[:, 3:4]
  c, s = w * w - z * z, 2 * w * z
  x, y, height = delta.transpose(2, 0, 1)
  local = np.stack((c * x + s * y, -s * x + c * y, height), axis=-1)
  return local.astype(np.float32), offset


def relative_quat(offset, robot, target):
  aligned = _multiply(offset, robot)
  aligned[..., 1:] *= -1
  return _multiply(aligned[..., None, :], target)


def gravity(q):
  # On reset the measured quaternion still has the norm of the FP16 sample.
  # The scalar term uses the FP32 sensor value. Products with the gravity
  # vector are promoted to double by the deployment NumPy implementation.
  zz = 1 - 2 * q[..., 0] ** 2
  full = q.double() if isinstance(q, torch.Tensor) else q.astype(np.float64)
  w, x, y, z = (full[..., i] for i in range(4))
  return 2 * (y * w - x * z), -2 * (x * w + y * z), zz - 2 * z * z
