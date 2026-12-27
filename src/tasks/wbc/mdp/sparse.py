"""Sparse reference geometry shared by the training and deployment observations."""

import mujoco
import torch

from src.tasks.wbc.utils.math import (
  matrix_from_quat,
  quat_conjugate,
  quat_mul,
  quat_rotate,
  quat_rotate_inverse,
)


def sparse_targets(root_quat, reference_origin, positions, orientations):
  """Express the reference window in actual pelvis axes, anchored at reference t."""
  root = root_quat[:, None, None]
  # MotionDecode can retain its reference archive in FP16.
  offset = positions.to(root.dtype) - reference_origin[:, None, None].to(root.dtype)
  orientations = orientations.to(root.dtype)
  return (
    quat_rotate_inverse(root.expand_as(orientations), offset),
    quat_mul(quat_conjugate(root), orientations),
  )


def pack_sparse_pose(position, quat):
  rotation = matrix_from_quat(quat)[..., :2, :].flatten(-2)
  return torch.cat((position, rotation), dim=-1).flatten(1)


def sparse_feedback(target_pos, target_quat, measured_pos, measured_quat):
  return pack_sparse_pose(
    target_pos - measured_pos[:, None],
    quat_mul(target_quat, quat_conjugate(measured_quat[:, None])),
  )


class PelvisForwardKinematics:
  """Batched FK of the selected MuJoCo hinge chains with the pelvis at identity."""

  def __init__(self, model, root_name, body_names, joint_names, device, *, prefix=""):
    root = model.body(prefix + root_name).id
    targets = [model.body(prefix + name).id for name in body_names]
    parents = {root: root}
    for body in targets:
      while body not in parents:
        if body == 0:
          raise ValueError(f"FK target must be below {root_name}")
        parents[body] = int(model.body_parentid[body])
        body = parents[body]

    def tensor(values, dtype=torch.float32):
      return torch.as_tensor(values, dtype=dtype, device=device)

    # Compose adjacent path segments in parallel until each reaches the root.
    jumps = []
    while any(p != root for p in parents.values()):
      jumps.append(parents)
      parents = {b: parents[p] for b, p in parents.items()}
    self.pairs = []
    bodies = targets
    for jump in reversed(jumps):
      left = [jump[b] for b in bodies]
      needed = sorted(set(left + bodies))
      self.pairs.append(
        (
          tensor([needed.index(b) for b in left], torch.long),
          tensor([needed.index(b) for b in bodies], torch.long),
        )
      )
      bodies = needed
    self.pairs.reverse()

    columns, scales, rest, axes, anchors = [], [], [], [], []
    for body in bodies:
      joint = model.body_jntadr[body]
      if body == root or model.body_jntnum[body] == 0:
        columns.append(0)
        scales.append(0.0)
        rest.append(0.0)
        axes.append([0.0] * 3)
        anchors.append([0.0] * 3)
        continue
      if (
        model.body_jntnum[body] != 1
        or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE
      ):
        raise ValueError("Pelvis FK supports one hinge per body")
      columns.append(joint_names.index(model.joint(joint).name.removeprefix(prefix)))
      scales.append(0.5)
      rest.append(model.qpos0[model.jnt_qposadr[joint]])
      axes.append(model.jnt_axis[joint].tolist())
      anchors.append(model.jnt_pos[joint].tolist())
    self.columns = tensor(columns, torch.long)
    self.scale, self.rest = tensor(scales), tensor(rest)
    self.pos = tensor(model.body_pos[bodies])
    self.quat = tensor(model.body_quat[bodies])
    if root in bodies:
      self.pos[bodies.index(root)] = 0
      self.quat[bodies.index(root)] = tensor([1, 0, 0, 0])
    # q_fixed * q_hinge = q_fixed * cos(half) + q_axis * sin(half).
    self.turn = quat_mul(self.quat, torch.nn.functional.pad(tensor(axes), (1, 0)))
    self.anchor = tensor(anchors) if any(any(v) for v in anchors) else None
    if self.anchor is not None:
      self.pos = self.pos + quat_rotate(self.quat, self.anchor)

  def __call__(self, joints):
    half = ((joints.index_select(1, self.columns) - self.rest) * self.scale)[..., None]
    quat = half.cos() * self.quat + half.sin() * self.turn
    pos = self.pos.expand(len(joints), -1, -1)
    if self.anchor is not None:
      pos = pos - quat_rotate(quat, self.anchor.expand_as(pos))
    for left, right in self.pairs:
      parent = quat.index_select(1, left)
      pos = pos.index_select(1, left) + quat_rotate(parent, pos.index_select(1, right))
      quat = quat_mul(parent, quat.index_select(1, right))
    return pos, quat


def relocated_targets(root_quat, origin, positions, orientations, pos_noise, ori_noise):
  """Apply one rigid perturbation per target frame, shared with FK feedback."""
  from src.tasks.wbc.utils.math import quat_from_matrix

  from .observations import add_spherical_noise, perturb_quaternion

  # The reference always orders the pelvis first. Noise acts about that point,
  # whereas the relocation origin itself remains noise-free.
  root = positions[:, :, 0]
  rotation = orientations[:, :, 0]
  noisy = add_spherical_noise(root, pos_noise)
  delta = matrix_from_quat(perturb_quaternion(rotation, ori_noise)) @ matrix_from_quat(
    rotation
  ).transpose(-1, -2)
  delta = delta[:, :, None]
  target = noisy[:, :, None] + (
    delta @ (positions - root[:, :, None]).unsqueeze(-1)
  ).squeeze(-1)
  quat = quat_from_matrix(delta @ matrix_from_quat(orientations))
  return sparse_targets(root_quat, origin, target, quat)
