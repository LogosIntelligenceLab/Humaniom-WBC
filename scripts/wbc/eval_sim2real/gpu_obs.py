"""Batched Dense and Sparse observations with per-motion reference bounds."""

import torch

from src.tasks.wbc.utils.math import matrix_from_quat, twist_yaw_quat

from .observations import ObservationLayout
from .reference import dense_reference, gravity, relative_quat


def heading(rot):
  """Yaw frame of each pelvis, including the near-vertical x-axis fallback."""
  x = rot[:, :2, 0]
  z = rot[:, :2, 2]
  fallback = torch.where(rot[:, 2:3, 0] < 0, z, -z)
  xy = torch.where(x.norm(dim=-1, keepdim=True) <= 0.1, fallback, x)
  c, s = (xy / xy.norm(dim=-1, keepdim=True).clamp_min(1e-12)).unbind(-1)
  zero, one = torch.zeros_like(c), torch.ones_like(c)
  return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(-1, 3, 3)


class Observations:
  def __init__(self, model, cfg, ref, offsets):
    count, device = len(offsets) - 1, ref.device
    layout = ObservationLayout(model, cfg)

    def indices(values):
      return torch.as_tensor(values, device=device, dtype=torch.long)

    self.g1 = layout.g1
    self.yaw = (
      matrix_from_quat(twist_yaw_quat(ref[:, 3:7].float()))
      if layout.use_twist
      else None
    )
    if self.g1 and "sparse_command" not in layout.targets:
      # Cache static windows once, outside the captured per-tick GPU graph.
      local, offset = dense_reference(ref[:, :7].cpu().numpy(), layout.steps, offsets)
      self.local = torch.as_tensor(local, device=device)
      self.offset = torch.as_tensor(offset, device=device)
    self.root = layout.root
    self.targets = {k: indices(ids) for k, ids in layout.targets.items()}
    self.joints = indices(layout.joints)
    self.steps = indices(layout.steps)
    self.action = torch.zeros(count, len(cfg["policy_joint_names"]), device=device)
    # One packed ring of past readings. Gather terms in the checkpoint's order.
    dims = {
      "root_ang_vel_history": 3,
      "projected_gravity_history": 3,
      "joint_pos_history": len(self.joints),
      "joint_vel_history": len(self.joints),
      "prev_actions": self.action.shape[1],
    }
    width = sum(dims.values())
    offsets = {}
    start = 0
    for name, dim in dims.items():
      offsets[name] = range(start, start + dim)
      start += dim
    gather = []
    for name, steps in layout.history.items():
      gather.extend(t * width + j for t in steps for j in offsets[name])
    self.hist_idx = indices(gather)
    self.history = torch.zeros(count, max(gather) // width + 1, width, device=device)

  def compute(
    self, qpos, qvel, pos, rot, ref_qpos, ref_pos, ref_rot, frame, first, last
  ):
    root = self.root
    quat = qpos[:, 3:7]
    pelvis = matrix_from_quat(quat) if self.g1 else rot[:, root]
    down = torch.stack(gravity(quat), -1).float() if self.g1 else -pelvis[:, 2]
    current = torch.cat(
      (
        qvel[:, 3:6],
        down,
        qpos[:, 7:].index_select(1, self.joints),
        qvel[:, 6:].index_select(1, self.joints),
        self.action,
      ),
      dim=-1,
    )
    shifted = torch.cat((current[:, None], self.history[:, :-1]), dim=1)
    initial = (frame == first + 1)[:, None, None]
    self.history.copy_(torch.where(initial, current[:, None], shifted))
    policy = self.history.flatten(1).index_select(1, self.hist_idx)

    window = (
      (frame[:, None] + self.steps).maximum(first[:, None]).minimum(last[:, None])
    )
    inv = pelvis.transpose(-1, -2)
    obs = {"policy": policy}
    if "sparse_command" not in self.targets:
      if self.g1:
        local = self.local[frame]
        target = ref_qpos[window, 3:7].half()
        orientation = matrix_from_quat(relative_quat(self.offset, quat, target))
      else:
        delta = ref_pos[window, root]
        delta[..., :2] -= ref_pos[frame, root][:, None, :2]
        local = delta @ (
          self.yaw[frame] if self.yaw is not None else heading(ref_rot[frame, root])
        )
        orientation = inv[:, None] @ ref_rot[window, root]
      joint = ref_qpos[window, 7:].index_select(2, self.joints)
      obs["command"] = torch.cat(
        (
          local.flatten(1),
          orientation[..., :2, :].flatten(1),
          joint.flatten(1),
        ),
        dim=-1,
      )

    origin = ref_pos[frame - 1, root]
    for name, ids in self.targets.items():
      targets = ref_pos[window[..., None], ids]
      base = qpos[:, :3]
      targets += (base - origin)[:, None, None]
      actual = pos[:, ids] if name == "feedback" else base[:, None]
      xyz = (targets - actual[:, None]) @ pelvis[:, None]
      rotation = inv[:, None, None] @ ref_rot[window[..., None], ids]
      if name == "feedback":
        fk = inv[:, None] @ rot[:, ids]
        rotation = rotation @ fk[:, None].transpose(-1, -2)
      obs[name] = torch.cat((xyz, rotation[..., :2, :].flatten(-2)), dim=-1).flatten(1)
    return obs
