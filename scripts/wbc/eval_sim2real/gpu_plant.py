"""Batched MuJoCo Warp physics and optional ground reaction forces."""

import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from .sim import contact_groups


@wp.kernel(enable_backward=False)
def _sum_ground_forces(
  nacon: wp.array[int],
  geom: wp.array[wp.vec2i],
  world: wp.array[int],
  groups: wp.array[int],
  wrench: wp.array[wp.spatial_vector],
  result: wp.array2d[float],
):
  i = wp.tid()
  # contact_force does not overwrite the inactive tail of the buffer.
  if i >= nacon[0]:
    return
  pair = geom[i]
  if pair[0] < 0 or pair[1] < 0:
    return
  a, b = groups[pair[0]], groups[pair[1]]
  group = wp.max(a, b)
  if wp.min(a, b) == -1 and group >= 0:
    wp.atomic_add(result, world[i], group, wp.max(0.0, wrench[i][0]))


class Plant:
  def __init__(self, deployment, count, device, trace):
    model = deployment.model
    self.device = device
    self.kp, self.kd, self.limits = (
      torch.as_tensor(x, device=device, dtype=torch.float32)
      for x in (deployment.kp, deployment.kd, deployment.limits)
    )
    # Keep the XML solver options and the armature/friction assigned by make_plant.
    self.wp_model = mjwarp.put_model(model)
    d = self.data = mjwarp.make_data(model, nworld=count, nconmax=256, njmax=512)
    self.qpos = wp.to_torch(d.qpos)
    self.qvel = wp.to_torch(d.qvel)
    self.pos = wp.to_torch(d.xpos)
    self.rot = wp.to_torch(d.xmat).view(count, model.nbody, 3, 3)
    self.qfrc_applied = wp.to_torch(d.qfrc_applied)
    self.nacon = wp.to_torch(d.nacon)
    self.force = None
    if not trace:
      return
    self._groups = wp.array(
      contact_groups(model, deployment.feet).astype(np.int32), device=str(self.device)
    )
    self._contact_ids = wp.array(
      np.arange(d.naconmax, dtype=np.int32), device=str(self.device)
    )
    self._wrench = wp.empty(
      d.naconmax, dtype=wp.spatial_vector, device=str(self.device)
    )
    self.force = torch.zeros((count, 7), dtype=torch.float32, device=device)
    self._wp_force = wp.from_torch(self.force)

  def reset(self, qpos):
    mjwarp.reset_data(self.wp_model, self.data)
    self.qpos.copy_(qpos)
    self.qvel.zero_()
    mjwarp.forward(self.wp_model, self.data)

  def kinematics(self):
    mjwarp.kinematics(self.wp_model, self.data)

  def step(self, target):
    torque = self.kp * (target - self.qpos[:, 7:]) - self.kd * self.qvel[:, 6:]
    self.qfrc_applied[:, 6:].copy_(torque.clamp(-self.limits, self.limits))
    d = self.data
    mjwarp.step(self.wp_model, d)
    if self.force is None:
      return
    self.force.zero_()
    mjwarp.contact_force(self.wp_model, d, self._contact_ids, False, self._wrench)
    wp.launch(
      _sum_ground_forces,
      dim=d.naconmax,
      inputs=[d.nacon, d.contact.geom, d.contact.worldid, self._groups, self._wrench],
      outputs=[self._wp_force],
      device=str(self.device),
    )
    return self.force
