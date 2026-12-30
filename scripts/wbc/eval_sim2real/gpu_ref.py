"""Batched forward kinematics for the humanoid reference trajectories."""

import torch

from src.tasks.wbc.utils.math import matrix_from_quat, quat_from_matrix


def _rotation(q):
  """Convert MuJoCo's scalar-first, free-joint quaternion to a world rotation."""
  norm = q.norm(dim=-1, keepdim=True)
  w, x, y, z = (q / norm.clamp_min(1e-15)).unbind(-1)
  return torch.stack(
    (
      1 - 2 * (y * y + z * z),
      2 * (x * y - w * z),
      2 * (x * z + w * y),
      2 * (x * y + w * z),
      1 - 2 * (x * x + z * z),
      2 * (y * z - w * x),
      2 * (x * z - w * y),
      2 * (y * z + w * x),
      1 - 2 * (x * x + y * y),
    ),
    dim=-1,
  ).reshape(-1, 3, 3)


@torch.no_grad()
def kinematics(model, qpos, *, sim2real=False):
  """Return CUDA world poses in model body order, including the world frame."""
  if qpos.ndim != 2 or qpos.shape[1] != model.nq:
    raise ValueError(f"Expected qpos with shape [N, {model.nq}]")
  if (
    model.body_jntadr[1] != 0
    or model.jnt_type[0] != 0
    or (model.body_jntnum > 1).any()
    or (model.jnt_type[1:] != 3).any()
    or model.jnt_pos.any()
  ):
    raise ValueError("Expected one free base and hinge joints at local origins")

  def constant(value):
    return torch.as_tensor(value, device=qpos.device, dtype=torch.float64)

  # Compose body rest rotations with Rodrigues' formula. Body offsets are
  # expressed in the parent frame, before the child's hinge rotation.
  rest = _rotation(constant(model.body_quat))
  offset = constant(model.body_pos)
  ref = constant(model.qpos0)
  x, y, z = constant(model.jnt_axis).unbind(-1)
  zero = torch.zeros_like(x)
  skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).view(-1, 3, 3)
  hinges = rest[model.jnt_bodyid.tolist()] @ skew
  squares = hinges @ skew
  links = []
  for i in range(2, model.nbody):
    j = int(model.body_jntadr[i])
    links.append(
      (i, int(model.body_parentid[i]), j, int(model.jnt_qposadr[j]) if j >= 0 else -1)
    )

  pos = torch.empty(
    (len(qpos), model.nbody, 3), device=qpos.device, dtype=torch.float32
  )
  rot = pos.new_empty((*pos.shape, 3))
  # Double intermediates avoid accumulating round-off down the kinematic chain
  # and keep this independent of process-wide TF32 settings.
  for begin in range(0, len(qpos), 65536):
    q = qpos[begin : begin + 65536].double()
    points = [offset[0].expand(len(q), -1), q[:, :3]]
    matrices = [rest[0].expand(len(q), -1, -1), _rotation(q[:, 3:7])]
    for body, parent, joint, column in links:
      base = matrices[parent]
      points.append(points[parent] + base @ offset[body])
      local = rest[body]
      if joint >= 0:
        angle = (q[:, column] - ref[column])[:, None, None]
        local = local + angle.sin() * hinges[joint] + (1 - angle.cos()) * squares[joint]
      matrices.append(base @ local)
    pos[begin : begin + len(q)] = torch.stack(points, dim=1)
    rotations = torch.stack(matrices, dim=1)
    if sim2real:
      # Sim2Real caches world quaternions, not rotation matrix entries.
      quat = quat_from_matrix(rotations).float().half()
      rotations = matrix_from_quat(quat).float()
    rot[begin : begin + len(q)] = rotations
  if sim2real:
    pos = pos.half().float()
  return pos, rot


def reference_poses(model, qpos, robot):
  """Quantize G1 reference fields independently, after forward kinematics."""
  g1 = robot == "g1"
  pos, rot = kinematics(model, qpos, sim2real=g1)
  if not g1:
    return qpos, pos, rot, rot[:, 1, 2, 2]
  qpos = qpos.clone()
  qpos[:, 3:7] = torch.nn.functional.normalize(qpos[:, 3:7].double(), dim=1).float()
  qpos = qpos.half().float()
  # The upstream termination test projects gravity with the cached raw quaternion.
  vertical = 2 * (qpos[:, 3].square() + qpos[:, 6].square()) - 1
  return qpos, pos, rot, vertical
