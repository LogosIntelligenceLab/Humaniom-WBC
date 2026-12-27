"""Policy inputs at 50 Hz, using the deployed joint and body orders."""

import mujoco
import numpy as np
import torch

from src.tasks.wbc.utils.math import matrix_from_quat, twist_yaw_quat

from .gpu_ref import reference_poses
from .reference import dense_reference, gravity, relative_quat


def _matrix(q):
  """Quaternion rotation retaining the input precision."""
  w, x, y, z = np.moveaxis(q, -1, 0)
  scale = 2 / np.sum(q * q, axis=-1)
  return np.stack(
    (
      1 - scale * (y * y + z * z),
      scale * (x * y - z * w),
      scale * (x * z + y * w),
      scale * (x * y + z * w),
      1 - scale * (x * x + z * z),
      scale * (y * z - x * w),
      scale * (x * z - y * w),
      scale * (y * z + x * w),
      1 - scale * (x * x + y * y),
    ),
    axis=-1,
  ).reshape(*q.shape[:-1], 3, 3)


def heading(rotation):
  """Project the pelvis x-axis onto the ground, falling back to the z-axis."""
  x = rotation[:2, 0]
  if np.linalg.norm(x) <= 0.1:
    x = rotation[:2, 2] * (1 if rotation[2, 0] < 0 else -1)
  c, s = x / np.linalg.norm(x)
  return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class ObservationLayout:
  def __init__(self, model, cfg):
    self.g1 = cfg.get("robot", "g1") == "g1"
    self.use_twist = cfg["motion"].get("heading") == "twist"
    self.root = model.body(cfg["motion"]["root_body_name"]).id
    self.joints = [model.joint(n).id - 1 for n in cfg["joint_names_simulation"]]
    self.steps = np.asarray(cfg["motion"]["future_steps"])
    self.history = {}
    self.targets = {}
    for group, terms in cfg["observation"].items():
      if group == "policy":
        for name, item in terms.items():
          self.history[name] = (
            list(range(item["steps"]))
            if name == "prev_actions"
            else item["history_steps"]
          )
      elif group in ("feedback", "sparse_command"):
        (item,) = terms.values()
        if item["reference_mode"] != "relocate" or item["body_order"] != "given":
          raise ValueError(f"Unsupported reference ordering in {group}")
        self.targets[group] = [model.body(n).id for n in item["body_names"]]
      elif group == "command":
        if list(terms) != [
          "ref_root_pos_future_local",
          "ref_root_ori_future_b",
          "ref_joint_pos_future",
        ]:
          raise ValueError("Unexpected dense command order")
      else:
        raise ValueError(f"Unsupported observation group {group}")


class Observations(ObservationLayout):
  """A single rollout and its clipped reference windows."""

  def __init__(self, model, cfg, qpos):
    super().__init__(model, cfg)
    self.action = np.zeros(len(cfg["policy_joint_names"]))
    self.buffers = {}
    if self.g1:
      poses = reference_poses(model, torch.as_tensor(qpos, dtype=torch.float32), "g1")
      self.qpos, self.pos, self.rot, self.vertical = (t.numpy() for t in poses)
      self.measured = mujoco.MjData(model)
      self.model = model
      if "sparse_command" not in self.targets:
        self.local, self.offset = dense_reference(self.qpos, self.steps, [0, len(qpos)])
      return
    self.qpos = qpos
    if self.use_twist:
      self.yaw = matrix_from_quat(twist_yaw_quat(torch.as_tensor(qpos[:, 3:7]))).numpy()
    self.pos = np.empty((len(qpos), model.nbody, 3))
    self.rot = np.empty((len(qpos), model.nbody, 3, 3))
    data = mujoco.MjData(model)
    for i, frame in enumerate(qpos):
      data.qpos[:] = frame
      mujoco.mj_kinematics(model, data)
      self.pos[i] = data.xpos
      self.rot[i] = data.xmat.reshape(-1, 3, 3)

    self.vertical = self.rot[:, self.root, 2, 2]

  def compute(self, data, frame):
    root = self.root
    rot = data.xmat.reshape(-1, 3, 3)
    if self.g1:
      # The deployment state processor exposes float32 measurements to feedback FK.
      reading = data.qpos.astype(np.float32)
      self.measured.qpos[:] = reading
      mujoco.mj_kinematics(self.model, self.measured)
      quat = reading[3:7]
      pelvis = _matrix(quat)
    else:
      reading = data.qpos
      pelvis = rot[root]
    state = {
      "root_ang_vel_history": data.qvel[3:6],
      "projected_gravity_history": np.asarray(gravity(quat)) if self.g1 else -pelvis[2],
      "joint_pos_history": data.qpos[7:][self.joints],
      "joint_vel_history": data.qvel[6:][self.joints],
      "prev_actions": self.action,
    }
    parts = []
    for name, steps in self.history.items():
      value = state[name]
      if name not in self.buffers:
        self.buffers[name] = np.tile(value, (max(steps) + 1, 1))
      history = self.buffers[name]
      history[1:] = history[:-1]
      history[0] = value
      parts.append(history[steps].ravel())
    obs = {"policy": np.concatenate(parts)}

    window = np.clip(frame + self.steps, 0, len(self.qpos) - 1)
    if "sparse_command" not in self.targets:
      # Dense retains absolute reference height. Only XY uses the current origin.
      if self.g1:
        local = self.local[frame]
        target = self.qpos[window, 3:7].astype(np.float16)
        angle = _matrix(relative_quat(self.offset[0], quat, target))
      else:
        delta = self.pos[window, root].copy()
        delta[:, :2] -= self.pos[frame, root, :2]
        local = delta @ (
          self.yaw[frame] if self.use_twist else heading(self.rot[frame, root])
        )
        angle = pelvis.T @ self.rot[window, root]
      obs["command"] = np.concatenate(
        (
          local.ravel(),
          angle[:, :2].ravel(),
          self.qpos[window, 7:][:, self.joints].ravel(),
        )
      )

    # Both policies use the previous reference pelvis for four-point feedback.
    origin = self.pos[max(frame - 1, 0), root]
    current = self.measured if self.g1 else data
    base = reading[:3]
    for group, ids in self.targets.items():
      target = self.pos[window[:, None], ids] + (base - origin)
      angle = pelvis.T @ self.rot[window[:, None], ids]
      if group == "feedback":
        delta = target - current.xpos[ids]
        measured = _matrix(current.xquat[ids]) if self.g1 else rot[ids]
        angle = angle @ (pelvis.T @ measured).swapaxes(-1, -2)
      else:
        delta = target - base
      pos = np.einsum("ij,tbj->tbi", pelvis.T, delta)
      rotation = angle[..., :2, :].reshape(*pos.shape[:-1], 6)
      obs[group] = np.concatenate((pos, rotation), axis=-1).ravel()
    return {key: value.astype(np.float32) for key, value in obs.items()}
