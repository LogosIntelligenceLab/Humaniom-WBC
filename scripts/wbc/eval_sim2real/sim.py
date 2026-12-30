"""Humanoid deployment plant, 50 Hz commands and 200 Hz torque control."""

import re
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from src.assets.robots import DEFAULT_ROBOT, ROBOTS

from .observations import Observations, heading

DECIMATION = 4
DT = 0.005

# EGalahad/sim2real@0ea97bb, G1 joint_effort_limit (N·m), independent of training.
G1_EFFORT_LIMITS = {
  ".*_hip_(pitch|roll|yaw)_joint|waist_yaw_joint": 88.0,
  ".*_knee_joint": 139.0,
  "(.*_ankle|waist)_(pitch|roll)_joint": 50.0,
  ".*_(shoulder_(pitch|roll|yaw)|elbow|wrist_roll)_joint": 25.0,
  ".*_wrist_(pitch|yaw)_joint": 5.0,
}


def pelvis_failed(height_error, vertical_error):
  """MotionDecode evaluation only. Training uses a stricter height limit."""
  return (abs(height_error) > 0.30) | (abs(vertical_error) > 0.8)


def resolve(mapping, names):
  values = []
  for name in names:
    matches = [v for pattern, v in mapping.items() if re.fullmatch(pattern, name)]
    if len(matches) != 1:
      raise ValueError(f"Expected one assignment for {name}, got {matches}")
    values.append(matches[0])
  return values


def make_plant(robot=DEFAULT_ROBOT):
  asset = ROBOTS[robot]().config
  spec = asset.spec_fn()
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
  joints = [joint.name for joint in spec.joints[1:]]
  actuators = resolve(
    {expr: a for a in asset.articulation.actuators for expr in a.target_names_expr},
    joints,
  )
  # MuJoCo derives the reference inertia and constraint weights at compile time.
  for name, actuator in zip(joints, actuators, strict=True):
    joint = spec.joint(name)
    joint.armature = actuator.armature
    joint.frictionloss = actuator.frictionloss or 0.0
  spec.option.timestep = DT
  model = spec.compile()
  limits = (
    resolve(G1_EFFORT_LIMITS, joints)
    if robot == "g1"
    else [a.effort_limit for a in actuators]
  )
  return model, joints, np.asarray(limits)


def contact_groups(model, feet):
  """Trace ground forces for both feet, shins, hands, then all other links."""
  groups = np.full(model.ngeom, 6, dtype=int)
  for i, body in enumerate(model.geom_bodyid):
    if not body:
      groups[i] = -1
      continue
    name = model.geom(i).name
    for j, side in enumerate(("left", "right")):
      if name in (side + "_shin_collision", side + "_knee_collision"):
        groups[i] = j + 2
      elif name in (
        side + "_wrist_collision",
        side + "_wrist_yaw_collision",
        side + "_hand_collision",
      ):
        groups[i] = j + 4
      elif model.body_weldid[body] == feet[j]:
        groups[i] = j
  return groups


def forces(model, data, groups):
  result = np.zeros(7)
  wrench = np.empty(6)
  for index, contact in enumerate(data.contact):
    a, b = groups[contact.geom]
    if min(a, b) == -1 and max(a, b) >= 0:
      mujoco.mj_contactForce(model, data, index, wrench)
      result[max(a, b)] += max(wrench[0], 0)
  return result


class Deployment:
  """Shared robot dynamics, joint ordering and tracking bodies."""

  def __init__(self, cfg, delay_ms):
    self.cfg = cfg
    if delay_ms < 0 or delay_ms % 5:
      raise ValueError("Command delay must be a non-negative multiple of 5 ms")
    self.delay = delay_ms // 5
    # Older deployments only supported G1.
    self.robot = cfg.get("robot", "g1")
    frames = ROBOTS[self.robot]().frames
    motion = cfg["motion"]
    if (
      motion["root_body_name"] != frames.root
      or motion["anchor_body_name"] != frames.root
    ):
      raise ValueError(
        f"{self.robot} requires {frames.root} as the free base and anchor"
      )
    for group, expected in (
      ("sparse_command", (frames.root, *frames.effectors)),
      ("feedback", frames.effectors),
    ):
      if group in cfg["observation"]:
        (term,) = cfg["observation"][group].values()
        if tuple(term["body_names"]) != expected:
          raise ValueError(f"Unexpected {self.robot} {group} body order")
    model, self.joints, self.limits = make_plant(self.robot)
    self.model = model
    self.command_dtype = np.float32 if self.robot == "g1" else np.float64
    self.kp = np.array(resolve(cfg["joint_kp"], self.joints), dtype=self.command_dtype)
    self.kd = np.array(resolve(cfg["joint_kd"], self.joints), dtype=self.command_dtype)
    self.default = np.array(resolve(self.cfg["default_joint_pos"], self.joints))
    self.controlled = [self.joints.index(n) for n in self.cfg["policy_joint_names"]]
    self.scale = np.asarray(self.cfg["action_scale"])
    self.bodies = [model.body(n).id for n in frames.bodies]
    self.wrists = [model.body(n).id for n in frames.wrists]
    self.feet = [model.body(n).id for n in frames.feet]


def score_motion(total, completed, errors, delta, trace=None, **trajectory):
  """Score frames before failure, but keep the failure frame in saved traces."""
  frame = len(errors)
  n = frame if completed else max(1, frame - 1)
  body, wrist, feet = errors.astype(np.float64, copy=False).T
  if trace is not None:
    np.savez_compressed(trace, **trajectory, pelvis_delta=delta, wrist=wrist)
  return {
    "completed": int(completed),
    "frames": frame,
    "valid_frames": n,
    "total_frames": total,
    "body_mm": float(body[:n].mean() * 1000),
    "wrist_mm": float(wrist[:n].mean() * 1000),
    "feet_mm": float(feet[:n].mean() * 1000),
    "pelvis_xy_cm": float(np.linalg.norm(delta[:n, :2], axis=-1).mean() * 100),
    "pelvis_z_cm": float(np.abs(delta[:n, 2]).mean() * 100),
  }


class Rollout(Deployment):
  def __init__(self, policy: Path, delay_ms: int = 0):
    super().__init__(yaml.safe_load(policy.read_text()), delay_ms)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(policy.with_name("policy.onnx")),
      sess_options=options,
      providers=["CPUExecutionProvider"],
    )
    if [t.name for t in self.session.get_inputs()] != list(self.cfg["observation"]):
      raise ValueError("ONNX inputs differ from deployment metadata")

  def run(self, qpos, trace=None):
    if len(qpos) < 2:
      raise ValueError("A motion needs a reset frame and at least one command")
    model = self.model
    data = mujoco.MjData(model)
    obs = Observations(model, self.cfg, qpos)
    qpos = obs.qpos
    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)
    root = obs.root
    pending = deque([qpos[0, 7:]] * self.delay)
    frames = len(qpos) - 1
    errors = np.empty((frames, model.nbody))
    delta = np.empty((frames, 3))
    if trace is not None:
      if trace.exists():
        raise FileExistsError(f"Trajectory already exists: {trace}")
      groups = contact_groups(model, self.feet)
      force = np.zeros((frames, 7))
      targets = np.empty((frames, model.nq - 7))
      actual = np.empty_like(qpos[1:])
    completed = True
    for i in range(frames):
      frame = i + 1
      mujoco.mj_kinematics(model, data)
      inputs = obs.compute(data, frame)
      obs.action = self.session.run(["action"], inputs)[0]
      if not np.isfinite(obs.action).all():
        raise ValueError(f"Non-finite action at frame {frame}")
      target = self.default.copy()
      target[self.controlled] += self.scale * obs.action
      target = target.astype(self.command_dtype, copy=False)
      if trace is not None:
        targets[i] = target
        actual[i] = data.qpos
      for substep in range(DECIMATION):
        pending.append(target)
        torque = self.kp * (pending.popleft() - data.qpos[7:]) - self.kd * data.qvel[6:]
        data.qfrc_applied[6:] = np.clip(
          torque.astype(self.command_dtype, copy=False), -self.limits, self.limits
        )
        mujoco.mj_step(model, data)
        if trace is not None:
          force[i] += forces(model, data, groups) / DECIMATION
        if substep == 0:
          # MuJoCo's xpos/xmat still describe the first sample of this control tick.
          delta[i] = data.xpos[root] - obs.pos[frame, root]
          rot = data.xmat[root].reshape(3, 3)
          ref = obs.rot[frame, root]
          local = (data.xpos - data.xpos[root]) @ heading(rot)
          goal = (obs.pos[frame] - obs.pos[frame, root]) @ heading(ref)
          # MotionDecode removes XY and yaw only, preserving world height.
          diff = local - goal
          diff[:, 2] = data.xpos[:, 2] - obs.pos[frame, :, 2]
          errors[i] = np.linalg.norm(diff, axis=1)
          if pelvis_failed(delta[i, 2], rot[2, 2] - obs.vertical[frame]):
            completed = False
      if not np.isfinite(data.qpos).all() or np.any(data.warning.number):
        raise RuntimeError(f"MuJoCo became unstable at frame {frame}")
      if not completed:
        break

    metrics = np.stack(
      [
        errors[:frame, ids].mean(axis=1)
        for ids in (self.bodies, self.wrists, self.feet)
      ],
      axis=1,
    )
    trajectory = {}
    if trace is not None:
      trajectory = dict(
        robot=self.robot,
        joint_names=self.joints,
        qpos=actual[:frame],
        reference=qpos[1 : frame + 1],
        target=targets[:frame],
        contact_force=force[:frame],
      )
    return score_motion(frames, completed, metrics, delta[:frame], trace, **trajectory)
