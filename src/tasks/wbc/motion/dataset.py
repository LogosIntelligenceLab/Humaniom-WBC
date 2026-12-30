"""Read native or mjlab motion clips and compute world-frame tracking fields."""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
import torch
from tensordict import TensorClass

from src.assets.robots import DEFAULT_ROBOT, ROBOTS

from .config import MJLAB_LAYOUTS


class MotionData(TensorClass):
  """A batch of command frames, indexed by environment and reference offset."""

  motion_id: torch.Tensor
  step: torch.Tensor
  body_pos_w: torch.Tensor
  body_lin_vel_w: torch.Tensor
  body_quat_w: torch.Tensor
  body_ang_vel_w: torch.Tensor
  joint_pos: torch.Tensor
  joint_vel: torch.Tensor


@dataclass
class MotionSource:
  body_names: list[str]
  joint_names: list[str]
  ends: torch.Tensor  # Exclusive frame ends, relative to the source.
  fields: dict[str, torch.Tensor]
  source_ranges: list[tuple[int, int]] | None = None
  unsafe: torch.Tensor | None = None  # One flag per clip, before FP16 conversion.


@cache
def joint_order(robot: str) -> tuple[str, ...]:
  """Native MJCF order after the floating base, independent of policy order."""
  spec = ROBOTS[robot]().config.spec_fn()
  return tuple(joint.name for joint in spec.joints)[1:]


def _check_joint_order(metadata, robot, order, path):
  """Check every supplied layout. G1 and H2 have equal widths but different ankles."""
  if (
    "robot" in metadata
    and np.asarray(metadata["robot"]).astype(str).item().lower() != robot
  ):
    raise ValueError(f"Expected {robot} motion in {path}")
  found = False
  for key, start in (("joint_names", 0), ("qpos_names", 7)):
    if key not in metadata:
      continue
    names = np.asarray(metadata[key]).astype(str)
    if names.ndim != 1 or tuple(names[start:]) != order:
      raise ValueError(f"Unexpected {robot} joint order in {path} ({key})")
    found = True
  return found


@cache
def _root_body(robot):
  return ROBOTS[robot]().frames.root


def _mjlab_qpos(clip, path, order, body_names, layout, robot):
  if body_names is None:
    if not layout:
      raise ValueError(f"Missing body_names for mjlab motion in {path}")
  else:
    names = np.asarray(body_names).astype(str)
    if names.ndim != 1 or not names.size or names[0] != _root_body(robot):
      raise ValueError(f"Expected {_root_body(robot)} at body index 0 in {path}")

  pos, quat, joints = clip["body_pos_w"], clip["body_quat_w"], clip["joint_pos"]
  if (
    pos.ndim != 3
    or not pos.shape[1]
    or pos.shape[2] != 3
    or quat.shape != (*pos.shape[:2], 4)
    or joints.shape != (len(pos), len(order))
  ):
    raise ValueError(f"Invalid mjlab motion shapes in {path}")
  return np.concatenate((pos[:, 0], quat[:, 0], joints), axis=1, dtype=np.float64)


def read_qpos(
  path: str | Path,
  source_fps: float | None = None,
  *,
  robot: str = DEFAULT_ROBOT,
  layout: str | None = None,
) -> tuple[np.ndarray, float]:
  """Validate a clip and return its native samples and frame rate."""
  order = joint_order(robot)
  nq = 7 + len(order)
  path = Path(path)
  if layout is not None and MJLAB_LAYOUTS.get(layout) != robot:
    raise ValueError(f"Unexpected layout {layout} for {robot} in {path}")
  with np.load(path, allow_pickle=False) as clip:
    native = "qpos" in clip.files
    if not native and not {"joint_pos", "body_pos_w", "body_quat_w"} <= set(clip.files):
      raise ValueError(f"Expected qpos or mjlab motion arrays in {path}")
    named = _check_joint_order(clip, robot, order, path)
    bodies = None if native else clip.get("body_names")
    if not named or (not native and bodies is None):
      # MotionDecode stores the native column names once per split.
      manifest = next(
        (p / "manifest.json" for p in path.parents if (p / "manifest.json").is_file()),
        None,
      )
      if manifest is not None:
        meta = json.loads(manifest.read_text())
        named = _check_joint_order(meta, robot, order, manifest) or named
        if bodies is None:
          bodies = meta.get("body_names")
    # The layout supplies missing names only for split arrays.
    if not named and (native or not layout):
      raise ValueError(
        f"Missing joint order in {path}. Provide joint_names or qpos_names "
        "in the NPZ or its manifest.json."
      )
    if native:
      qpos = np.asarray(clip["qpos"], dtype=np.float64)
    else:
      qpos = _mjlab_qpos(clip, path, order, bodies, layout, robot)
    if source_fps is None:
      if "fps" in clip:
        source_fps = float(clip["fps"].item())
      else:
        timestep = float(clip["timestep"].item()) if "timestep" in clip else 0.02
        source_fps = 1.0 / timestep if timestep > 0 else 0.0
  if (
    qpos.ndim != 2
    or qpos.shape[1] != nq
    or not len(qpos)
    or not np.isfinite(qpos).all()
  ):
    raise ValueError(
      f"Expected a finite {robot} qpos array of shape (frames, {nq}) in {path}"
    )
  if not (np.isfinite(source_fps) and source_fps > 0):
    raise ValueError(f"Invalid frame rate in {path}")
  if np.any(np.linalg.norm(qpos[:, 3:7], axis=1) < 1e-8):
    raise ValueError(f"Degenerate root quaternion in {path}")
  return qpos, source_fps


def load_qpos(
  path: str | Path,
  target_fps: int = 50,
  source_fps: float | None = None,
  *,
  robot: str = DEFAULT_ROBOT,
  layout: str | None = None,
) -> np.ndarray:
  """Load a single clip. The base orientation is a scalar-first quaternion."""
  qpos, source_fps = read_qpos(path, source_fps, robot=robot, layout=layout)
  if not target_fps > 0:
    raise ValueError(f"Invalid frame rate in {path}")
  qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
  if len(qpos) == 1 or np.isclose(source_fps, target_fps):
    return qpos

  from scipy.spatial.transform import Rotation, Slerp

  # Keep the first frame at time zero. Never interpolate past the clip end.
  last = len(qpos) - 1
  times = np.arange(int(np.floor(last * target_fps / source_fps + 1e-9)) + 1)
  times = np.minimum(times * source_fps / target_fps, last)
  left = times.astype(int)
  alpha = (times - left)[:, None]
  out = qpos[left] * (1 - alpha) + qpos[np.minimum(left + 1, last)] * alpha
  rot = Rotation.from_quat(qpos[:, 3:7], scalar_first=True)
  out[:, 3:7] = Slerp(np.arange(len(qpos)), rot)(times).as_quat(scalar_first=True)
  return out


def load_clips(
  paths: list[Path],
  *,
  target_fps: int,
  body_names: list[str],
  joint_names: list[str],
  source_fps: float | None = None,
  robot: str = DEFAULT_ROBOT,
  layout: str | None = None,
) -> MotionSource:
  """Compute finite differences separately for each clip, including its last frame."""
  model = ROBOTS[robot]().config.spec_fn().compile()
  data = mujoco.MjData(model)
  bodies = [model.body(name).id for name in body_names]
  joints = [model.joint(name).id for name in joint_names]
  poses = [
    load_qpos(p, target_fps, source_fps, robot=robot, layout=layout) for p in paths
  ]
  ends = np.cumsum([len(q) for q in poses])
  qpos = np.concatenate(poses)
  velocity = np.zeros((len(qpos), model.nv))
  start = 0
  for end in ends:
    for i in range(start, end - 1):
      mujoco.mj_differentiatePos(
        model, velocity[i], 1.0 / target_fps, qpos[i], qpos[i + 1]
      )
    if end - start > 1:
      velocity[end - 1] = velocity[end - 2]
    start = end

  pos = np.empty((len(qpos), len(bodies), 3), dtype=np.float32)
  quat = np.empty((*pos.shape[:2], 4), dtype=np.float32)
  cvel = np.empty((*pos.shape[:2], 6), dtype=np.float32)
  for i in range(len(qpos)):
    data.qpos[:] = qpos[i]
    data.qvel[:] = velocity[i]
    mujoco.mj_forward(model, data)
    pos[i] = data.xpos[bodies]
    quat[i] = data.xquat[bodies]
    cvel[i] = data.cvel[bodies]
  fields = {
    "body_pos_w": pos,
    "body_quat_w": quat,
    "body_lin_vel_w": cvel[:, :, 3:],
    "body_ang_vel_w": cvel[:, :, :3],
    "joint_pos": qpos[:, model.jnt_qposadr[joints]],
    "joint_vel": velocity[:, model.jnt_dofadr[joints]],
  }
  if any(
    not np.isfinite(x).all() or np.max(np.abs(x)) > 65504 for x in fields.values()
  ):
    raise ValueError(f"Motion values outside finite FP16 range in {paths[0].parent}")
  # Free-joint translation is at the pelvis origin. MuJoCo cvel is expressed
  # about the subtree COM and includes an angular-velocity contribution.
  bad = (
    (np.linalg.norm(velocity[:, :3], axis=1) > 25)
    | (np.linalg.norm(velocity[:, 3:6], axis=1) > 40)
    | (np.abs(fields["joint_vel"]).max(axis=1) > 50)
    | (pos[:, :, 2].min(axis=1) < -0.08)
  )
  return MotionSource(
    body_names,
    joint_names,
    torch.from_numpy(ends),
    {field: torch.from_numpy(values) for field, values in fields.items()},
    unsafe=torch.from_numpy(np.logical_or.reduceat(bad, np.r_[0, ends[:-1]])),
  )
