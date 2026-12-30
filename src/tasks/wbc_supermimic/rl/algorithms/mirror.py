"""Sagittal reflection for humanoid motion tracking. Permutations address unnormalized values."""

from functools import partial

import mujoco
import numpy as np
import torch

from src.tasks.wbc.motion.multi_dataset import _FLOAT_MOTION_DATA_FIELD_NAMES

XYZ = [1, -1, 1]
ANG = [-1, 1, -1]
QUAT = [1, *ANG]
# Row-major first two rows of S R S.
POSE = XYZ + XYZ + ANG


def opposite(name):
  return (
    name.replace("left_", "right_")
    if "left_" in name
    else name.replace("right_", "left_")
  )


def blocks(names, signs):
  names = list(names)
  return [
    (len(signs) * names.index(opposite(name)) + i, s)
    for name in names
    for i, s in enumerate(signs)
  ]


def cat(*parts):
  out = []
  for p in parts:
    base = len(out)
    out.extend((base + i, s) for i, s in p)
  return out


def vec(signs):
  return list(enumerate(signs))


def joint_mirror_signs(model, *, prefix=""):
  """Reflect hinge axes at rest. RP1 reverses several right-side pitch axes."""
  data = mujoco.MjData(model)
  mujoco.mj_kinematics(model, data)
  axes = {
    model.joint(i).name.removeprefix(prefix): data.xaxis[i]
    for i in range(model.njnt)
    if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    and model.joint(i).name.startswith(prefix)
  }
  signs = {}
  for name, axis in axes.items():
    # Rotation axes transform as axial vectors under sagittal reflection.
    dot = (axis * ANG) @ axes[opposite(name)]
    if not np.isclose(abs(dot), 1.0):
      raise ValueError(f"Joint axes are not mirror images for {name}")
    signs[name] = 1 if dot > 0 else -1
  return signs


def joints(names, *, signs):
  names = list(names)
  return [(names.index(opposite(n)), signs[n]) for n in names]


class Perm:
  def __init__(self, spec, device):
    for j, (i, s) in enumerate(spec):
      assert spec[i] == (j, s) and abs(s) == 1
    self.idx = torch.tensor([i for i, _ in spec], device=device, dtype=torch.long)
    self.sign = torch.tensor([s for _, s in spec], device=device, dtype=torch.float32)

  def __call__(self, x):
    y = x.index_select(-1, self.idx)
    return y if x.dtype == torch.bool else y * self.sign.to(x.dtype)

  def select(self, x, mask):
    return torch.where(mask.view(-1, *([1] * (x.ndim - 1))), self(x), x)


def physical_spec(physics):
  """Match normalized DR deltas by MuJoCo object, including per-body COM axes."""
  m = physics.env.sim.mj_model
  fields = []
  for key, index, center, _scale in physics.fields:
    rows = index[0].reshape(-1).tolist()
    axes = list(range(center.shape[-1])) if center.ndim == 2 else [0]
    if center.ndim == 2:
      axes = index[1].reshape(-1).tolist()
    if key.startswith("body_"):
      names = [m.body(i).name for i in rows]
    elif key.startswith("geom_"):
      names = [
        m.geom(i).name
        or f"{m.body(m.geom_bodyid[i]).name}/{i - m.body_geomadr[m.geom_bodyid[i]]}"
        for i in rows
      ]
    elif key.startswith("actuator_"):
      names = [m.joint(int(m.actuator_trnid[i, 0])).name for i in rows]
    elif key.startswith("dof_"):
      names = [m.joint(int(m.dof_jntid[i])).name for i in rows]
    else:
      raise ValueError(key)
    assert len(names) == len(set(names))
    specs = blocks(names, [XYZ[i] if key == "body_ipos" else 1 for i in axes])
    assert len(specs) == center.numel(), key
    fields.append(specs)
  return cat(*fields)


class WbcMirror:
  def __init__(self, learner):
    policy = learner.policy_trainer
    ctrl = policy.control
    env = learner.env
    command = learner.motion
    dataset = command.dataset
    device = env.device

    def perm(spec):
      return Perm(spec, device)

    signs = joint_mirror_signs(env.unwrapped.sim.mj_model, prefix="robot/")
    mirror_joints = partial(joints, signs=signs)
    jn = command.asset.joint_names
    act = mirror_joints(ctrl.joint_names)
    q = mirror_joints(jn)
    assert len(jn) == len(act) and learner.dynamics.qacc_dim == 4
    assert env.prediction_slices == {
      "loco/self_collisions": slice(0, 1),
      "loco/feet_air_time": slice(1, 3),
    }
    self.action = perm(act)
    self.state = perm(cat(vec(XYZ), vec(QUAT), q, vec(XYZ), vec(ANG), q))
    self.context = perm(
      cat(act, act, act, vec([1, 1]), physical_spec(learner.physics_context))
    )
    self.binary = perm(vec([1]) + [(2, 1), (1, 1)])
    quality = env.unwrapped.reward_manager.get_term_cfg("loco/motion_quality")
    self.ankle = perm(mirror_joints(quality.params["joint_names"]))
    b = dataset.body_names
    field_specs = {
      k: blocks(b, s)
      for k, s in (
        ("body_pos_w", XYZ),
        ("body_lin_vel_w", XYZ),
        ("body_quat_w", QUAT),
        ("body_ang_vel_w", ANG),
      )
    }
    field_specs.update(
      joint_pos=mirror_joints(dataset.joint_names),
      joint_vel=mirror_joints(dataset.joint_names),
    )
    assert [
      len(field_specs[k]) for k in _FLOAT_MOTION_DATA_FIELD_NAMES
    ] == dataset.widths
    self.frames = perm(cat(*(field_specs[k] for k in _FLOAT_MOTION_DATA_FIELD_NAMES)))
    items = []
    histories = []
    for name, cfg, span in policy.observations.policy:
      if name in ("joint_pos_history", "joint_vel_history"):
        spec = mirror_joints([jn[i] for i in cfg.func.joint_ids])
      else:
        spec = {
          "root_ang_vel_history": vec(ANG),
          "projected_gravity_history": vec(XYZ),
          "prev_actions": act,
        }[name]
      if span is not None:
        assert span.stop - span.start == len(spec)
        items.append(spec)
      histories.extend(
        [spec] * len(cfg.params.get("history_steps", range(cfg.params.get("steps", 1))))
      )
    self.history = perm(cat(*items))
    sparse = list(command.cfg.sparse_body_names)
    assert sparse[0] == command.root_body_name == command.anchor_body_name
    count = len(command.future_steps)
    groups = list(policy.actor.obs_groups)
    if groups == ["policy", "command", "feedback"]:
      # Dense commands concatenate all positions, all rotations, then all joint angles.
      terms = policy.observations.groups["command"]
      assert [c.func.__name__ for c in terms] == [
        "ref_body_pos_future_local",
        "ref_root_ori_future_b",
        "ref_joint_pos_future",
      ]
      assert all(len(c.params["future_steps"]) == count for c in terms)
      target = (
        [vec(XYZ)] * count
        + [vec(XYZ + ANG)] * count
        + [mirror_joints(command.tracking_joint_names)] * count
      )
    else:
      assert groups == ["policy", "sparse_command", "feedback"]
      target = [blocks(sparse, POSE)] * count
    self.actor_input = perm(
      cat(*histories, *target, *([blocks(sparse[1:], POSE)] * count))
    )
    assert sum(policy.actor.obs_sizes) == len(self.actor_input.idx)
    self.xy = perm(vec(XYZ[:2]))
    self.xyz = perm(vec(XYZ))
    self.quat = perm(vec(QUAT))
    self.feet = perm([(1, 1), (0, 1)])
    self.origins = policy.rewards.origins
    self.norms = [policy.actor.normalizers[k] for k in policy.actor.obs_groups]

  def window(self, batch, mask):
    return {
      k: p.select(batch[k], mask)
      for k, p in (
        ("state", self.state),
        ("context", self.context),
        ("action", self.action),
        ("ankle_qacc", self.ankle),
        ("binary_targets", self.binary),
      )
    }

  def start(self, start, mask):
    for key, p in (
      ("state", self.state),
      ("context", self.context),
      ("past_actions", self.action),
      ("history", self.history),
      ("root_past_errors", self.xy),
      ("gravity_bias", self.quat),
      ("foot_contact", self.feet),
      ("air_time", self.feet),
      ("motion_frames", self.frames),
    ):
      start[key] = p.select(start[key], mask)
    # Only sparse_origin is in global simulator coordinates.
    origin = self.origins[start["env_id"]]
    start["sparse_origin"] = torch.where(
      mask[:, None],
      self.xyz(start["sparse_origin"] - origin) + origin,
      start["sparse_origin"],
    )

  def actor_pair(self, obs):
    # Reflect before normalization, and use the same frozen moments in both branches.
    moments = [n._compute() for n in self.norms]
    mean, std = (torch.cat(v) for v in zip(*moments, strict=True))
    return (self.actor_input(obs * std + mean) - mean) / std
