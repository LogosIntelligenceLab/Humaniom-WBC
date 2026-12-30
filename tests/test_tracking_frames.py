"""Verify the selected landmarks against the actual MJCF trees and collision shapes."""

import re

import mujoco
import numpy as np
import pytest

from src.assets.robots import ROBOTS
from src.tasks.wbc.config.env_cfgs import wbc_env_cfg
from src.tasks.wbc_supermimic.rl.algorithms.mirror import (
  joint_mirror_signs,
  joints,
  opposite,
)


@pytest.mark.parametrize(
  "robot,waist,wrist,foot",
  (
    ("g1", ("yaw", "roll", "pitch"), "wrist_yaw_link", "ankle_roll_link"),
    ("rp1", ("roll", "yaw"), "wrist_pitch_link", "ankle_roll_link"),
    ("r1", ("roll", "yaw"), "wrist_roll_link", "ankle_roll_link"),
    ("h2", ("yaw", "roll", "pitch"), "wrist_yaw_link", "ankle_pitch_link"),
  ),
)
def test_tracking_frames_follow_kinematic_tree(robot, waist, wrist, foot):
  cfg = wbc_env_cfg(robot=robot, sparse=True)
  model = cfg.scene.entities["robot"].spec_fn().compile()
  motion = cfg.commands["motion"]
  root, torso = (
    ("base_link", "waist_yaw_link") if robot == "rp1" else ("pelvis", "torso_link")
  )
  base = model.body(root).id
  assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
  assert model.jnt_bodyid[0] == base
  assert motion.root_body_name == motion.anchor_body_name == root
  assert motion.sparse_body_names == (
    root,
    f"left_{wrist}",
    f"right_{wrist}",
    f"left_{foot}",
    f"right_{foot}",
  )
  trunk = model.body(torso).id
  for axis in reversed(waist):
    assert model.joint(f"waist_{axis}_joint").bodyid[0] == trunk
    trunk = model.body_parentid[trunk]
  assert trunk == base
  for key in ("root_pos", "root_ori", "root_linvel", "root_angvel"):
    params = cfg.rewards[f"tracking/{key}"].params
    names = (
      params["body_names"] if key == "root_pos" else params["asset_cfg"].body_names
    )
    assert names == (torso,)

  quality = cfg.rewards["loco/motion_quality"].params
  air = cfg.rewards["loco/feet_air_time"].params
  assert quality["body_names"] == air["body_names"] == motion.sparse_body_names[3:]
  sensor = next(s for s in cfg.scene.sensors if s.name == "contact_forces")
  for i, side in enumerate(("left", "right")):
    ankle = model.body(f"{side}_{foot}").id
    hand = model.body(f"{side}_{wrist}").id
    assert re.fullmatch(sensor.primary.pattern, model.body(ankle).name)
    assert model.body_weldid[model.body(air["body2_names"][i]).id] == ankle
    assert model.body_weldid[model.body(f"{side}_palm_link").id] == hand
    # H2 has a fixed hand between wrist and palm. Its sole is on ankle pitch.
    assert model.body_weldid[model.geom(f"{side}_hand_collision").bodyid[0]] == hand
    soles = [
      g
      for g in range(model.ngeom)
      if re.fullmatch(rf"{side}_foot\d+_collision", model.geom(g).name)
    ]
    assert soles and np.all(model.geom_bodyid[soles] == ankle)
    assert set(quality["joint_names"][2 * i : 2 * i + 2]) == {
      model.joint(model.body_jntadr[b]).name
      for b in (ankle, model.body_parentid[ankle])
    }


@pytest.mark.parametrize("robot", ROBOTS)
def test_mirrored_joint_motion_reflects_all_targets(robot):
  cfg = wbc_env_cfg(robot=robot)
  motion = cfg.commands["motion"]
  model = cfg.scene.entities["robot"].spec_fn().compile()
  source, mirror = mujoco.MjData(model), mujoco.MjData(model)
  rng = np.random.default_rng(4)
  source.qpos[7:] = rng.uniform(*model.jnt_range[1:].T)
  permutation = joints(
    [model.joint(i).name for i in range(1, model.njnt)], signs=joint_mirror_signs(model)
  )
  mirror.qpos[7:] = [sign * source.qpos[7 + i] for i, sign in permutation]
  for data in (source, mirror):
    mujoco.mj_kinematics(model, data)
  reflection = np.diag([1, -1, 1])
  for name in set(motion.tracking_body_names + motion.sparse_body_names):
    a, b = model.body(name).id, model.body(opposite(name)).id
    expected = reflection @ source.xpos[a]
    # RP1's hip and waist centerline is 3.013 mm to the right of base_link.
    if robot == "rp1" and name != motion.root_body_name:
      expected[1] -= 2 * 0.003013
    np.testing.assert_allclose(mirror.xpos[b], expected, atol=2e-5)
    np.testing.assert_allclose(
      mirror.xmat[b].reshape(3, 3),
      reflection @ source.xmat[a].reshape(3, 3) @ reflection,
      atol=1e-6,
    )
