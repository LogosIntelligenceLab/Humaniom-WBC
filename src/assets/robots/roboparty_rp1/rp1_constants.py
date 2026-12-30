"""28-DoF RoboParty RP1, adapted from PartyMimic b883605 (MIT, see LICENSE)."""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg
from src.assets.robots.wbc import AssetSpec, TrackingFrames, position_asset


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(Path(__file__).parent / "xmls" / "rp1.xml"))


def get_rp1_asset() -> AssetSpec:
  # PartyMimic src/partymimic/rp1/rp1_constants.py, including both extra wrist axes.
  groups = (
    (
      "waist_(roll|yaw)_joint|.*_hip_(pitch|roll)_joint|.*_knee_joint",
      120.0,
      7.5,
      140.0,
      0.0290856,
    ),
    (".*_(hip_yaw|shoulder_pitch)_joint", 35.0, 2.5, 55.0, 0.00884),
    (".*_ankle_(pitch|roll)_joint", 25.0, 1.5, 64.0, 0.006266268),
    (
      ".*_(shoulder_(roll|yaw)|elbow|wrist_(roll|yaw|pitch))_joint",
      12.5,
      0.75,
      32.0,
      0.00313313,
    ),
  )
  actuators = tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(pattern,),
      stiffness=kp,
      damping=kd,
      effort_limit=limit,
      armature=armature,
      frictionloss=0.1,
    )
    for pattern, kp, kd, limit, armature in groups
  )
  home = EntityCfg.InitialStateCfg(
    pos=(0, 0, 0.78),
    joint_pos={
      "left_hip_pitch_joint": -0.1,
      "right_hip_pitch_joint": 0.1,
      "left_knee_joint": -0.3,
      "right_knee_joint": 0.3,
      ".*_ankle_pitch_joint": -0.2,
      "left_shoulder_pitch_joint": 0.2,
      "right_shoulder_pitch_joint": -0.2,
      "left_shoulder_roll_joint": 0.2,
      "right_shoulder_roll_joint": -0.2,
      "left_elbow_joint": -1.2,
      "right_elbow_joint": 1.2,
    },
    joint_vel={".*": 0.0},
  )
  return position_asset(
    get_spec,
    actuators,
    home,
    condim=4,
    frames=TrackingFrames(
      root="base_link",
      torso="waist_yaw_link",
      hip="hip_roll_link",
      shoulder="shoulder_roll_link",
      wrist="wrist_pitch_link",
      foot="ankle_roll_link",
    ),
  )
