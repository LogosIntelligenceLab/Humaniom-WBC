"""Unitree H2 PD parameters and initial pose adapted from unitree_rl_mjlab (Apache-2.0)."""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg
from src.assets.robots.wbc import AssetSpec, TrackingFrames, position_asset


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(Path(__file__).parent / "xmls" / "h2.xml"))


def get_h2_asset() -> AssetSpec:
  actuators = (
    BuiltinPositionActuatorCfg(
      target_names_expr=(
        ".*_hip_pitch.*",
        ".*_hip_roll.*",
        ".*_hip_yaw.*",
        ".*_knee.*",
      ),
      stiffness=200.0,
      damping=4.0,
      effort_limit=360.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_ankle_roll.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=19.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_ankle_pitch.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=66.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=("waist_.*",),
      stiffness=150.0,
      damping=3.0,
      effort_limit=120.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(
        ".*_shoulder_pitch.*",
        ".*_shoulder_roll.*",
        ".*_shoulder_yaw.*",
        ".*_elbow.*",
        ".*_wrist_roll.*",
      ),
      stiffness=40.0,
      damping=2.0,
      effort_limit=54.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(
        ".*_wrist_pitch.*",
        ".*_wrist_yaw.*",
      ),
      stiffness=20.0,
      damping=1.0,
      effort_limit=25.0,
      armature=0.01,
    ),
  )
  home = EntityCfg.InitialStateCfg(
    pos=(0, 0, 1.03),
    joint_pos={
      ".*_hip_pitch_joint": -0.25,
      ".*_knee_joint": 0.5,
      ".*_ankle_pitch_joint": -0.25,
      ".*_shoulder_pitch_joint": 0.35,
      ".*_elbow_joint": 0.87,
      "left_shoulder_roll_joint": 0.18,
      "right_shoulder_roll_joint": -0.18,
    },
    joint_vel={".*": 0.0},
  )
  return position_asset(
    get_spec,
    actuators,
    home,
    frames=TrackingFrames(
      root="pelvis",
      torso="torso_link",
      wrist="wrist_yaw_link",
      foot="ankle_pitch_link",
    ),
  )
