"""Unitree R1 PD parameters and initial pose adapted from unitree_rl_mjlab (Apache-2.0)."""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg
from src.assets.robots.wbc import AssetSpec, TrackingFrames, position_asset


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(Path(__file__).parent / "xmls" / "r1.xml"))


def get_r1_asset() -> AssetSpec:
  actuators = (
    BuiltinPositionActuatorCfg(
      target_names_expr=(
        ".*_hip_pitch.*",
        ".*_hip_roll.*",
        ".*_hip_yaw.*",
        ".*_knee.*",
      ),
      stiffness=100.0,
      damping=2.0,
      effort_limit=60.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(
        ".*_ankle_pitch.*",
        ".*_ankle_roll.*",
      ),
      stiffness=40.0,
      damping=2.0,
      effort_limit=50.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=("waist_.*",),
      stiffness=100.0,
      damping=2.0,
      effort_limit=60.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(
        ".*_shoulder_pitch.*",
        ".*_shoulder_roll.*",
      ),
      stiffness=40.0,
      damping=2.0,
      effort_limit=60.0,
      armature=0.01,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(
        ".*_shoulder_yaw.*",
        ".*_elbow.*",
        ".*_wrist_roll.*",
      ),
      stiffness=20.0,
      damping=1.0,
      effort_limit=33.0,
      armature=0.01,
    ),
  )
  home = EntityCfg.InitialStateCfg(
    pos=(0, 0, 0.76),
    joint_pos={
      ".*_hip_pitch_joint": -0.1,
      ".*_knee_joint": 0.3,
      ".*_ankle_pitch_joint": -0.2,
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
      wrist="wrist_roll_link",
      foot="ankle_roll_link",
    ),
  )
