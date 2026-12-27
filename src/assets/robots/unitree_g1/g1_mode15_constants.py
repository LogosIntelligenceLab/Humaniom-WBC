"""G1 mode 15 asset and actuator parameters from the MimicLite baseline."""

from copy import deepcopy
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg
from mjlab.entity import EntityCfg as BaseEntityCfg
from mjlab.utils.actuator import (
  ElectricActuator,
  reflected_inertia_from_two_stage_planetary,
)
from mjlab.utils.spec_config import CollisionCfg
from src import SRC_PATH
from src.assets.robots.wbc import AssetSpec, EntityCfg, TrackingFrames

##
# MJCF and assets.
##

G1_XML: Path = (
  SRC_PATH / "assets" / "robots" / "unitree_g1" / "xmls" / "g1-mode_13_15.xml"
)
assert G1_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(G1_XML))


##
# Actuator config.
##

# Motor specs (from Unitree/mjlab, plus 5010 from the MimicLite mode table).
ROTOR_INERTIAS_5020 = (
  0.139e-4,
  0.017e-4,
  0.169e-4,
)
GEARS_5020 = (
  1,
  1 + (46 / 18),
  1 + (56 / 16),
)
ARMATURE_5020 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_5020, GEARS_5020
)

ROTOR_INERTIAS_7520_14 = (
  0.489e-4,
  0.098e-4,
  0.533e-4,
)
GEARS_7520_14 = (
  1,
  4.5,
  1 + (48 / 22),
)
ARMATURE_7520_14 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_7520_14, GEARS_7520_14
)

ROTOR_INERTIAS_7520_22 = (
  0.489e-4,
  0.109e-4,
  0.738e-4,
)
GEARS_7520_22 = (
  1,
  4.5,
  5,
)
ARMATURE_7520_22 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_7520_22, GEARS_7520_22
)

ROTOR_INERTIAS_5010 = (0.084e-4, 0.015e-4, 0.068e-4)
GEARS_5010 = (1, 4, 4)
ARMATURE_5010 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_5010, GEARS_5010
)

ACTUATOR_5020 = ElectricActuator(
  reflected_inertia=ARMATURE_5020,
  velocity_limit=37.0,
  effort_limit=25.0,
)
ACTUATOR_7520_14 = ElectricActuator(
  reflected_inertia=ARMATURE_7520_14,
  velocity_limit=32.0,
  effort_limit=88.0,
)
ACTUATOR_7520_22 = ElectricActuator(
  reflected_inertia=ARMATURE_7520_22,
  velocity_limit=20.0,
  effort_limit=139.0,
)
ACTUATOR_5010 = ElectricActuator(
  reflected_inertia=ARMATURE_5010,
  velocity_limit=27.0,
  effort_limit=13.4,
)

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0
FRICTIONLOSS = 0.01

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_5010 = ARMATURE_5010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_5010 = 2.0 * DAMPING_RATIO * ARMATURE_5010 * NATURAL_FREQ

# Keep the MimicLite joint groups and their order for deployment.
G1_ACTUATOR_5020 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_elbow_joint|.*_shoulder_pitch_joint|.*_shoulder_roll_joint|"
    ".*_shoulder_yaw_joint|.*_wrist_roll_joint",
  ),
  stiffness=STIFFNESS_5020,
  damping=DAMPING_5020,
  effort_limit=ACTUATOR_5020.effort_limit,
  armature=ACTUATOR_5020.reflected_inertia,
  frictionloss=FRICTIONLOSS,
)
G1_ACTUATOR_7520_14 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint|waist_yaw_joint",),
  stiffness=STIFFNESS_7520_14,
  damping=DAMPING_7520_14,
  effort_limit=ACTUATOR_7520_14.effort_limit,
  armature=ACTUATOR_7520_14.reflected_inertia,
  frictionloss=FRICTIONLOSS,
)
G1_ACTUATOR_7520_22 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_roll_joint|.*_knee_joint",),
  stiffness=STIFFNESS_7520_22,
  damping=DAMPING_7520_22,
  effort_limit=ACTUATOR_7520_22.effort_limit,
  armature=ACTUATOR_7520_22.reflected_inertia,
  frictionloss=FRICTIONLOSS,
)
G1_ACTUATOR_HIP_PITCH_7520_22 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=STIFFNESS_7520_22,
  damping=DAMPING_7520_22,
  effort_limit=ACTUATOR_7520_22.effort_limit,
  armature=ACTUATOR_7520_22.reflected_inertia,
  frictionloss=FRICTIONLOSS,
)
G1_ACTUATOR_5010 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_pitch_joint|.*_wrist_yaw_joint",),
  stiffness=STIFFNESS_5010,
  damping=DAMPING_5010,
  effort_limit=ACTUATOR_5010.effort_limit,
  armature=ACTUATOR_5010.reflected_inertia,
  frictionloss=FRICTIONLOSS,
)

# Waist pitch/roll and ankles are 4-bar linkages with 2 5020 actuators.
# Due to the parallel linkage, the effective armature at the ankle and waist joints
# is configuration dependent. Since the exact geometry of the linkage is unknown, we
# assume a nominal 1:1 gear ratio. Under this assumption, the joint armature in the
# nominal configuration is approximated as the sum of the 2 actuators' armatures.
G1_ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_pitch_joint|waist_roll_joint",),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
  frictionloss=FRICTIONLOSS,
)
G1_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint|.*_ankle_roll_joint",),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
  frictionloss=FRICTIONLOSS,
)

##
# Keyframe config.
##

HOME_KEYFRAME = BaseEntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.76),
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim=3,
  priority=0,
  disable_other_geoms=False,
)

##
# MimicLite joint/body order and contact sensors.
##

JOINT_NAMES_SIMULATION = [
  "left_hip_pitch_joint",
  "right_hip_pitch_joint",
  "waist_yaw_joint",
  "left_hip_roll_joint",
  "right_hip_roll_joint",
  "waist_roll_joint",
  "left_hip_yaw_joint",
  "right_hip_yaw_joint",
  "waist_pitch_joint",
  "left_knee_joint",
  "right_knee_joint",
  "left_shoulder_pitch_joint",
  "right_shoulder_pitch_joint",
  "left_ankle_pitch_joint",
  "right_ankle_pitch_joint",
  "left_shoulder_roll_joint",
  "right_shoulder_roll_joint",
  "left_ankle_roll_joint",
  "right_ankle_roll_joint",
  "left_shoulder_yaw_joint",
  "right_shoulder_yaw_joint",
  "left_elbow_joint",
  "right_elbow_joint",
  "left_wrist_roll_joint",
  "right_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "right_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_wrist_yaw_joint",
]

BODY_NAMES_SIMULATION = [
  "pelvis",
  "left_hip_pitch_link",
  "right_hip_pitch_link",
  "waist_yaw_link",
  "left_hip_roll_link",
  "right_hip_roll_link",
  "waist_roll_link",
  "left_hip_yaw_link",
  "right_hip_yaw_link",
  "torso_link",
  "left_knee_link",
  "right_knee_link",
  "left_shoulder_pitch_link",
  "right_shoulder_pitch_link",
  "left_ankle_pitch_link",
  "right_ankle_pitch_link",
  "left_shoulder_roll_link",
  "right_shoulder_roll_link",
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_shoulder_yaw_link",
  "right_shoulder_yaw_link",
  "left_elbow_link",
  "right_elbow_link",
  "left_wrist_roll_link",
  "right_wrist_roll_link",
  "left_wrist_pitch_link",
  "right_wrist_pitch_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
]


TOE_BODY_BY_ANKLE_BODY = {
  "left_ankle_roll_link": "left_toe_link",
  "right_ankle_roll_link": "right_toe_link",
}


def _with_toe_body_names(body_names):
  result = []
  for body_name in body_names:
    result.append(body_name)
    toe_body_name = TOE_BODY_BY_ANKLE_BODY.get(body_name)
    if toe_body_name is not None:
      result.append(toe_body_name)
  return result


G1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_HIP_PITCH_7520_22,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_5010,
    G1_ACTUATOR_WAIST,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=1.0,
)


def get_g1_mode15_asset() -> AssetSpec:
  """Get a fresh Mode 15 robot configuration and its contact sensors."""
  body_names = _with_toe_body_names(BODY_NAMES_SIMULATION)
  body_names.extend(["left_palm_link", "right_palm_link"])
  cfg = EntityCfg(
    init_state=deepcopy(HOME_KEYFRAME),
    collisions=(deepcopy(FULL_COLLISION),),
    spec_fn=get_spec,
    articulation=deepcopy(G1_ARTICULATION),
    joint_names_simulation=JOINT_NAMES_SIMULATION,
    body_names_simulation=body_names,
  )
  return AssetSpec(
    config=cfg,
    frames=TrackingFrames(
      root="pelvis",
      torso="torso_link",
      wrist="wrist_yaw_link",
      foot="ankle_roll_link",
    ),
    action_scale={
      ".*_hip_yaw_joint": 0.55,
      ".*_hip_roll_joint": 0.35,
      ".*_hip_pitch_joint": 0.55,
      ".*_knee_joint": 0.35,
      ".*_ankle_pitch_joint": 0.44,
      ".*_ankle_roll_joint": 0.44,
      "waist_roll_joint": 0.44,
      "waist_pitch_joint": 0.44,
      "waist_yaw_joint": 0.55,
      ".*_shoulder_pitch_joint": 0.44,
      ".*_shoulder_roll_joint": 0.44,
      ".*_shoulder_yaw_joint": 0.44,
      ".*_elbow_joint": 0.44,
      ".*_wrist_roll_joint": 0.44,
      ".*_wrist_pitch_joint": 0.44,
      ".*_wrist_yaw_joint": 0.44,
    },
  )
