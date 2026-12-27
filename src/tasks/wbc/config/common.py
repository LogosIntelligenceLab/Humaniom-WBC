"""Shared Unitree WBC environment configuration."""

from mjlab.managers import (
  ObservationGroupCfg,
  ObservationTermCfg,
  SceneEntityCfg,
)
from src.assets.robots import ROBOTS
from src.assets.robots.wbc import bilateral, contact_sensors
from src.tasks.wbc.mdp.observations import (
  wbc_sparse_body_error,
  wbc_sparse_body_pose,
)
from src.tasks.wbc.motion.config import MotionMixtureCfg
from src.tasks.wbc.wbc_env_cfg import WbcEnvCfg, make_wbc_env_cfg


def make_robot_env(
  robot: str,
  motion: MotionMixtureCfg | None = None,
  *,
  sparse: bool = False,
) -> WbcEnvCfg:
  """Use the same WBC terms with robot-specific contact and tracking frames."""
  cfg = make_wbc_env_cfg()
  cfg.name = f"{robot.upper()}TrackBase"
  cfg.robot_name = robot
  asset = ROBOTS[robot]()
  frames = asset.frames
  cfg.scene.entities = {"robot": asset.config}
  cfg.scene.sensors = contact_sensors(frames)

  # The pelvis carries the free joint. The trunk moves independently at the waist.
  tracking_body_names = frames.bodies
  motion_body_names = (*tracking_body_names, *bilateral("palm_link"))
  tracking_joint_names = (
    "waist_.*_joint",
    ".*_hip_.*_joint",
    ".*_knee_joint",
    ".*_ankle_.*_joint",
    ".*_shoulder_.*_joint",
    ".*_elbow_joint",
    ".*_wrist_.*_joint",
  )
  reward_joint_names = tuple(
    name for name in tracking_joint_names if name != ".*_ankle_.*_joint"
  )

  command = cfg.commands["motion"]
  command.root_body_name = frames.root
  command.anchor_body_name = frames.root
  command.tracking_body_names = motion_body_names
  command.obs_body_names = (frames.root,)
  command.tracking_joint_names = tracking_joint_names
  command.motion = motion if motion is not None else MotionMixtureCfg()

  command.sparse_body_names = (frames.root, *frames.effectors)
  if sparse:
    cfg.observations["sparse_command"] = ObservationGroupCfg(
      terms={
        "sparse_pose": ObservationTermCfg(
          func=wbc_sparse_body_pose, params={"body_names": command.sparse_body_names}
        ),
      }
    )
  cfg.observations["feedback"] = ObservationGroupCfg(
    terms={
      "sparse_error": ObservationTermCfg(
        func=wbc_sparse_body_error, params={"body_names": frames.effectors}
      ),
    }
  )

  cfg.actions["action"].scale = asset.action_scale

  cfg.observations["command"].terms["ref_root_pos_future_local"].params["asset_cfg"] = (
    SceneEntityCfg("robot", body_names=frames.root)
  )
  for name in (
    "body_spatial_error_local",
    "diff_body_lin_vel_future",
    "diff_body_ang_vel_future",
  ):
    cfg.observations["priv"].terms[name].params["asset_cfg"] = SceneEntityCfg(
      "robot", body_names=tracking_body_names
    )

  rewards = {
    name.split("/", 1)[1]: term
    for name, term in cfg.rewards.items()
    if name.startswith("tracking/")
  }
  for name in ("arm_keypoint_pos", "arm_keypoint_ori"):
    rewards[name].params["asset_cfg"] = SceneEntityCfg(
      "robot", body_names=frames.arm_keypoints
    )
  for name in ("root_pos", "root_ori", "root_linvel", "root_angvel"):
    if name == "root_pos":
      rewards[name].params["body_names"] = (frames.torso,)
    else:
      rewards[name].params["asset_cfg"] = SceneEntityCfg(
        "robot", body_names=(frames.torso,)
      )
  for name in ("body_pos", "body_ori", "body_linvel", "body_angvel"):
    rewards[name].params["asset_cfg"] = SceneEntityCfg(
      "robot", body_names=tracking_body_names
    )
  for name in ("joint_pos", "joint_vel"):
    rewards[name].params["asset_cfg"] = SceneEntityCfg(
      "robot", joint_names=reward_joint_names
    )

  cfg.rewards["loco/motion_quality"].params.update(
    body_names=frames.feet,
    joint_names=tuple(
      f"{side}_ankle_{axis}_joint"
      for side in ("left", "right")
      for axis in ("pitch", "roll")
    ),
  )
  cfg.rewards["loco/feet_air_time"].params["body_names"] = frames.feet
  cfg.rewards["loco/feet_air_time"].params["body2_names"] = bilateral("toe_link")
  events = cfg.events
  # Foot and hand geoms share the same randomization on all three robots.
  for name in ("contact_friction", "contact_solref"):
    events[name].params["asset_cfg"] = SceneEntityCfg(
      "robot", geom_names=r"^(left|right)_(foot\d+|hand)_collision$"
    )
  torso_bodies = (frames.root, frames.torso)
  events["perturb_body_mass"].params = {
    "asset_cfg": SceneEntityCfg("robot", body_names=torso_bodies),
    "scale_range": (0.9, 1.1),
  }
  events["perturb_body_com"].params = {
    "asset_cfg": SceneEntityCfg("robot", body_names=torso_bodies),
    "ranges": (-0.03, 0.03),
  }
  events["pd_gains"].params["stiffness_range"] = {
    ".*(shoulder|elbow|wrist).*": (0.9, 1.1),
    ".*(waist|hip|knee|ankle).*": (0.8, 1.2),
  }
  events["pd_gains"].params["damping_range"] = {
    ".*(shoulder|elbow|wrist).*": (0.9, 1.1),
    ".*(waist|hip|knee|ankle).*": (0.8, 1.2),
  }
  return cfg


def observation_groups(sparse: bool) -> dict[str, tuple[str, ...]]:
  return {
    "actor": ("policy", "sparse_command" if sparse else "command", "feedback"),
    "critic": ("priv", "policy", "command"),
  }


def runner_options(experiment: str, sparse: bool) -> dict:
  return {
    "experiment_name": experiment + ("_sparse" if sparse else ""),
    "obs_groups": observation_groups(sparse),
  }
