"""Robot configuration shared by tracking, contact sensing and deployment."""

from dataclasses import dataclass

from mjlab.entity import EntityArticulationInfoCfg
from mjlab.entity import EntityCfg as BaseEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.spec_config import CollisionCfg


@dataclass
class EntityCfg(BaseEntityCfg):
  joint_names_simulation: list[str] | None = None
  body_names_simulation: list[str] | None = None


def bilateral(link: str) -> tuple[str, str]:
  return f"left_{link}", f"right_{link}"


@dataclass(frozen=True, kw_only=True)
class TrackingFrames:
  """Free base, upper trunk and terminal links for a humanoid kinematic tree."""

  root: str
  torso: str
  wrist: str
  foot: str
  hip: str = "hip_yaw_link"
  shoulder: str = "shoulder_yaw_link"

  @property
  def wrists(self):
    return bilateral(self.wrist)

  @property
  def feet(self):
    return bilateral(self.foot)

  @property
  def effectors(self):
    return (*self.wrists, *self.feet)

  @property
  def bodies(self):
    # Keep MotionDecode's 14 landmarks. Training resolves them in policy order.
    return (self.root, self.torso) + tuple(
      f"{side}_{link}"
      for side in ("left", "right")
      for link in (
        self.hip,
        "knee_link",
        "toe_link",
        self.shoulder,
        "elbow_link",
        self.wrist,
      )
    )

  @property
  def arm_keypoints(self):
    return (
      *bilateral(self.shoulder),
      *bilateral("elbow_link"),
      *bilateral("palm_link"),
    )


@dataclass
class AssetSpec:
  config: EntityCfg
  frames: TrackingFrames
  action_scale: dict[str, float]


def contact_sensors(frames: TrackingFrames):
  return (
    ContactSensorCfg(
      name="contact_forces",
      primary=ContactMatch(
        mode="subtree",
        pattern=rf"^(left|right)_{frames.foot}$",
        entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain", entity=None),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
      history_length=4,
    ),
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern=frames.root, entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern=frames.root, entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )


def position_asset(
  spec_fn, actuators, home, *, frames: TrackingFrames, condim: int = 3
):
  """Position control with mjlab action scaling and PD limits, in MJCF joint order."""
  spec = spec_fn()
  config = EntityCfg(
    spec_fn=spec_fn,
    init_state=home,
    articulation=EntityArticulationInfoCfg(
      actuators=actuators, soft_joint_pos_limit_factor=0.9
    ),
    collisions=(
      CollisionCfg(
        geom_names_expr=(".*_collision",),
        contype=1,
        conaffinity=1,
        condim=condim,
        priority=0,
      ),
    ),
    joint_names_simulation=[j.name for j in spec.joints][1:],
    body_names_simulation=[b.name for b in spec.bodies][1:],
  )
  scale = {
    name: 0.25 * a.effort_limit / a.stiffness
    for a in actuators
    for name in a.target_names_expr
  }
  return AssetSpec(config, frames, scale)
