"""Failures end episodes, motion exhaustion and sustained XY drift truncate them."""


def motion_timeout(env):
  # step() advances t *after* preparing the observation window.
  command = env.command_manager.get_term("motion")
  return command.t >= command.motion_len


def pelvis_exceeded(pos, quat, reference_pos, reference_quat):
  """Compare vertical displacement and projected gravity."""
  dz = (pos[..., 2] - reference_pos[..., 2]).abs()
  tilt = (
    2
    * (
      quat[..., 1:3].square().sum(-1) - reference_quat[..., 1:3].square().sum(-1)
    ).abs()
  )
  return (dz > 0.25) | (tilt > 0.8)


def pelvis_failure(env):
  cmd = env.command_manager.get_term("motion")
  cmd.prepare_tracking_state()
  return pelvis_exceeded(
    cmd.robot_anchor_pos_w,
    cmd.robot_anchor_quat_w,
    cmd.ref_anchor_pos_w,
    cmd.ref_anchor_quat_w,
  )
