"""Events that record SuperMimic rollout metadata."""

from mjlab.envs.mdp.events import push_by_setting_velocity, resolve_env_ids
from mjlab.managers import SceneEntityCfg


def push_with_step_flag(env, env_ids, velocity_range, asset_cfg=None):
  """Apply the native velocity push and report which envs were pushed."""
  ids = resolve_env_ids(env, env_ids)
  push_by_setting_velocity(
    env, ids, velocity_range, asset_cfg or SceneEntityCfg("robot")
  )
  if (mask := env.extras.get("pushed")) is not None:
    mask[ids] = True
