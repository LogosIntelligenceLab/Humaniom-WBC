"""Attach world model targets to the shared tracking environment."""

from src.tasks.wbc.mdp import rewards
from src.tasks.wbc.wbc_env_cfg import WbcEnvCfg
from src.tasks.wbc_supermimic.mdp import imagined_rewards
from src.tasks.wbc_supermimic.mdp.events import push_with_step_flag
from src.tasks.wbc_supermimic.mdp.motion_quality import imagined_quality


def with_supermimic(cfg: WbcEnvCfg) -> WbcEnvCfg:
  cfg.total_iters = 24_000
  cfg.rollout_compile = ("observations", "rewards", "nan_guard")
  cfg.events["perturb_root_vel"].func = push_with_step_flag

  for name, imagined, target in (
    ("tracking/root_pos", imagined_rewards.windowed_root_displacement, None),
    (
      "loco/self_collisions",
      imagined_rewards.self_collisions,
      rewards.self_collision_target,
    ),
    ("loco/motion_quality", imagined_quality, None),
    ("loco/feet_air_time", imagined_rewards.feet_air_time, rewards.foot_contact_target),
  ):
    term = cfg.rewards[name]
    cfg.rewards[name] = imagined_rewards.WbcRewardTermCfg(
      func=term.func,
      weight=term.weight,
      params=term.params,
      imagined_func=imagined,
      binary_target_fn=target,
    )
  return cfg
