"""Register the same dense and sparse training recipes for every robot."""

from mjlab.tasks.registry import register_mjlab_task
from src.assets.robots import ROBOTS
from src.tasks.wbc.config.env_cfgs import wbc_env_cfg
from src.tasks.wbc.config.rl_cfg import wbc_ppo_runner_cfg
from src.tasks.wbc.rl.runners.on_policy_runner import OnPolicyRunner
from src.tasks.wbc_supermimic.config.env_cfgs import wbc_supermimic_env_cfg
from src.tasks.wbc_supermimic.config.rl_cfg import wbc_supermimic_runner_cfg


def _register_tasks():
  for robot in ROBOTS:
    vendor = "RoboParty" if robot == "rp1" else "Unitree"
    for suffix, build_env, build_runner in (
      ("", wbc_env_cfg, wbc_ppo_runner_cfg),
      ("-SuperMimic", wbc_supermimic_env_cfg, wbc_supermimic_runner_cfg),
    ):
      for sparse in (False, True):
        task_id = f"{vendor}-{robot.upper()}-WBC{suffix}" + (
          "-Sparse" if sparse else ""
        )
        env = build_env(robot=robot, sparse=sparse)
        register_mjlab_task(
          task_id=task_id,
          env_cfg=env,
          play_env_cfg=env,
          rl_cfg=build_runner(robot=robot, sparse=sparse),
          runner_cls=OnPolicyRunner,
        )
        yield task_id


TASKS = tuple(_register_tasks())
PPO_TASKS = tuple(t for t in TASKS if "SuperMimic" not in t)
SUPERMIMIC_TASKS = tuple(t for t in TASKS if "SuperMimic" in t)
