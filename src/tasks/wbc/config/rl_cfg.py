from src.assets.robots import DEFAULT_ROBOT
from src.tasks.wbc.rl.config import OnPolicyRunnerCfg

from . import ROBOT_CONFIGS
from .common import observation_groups as observation_groups


def wbc_ppo_runner_cfg(
  *, robot: str = DEFAULT_ROBOT, sparse: bool = False
) -> OnPolicyRunnerCfg:
  return ROBOT_CONFIGS[robot].runner_cfg(sparse=sparse)
