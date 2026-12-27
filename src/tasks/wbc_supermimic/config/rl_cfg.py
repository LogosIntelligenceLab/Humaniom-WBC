from src.assets.robots import DEFAULT_ROBOT
from src.tasks.wbc_supermimic.rl.config import SuperMimicRunnerCfg

from . import ROBOT_CONFIGS


def wbc_supermimic_runner_cfg(
  *, robot: str = DEFAULT_ROBOT, sparse: bool = False
) -> SuperMimicRunnerCfg:
  return ROBOT_CONFIGS[robot].runner_cfg(sparse=sparse)
