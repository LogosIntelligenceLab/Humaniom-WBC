from src.assets.robots import DEFAULT_ROBOT
from src.tasks.wbc.motion.config import MotionMixtureCfg
from src.tasks.wbc.wbc_env_cfg import WbcEnvCfg

from . import ROBOT_CONFIGS


def wbc_supermimic_env_cfg(
  motion: MotionMixtureCfg | None = None,
  *,
  robot: str = DEFAULT_ROBOT,
  sparse: bool = False,
) -> WbcEnvCfg:
  return ROBOT_CONFIGS[robot].env_cfg(motion, sparse=sparse)
