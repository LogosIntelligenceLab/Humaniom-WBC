from src.tasks.wbc.config.g1.env_cfgs import unitree_g1_wbc_env_cfg
from src.tasks.wbc.motion.config import MotionMixtureCfg
from src.tasks.wbc.wbc_env_cfg import WbcEnvCfg

from ..common import with_supermimic


def unitree_g1_wbc_supermimic_env_cfg(
  motion: MotionMixtureCfg | None = None, *, sparse: bool = False
) -> WbcEnvCfg:
  return with_supermimic(unitree_g1_wbc_env_cfg(motion, sparse=sparse))
