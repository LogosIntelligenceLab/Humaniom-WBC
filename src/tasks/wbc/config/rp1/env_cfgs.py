from src.tasks.wbc.motion.config import MotionMixtureCfg
from src.tasks.wbc.wbc_env_cfg import WbcEnvCfg

from ..common import make_robot_env


def roboparty_rp1_wbc_env_cfg(
  motion: MotionMixtureCfg | None = None, *, sparse: bool = False
) -> WbcEnvCfg:
  return make_robot_env("rp1", motion, sparse=sparse)
