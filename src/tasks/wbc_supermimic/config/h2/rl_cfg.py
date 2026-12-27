from src.tasks.wbc.config.common import runner_options
from src.tasks.wbc.config.h2.rl_cfg import HIP_KNEE_STD_SCALE
from src.tasks.wbc_supermimic.rl.config import SuperMimicRunnerCfg


def unitree_h2_wbc_supermimic_runner_cfg(
  *, sparse: bool = False
) -> SuperMimicRunnerCfg:
  return SuperMimicRunnerCfg(
    **runner_options("h2_wbc_supermimic", sparse), hip_knee_std_scale=HIP_KNEE_STD_SCALE
  )
