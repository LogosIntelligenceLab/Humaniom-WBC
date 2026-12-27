from src.tasks.wbc.config.common import runner_options
from src.tasks.wbc_supermimic.rl.config import SuperMimicRunnerCfg


def unitree_r1_wbc_supermimic_runner_cfg(
  *, sparse: bool = False
) -> SuperMimicRunnerCfg:
  return SuperMimicRunnerCfg(**runner_options("r1_wbc_supermimic", sparse))
