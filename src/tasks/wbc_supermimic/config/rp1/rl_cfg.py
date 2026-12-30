from src.tasks.wbc.config.common import runner_options
from src.tasks.wbc.config.rp1.rl_cfg import INITIAL_ACTION_STD
from src.tasks.wbc_supermimic.rl.config import SuperMimicRunnerCfg


def roboparty_rp1_wbc_supermimic_runner_cfg(
  *, sparse: bool = False
) -> SuperMimicRunnerCfg:
  cfg = SuperMimicRunnerCfg(**runner_options("rp1_wbc_supermimic", sparse))
  cfg.actor.distribution_cfg["init_std"] = INITIAL_ACTION_STD
  return cfg
