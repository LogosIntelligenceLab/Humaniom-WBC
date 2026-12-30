from src.tasks.wbc.config.common import runner_options
from src.tasks.wbc.rl.config import OnPolicyRunnerCfg

INITIAL_ACTION_STD = 0.5


def roboparty_rp1_wbc_ppo_runner_cfg(*, sparse: bool = False) -> OnPolicyRunnerCfg:
  cfg = OnPolicyRunnerCfg(**runner_options("rp1_wbc", sparse))
  cfg.actor.distribution_cfg["init_std"] = INITIAL_ACTION_STD
  return cfg
