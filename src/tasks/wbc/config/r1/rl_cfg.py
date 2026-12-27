from src.tasks.wbc.config.common import runner_options
from src.tasks.wbc.rl.config import OnPolicyRunnerCfg


def unitree_r1_wbc_ppo_runner_cfg(*, sparse: bool = False) -> OnPolicyRunnerCfg:
  return OnPolicyRunnerCfg(**runner_options("r1_wbc", sparse))
