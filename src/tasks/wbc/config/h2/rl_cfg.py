from src.tasks.wbc.config.common import runner_options
from src.tasks.wbc.rl.config import OnPolicyRunnerCfg

HIP_KNEE_STD_SCALE = 0.5


def unitree_h2_wbc_ppo_runner_cfg(*, sparse: bool = False) -> OnPolicyRunnerCfg:
  return OnPolicyRunnerCfg(
    **runner_options("h2_wbc", sparse), hip_knee_std_scale=HIP_KNEE_STD_SCALE
  )
