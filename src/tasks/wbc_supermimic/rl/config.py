"""SuperMimic defaults for motion tracking."""

from dataclasses import dataclass, field
from typing import Literal

from src.tasks.wbc.rl.config import OnPolicyRunnerCfg


@dataclass
class SuperMimicAlgorithmCfg:
  class_name: str = (
    "src.tasks.wbc_supermimic.rl.algorithms.supermimic.SuperMimicAlgorithm"
  )
  replay_capacity: int = 1000
  replay_ratio: int = 16
  wm_batches: int = 10
  wm_batch_size: int = 2048
  wm_horizon: int = 8
  wm_mirror: bool = True
  imagine_mirror: bool = True
  actor_mirror_weight: float = 0.1
  wm_mirror_weight: float = 0.1
  wm_learning_rate: float = 2e-4
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  policy_batch_size: int = 4096
  policy_horizon: int = 32
  full_horizon: bool = True
  policy_warmup_groups: int = 32
  compile: bool = True
  cuda_graph: bool = True
  actor_ema_decay: float | None = 0.995
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  gamma: float = 0.99
  lam: float = 0.95
  learning_rate: float = 3e-4
  actor_cosine_start: int = 6000
  actor_cosine_stop: int = 24000
  actor_lr_end: float | None = 3e-5
  max_grad_norm: float = 1.0
  train_amp_dtype: Literal["bf16"] | None = "bf16"


@dataclass
class SuperMimicRunnerCfg(OnPolicyRunnerCfg):
  algorithm: SuperMimicAlgorithmCfg = field(default_factory=SuperMimicAlgorithmCfg)
  num_steps_per_env: int = 1
  max_iterations: int = 24_000
  log_interval: int = 100
  experiment_name: str = "wbc_supermimic"
