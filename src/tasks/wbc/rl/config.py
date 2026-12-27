"""Native mjlab configuration, extended only for the WBC update rules."""

from dataclasses import dataclass, field
from typing import Literal

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class ModelCfg(RslRlModelCfg):
  class_name: str = "src.tasks.wbc.rl.models.mlp_model.LayerNormMLP"
  activation: str = "mish"
  layer_norm: Literal["before", "after"] | None = "before"


@dataclass
class GroupedPpoCfg(RslRlPpoAlgorithmCfg):
  class_name: str = "src.tasks.wbc.rl.algorithms.ppo.GroupedPPO"
  num_mini_batches: int = 8
  learning_rate: float = 3e-4
  entropy_coef: float = 0.01
  max_grad_norm: float = 4.0
  use_clipped_value_loss: bool = False
  optimizer: Literal["muon"] = "muon"
  desired_kl_end: float | None = 0.01
  epoch_kl_early_stop: bool = True
  kl_lr_high_threshold_ratio: float = 2.0
  entropy_coef_end: float = 0.01
  entropy_decay_start: float = 0.75
  entropy_decay_end: float = 1.0
  ddp_bucket_cap_mb: float = 4.0
  ddp_gradient_as_bucket_view: bool = True
  value_chunk_size: int | None = 65536
  train_amp_dtype: Literal["bf16"] | None = "bf16"


@dataclass
class OnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
  class_name: str = "src.tasks.wbc.rl.runners.on_policy_runner.OnPolicyRunner"
  actor: ModelCfg = field(
    default_factory=lambda: ModelCfg(
      hidden_dims=(1024, 1024, 1024),
      distribution_cfg={
        "class_name": "src.tasks.wbc.rl.modules.distribution.ReparameterizedGaussian",
        "init_std": 1.0,
      },
    )
  )
  critic: ModelCfg = field(
    default_factory=lambda: ModelCfg(hidden_dims=(1024, 512, 512))
  )
  algorithm: GroupedPpoCfg = field(default_factory=GroupedPpoCfg)
  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {
      "actor": ("policy", "command", "feedback"),
      "critic": ("priv", "policy", "command"),
    }
  )
  num_steps_per_env: int = 32
  seed: int = 0
  max_iterations: int = 4_000
  save_interval: int = 1000
  log_interval: int = 1
  load_checkpoint: str = r"checkpoint_latest\.pt$"
  experiment_name: str = "wbc"
  logger: Literal["tensorboard", "wandb"] = "tensorboard"
  upload_model: bool = False
  sparse_initial: str | None = None
  hip_knee_std_scale: float = 1.0
