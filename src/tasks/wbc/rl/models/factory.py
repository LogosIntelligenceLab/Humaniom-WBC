"""Materialize identical policy networks for either learner."""

import copy
import math

import torch
from rsl_rl.utils import resolve_callable
from torch import nn

from ..modules.normalization import VecNorm


def make_models(obs, env, cfg, device, *, sync_batch: bool):
  with torch.device(device):
    models = []
    for role, output_dim in (
      ("actor", env.num_actions),
      ("critic", len(env.cfg.reward_groups)),
    ):
      model_cfg = copy.deepcopy(cfg[role])
      model_class = resolve_callable(model_cfg.pop("class_name"))
      # Mjlab strips optional model settings before entering this factory.
      model = model_class(obs, cfg["obs_groups"], role, output_dim, **model_cfg)
      model(obs)  # deterministic materialization; no action sampling here
      models.append(model)
    for model in models:
      for module in model.modules():
        if isinstance(module, nn.Linear):
          nn.init.orthogonal_(module.weight, 0.01)
          nn.init.zeros_(module.bias)
    # Initialize exploration in policy order. Loading a checkpoint restores its std.
    scale = cfg.get("hip_knee_std_scale", 1.0)
    if not math.isfinite(scale) or scale <= 0:
      raise ValueError("hip_knee_std_scale must be finite and positive")
    if scale != 1:
      names = env.unwrapped.action_manager.get_term("action").joint_names
      std = models[0].distribution.std_param
      with torch.no_grad():
        std.mul_(
          std.new_tensor(
            [scale if "_hip_" in n or "_knee_" in n else 1.0 for n in names]
          )
        )
    keys = sorted(set(sum((list(v) for v in cfg["obs_groups"].values()), [])))
    models[0].normalizers = nn.ModuleDict(
      {key: VecNorm(obs[key].shape[-1:], sync_batch=sync_batch) for key in keys}
    )
  return models
