"""Deployment metadata and inference for the shared tracking actor."""

from pathlib import Path

import torch
import yaml
from tensordict import TensorDict
from torch import nn

from .models.mlp_model import LayerNormMLP
from .modules.normalization import ObservationNormalizer, VecNorm


def deployment_config(env, policy) -> dict:
  """Record the deployed observation order without sampling or advancing RNG."""
  env = env.unwrapped
  asset = env.scene["robot"]
  command = env.command_manager.get_term("motion")
  action = env.action_manager.get_term("action")
  motion = {
    "future_steps": command.future_steps.tolist(),
    "body_names": list(
      dict.fromkeys((*command.tracking_body_names, *command.cfg.sparse_body_names))
    ),
    "joint_names": command.tracking_joint_names,
    "root_body_name": command.root_body_name,
    "anchor_body_name": command.anchor_body_name,
  }
  if env.cfg.robot_name != "g1" and "command" in policy.obs_groups:
    motion["heading"] = "twist"
  observations = {}
  for group in policy.obs_groups:
    observations[group] = {}
    for name, term in env.cfg.observations[group].terms.items():
      params = dict(term.params)
      selection = params.pop("asset_cfg", None)
      if selection is not None:
        for field in ("body_names", "joint_names"):
          if (names := getattr(selection, field)) is not None:
            params[field] = names
      target = term.func.__name__
      if group in ("sparse_command", "feedback"):
        target = target.removeprefix("wbc_")
        params.update(
          future_steps=motion["future_steps"],
          reference_mode="relocate",
          body_order="given",
        )
      # These are stable wire labels, never imported as Python modules.
      observations[group][name] = {"_target_": "mimic_lite." + target, **params}

  def gains(field):
    return {
      pattern: float(getattr(actuator.cfg, field))
      for actuator in asset.actuators
      for pattern in actuator.cfg.target_names_expr
    }

  return {
    "robot": env.cfg.robot_name,
    "observation": observations,
    "joint_names_simulation": asset.cfg.joint_names_simulation,
    "body_names_simulation": asset.cfg.body_names_simulation,
    "joint_kp": gains("stiffness"),
    "joint_kd": gains("damping"),
    "default_joint_pos": dict(
      zip(
        asset.joint_names, asset.data.default_joint_pos[0].cpu().tolist(), strict=True
      )
    ),
    "policy_joint_names": action.joint_names,
    "action_scale": action.action_scaling.cpu().tolist(),
    "motion": motion,
  }


def load_checkpoint_actor(checkpoint: Path, *, ema: bool = False):
  """Restore a Dense or Sparse actor on CPU."""
  state = torch.load(checkpoint, map_location="cpu", weights_only=True)
  if ema and ("actor_ema_state_dict" not in state or not state.get("ema_updates")):
    raise ValueError("This checkpoint has no updated EMA actor")
  weights = state["actor_ema_state_dict" if ema else "actor_state_dict"]
  infos = state["infos"]
  cfg = infos["runner_cfg"]
  deployment = infos["deployment"]
  # Checkpoints from older runs include local dataset paths, unused at inference.
  for field in ("motion_cfgs", "motion_path"):
    deployment["motion"].pop(field, None)
  obs = TensorDict(
    {key: torch.zeros(1, *shape) for key, shape in infos["obs_shapes"].items()}, [1]
  )
  actor_cfg = dict(cfg["actor"])
  # Always build the local implementation regardless of the saved class path.
  actor_cfg.pop("class_name")
  actor_cfg["distribution_cfg"] = {
    **actor_cfg["distribution_cfg"],
    "class_name": "src.tasks.wbc.rl.modules.distribution.ReparameterizedGaussian",
  }
  policy = LayerNormMLP(
    obs, cfg["obs_groups"], "actor", len(deployment["policy_joint_names"]), **actor_cfg
  )
  keys = sorted({k.split(".")[1] for k in weights if k.startswith("normalizers.")})
  policy.normalizers = nn.ModuleDict({k: VecNorm(obs[k].shape[-1:]) for k in keys})
  policy.load_state_dict(weights, strict=True)
  # The training wrapper clips before recording action history and applying PD.
  if (clip := cfg.get("clip_actions")) is not None:
    policy.mlp.append(nn.Hardtanh(-clip, clip))
  policy.obs_normalizer = ObservationNormalizer(
    policy.normalizers, policy.obs_groups, policy.obs_sizes
  )
  if list(policy.obs_groups) != list(deployment["observation"]):
    raise ValueError("Checkpoint and deployment observation groups disagree")
  return policy.eval(), infos


def export_actor(actor: LayerNormMLP, infos: dict, output_dir: Path) -> Path:
  model = actor.as_onnx().eval()
  output_dir.mkdir(parents=True, exist_ok=True)
  # Use the TorchScript exporter for a stable ONNX graph.
  torch.onnx.export(
    model,
    model.get_dummy_inputs(),
    output_dir / "policy.onnx",
    opset_version=18,
    input_names=model.input_names,
    output_names=model.output_names,
    dynamo=False,
  )
  config = output_dir / "policy.yaml"
  config.write_text(yaml.safe_dump(infos["deployment"], sort_keys=False))
  return config
