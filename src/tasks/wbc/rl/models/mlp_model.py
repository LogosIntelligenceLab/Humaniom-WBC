"""RSL-RL MLPs with WBC LayerNorm and ONNX inputs."""

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.models.mlp_model import _OnnxMLPModel
from torch import nn

from ..modules.normalization import ObservationNormalizer


class LayerNormMLP(MLPModel):
  def __init__(self, *args, layer_norm="before", **kwargs):
    if kwargs.get("obs_normalization", False):
      raise ValueError("WBC uses reference VecNorm; leave obs_normalization=False")
    super().__init__(*args, **kwargs)
    if layer_norm not in {"before", "after", None}:
      raise ValueError(f"Unsupported layer_norm: {layer_norm}")
    # Reuse the native MLP's initialized linears. LayerNorm adds no RNG draws.
    layers = list(self.mlp)
    if layer_norm is not None:
      expanded = []
      for linear, activation in zip(layers[:-1:2], layers[1:-1:2], strict=True):
        norm = nn.LayerNorm(linear.out_features, device=linear.weight.device)
        expanded.extend(
          [linear, norm, activation]
          if layer_norm == "before"
          else [linear, activation, norm]
        )
      self.mlp = nn.Sequential(*expanded, layers[-1])
    self.obs_sizes = [args[0][key].shape[-1] for key in self.obs_groups]

  def update_parameters(self):
    """Reference ordering for optimizer groups and the gradient norm reduction."""
    hidden = list(self.mlp[:-1].parameters())
    if self.distribution is not None:
      hidden += list(self.distribution.parameters())
    return hidden + list(self.mlp[-1].parameters())

  def as_jit(self):
    raise NotImplementedError("WBC deployment uses as_onnx with frozen VecNorm")

  def as_onnx(self, verbose=False):
    return OnnxMLPModel(self, verbose)


class OnnxMLPModel(_OnnxMLPModel):
  """The evaluator supplies separate, unbatched observation groups."""

  def __init__(self, model, verbose=False):
    super().__init__(model, verbose)
    self.obs_groups = model.obs_groups
    self.obs_sizes = model.obs_sizes
    self.obs_normalizer = ObservationNormalizer(
      copy.deepcopy(model.normalizers), model.obs_groups, model.obs_sizes
    )

  def forward(self, *observations):
    return super().forward(torch.cat(observations, dim=-1))

  def get_dummy_inputs(self):
    return tuple(torch.zeros(size) for size in self.obs_sizes)

  @property
  def input_names(self):
    return self.obs_groups

  @property
  def output_names(self):
    return ["action"]
