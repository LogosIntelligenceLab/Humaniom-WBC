"""Load a checksum-verified Sparse initialization."""

import hashlib
from pathlib import Path

import torch

INITIAL_SHA256 = "d83d7886dada53d9d3251bc33aa64947c78ea497ba04a0fce8a86d596f0e0ee4"


def restore_sparse(algorithm, state, *, restore_gae=True):
  """Load model tensors in-place, leaving the native optimizer fresh."""
  actor = algorithm._raw_actor
  critic = algorithm._raw_critic
  groups = ("policy", "sparse_command", "feedback")
  if tuple(actor.obs_groups) != groups or tuple(critic.obs_groups) != (
    "priv",
    "policy",
    "command",
  ):
    raise ValueError(
      "Sparse initialization requires the matching actor and critic input order"
    )

  def convert(source, prefixes):
    result = {}
    for name, value in source.items():
      for prefix, replacement in prefixes.items():
        if name.startswith(prefix):
          result[replacement + name[len(prefix) :]] = value
          break
      else:
        raise ValueError(f"Unexpected Sparse tensor {name}")
    return result

  # The extra sparse input packer shifts the two TorchRL module indices.
  mlp_index = 2
  weights = convert(
    state["actor"],
    {
      f"module.0.module.{mlp_index}.module.": "mlp.",
      f"module.0.module.{mlp_index + 1}.module.actor_mean.": "mlp.9.",
      f"module.0.module.{mlp_index + 1}.module.actor_std": "distribution.std_param",
    },
  )
  weights.update({f"normalizers.{k}": v for k, v in state["vecnorms"].items()})
  actor.load_state_dict(weights, strict=True)
  critic.load_state_dict(
    convert(
      state["critic"],
      {
        "module.1.module.0.": "mlp.",
        "module.1.module.1.": "mlp.9.",
      },
    ),
    strict=True,
  )
  if restore_gae:
    algorithm.gae.load_state_dict(state["gae"], strict=True)


def load_sparse_initial(algorithm, path: Path, *, restore_gae=True):
  with path.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != INITIAL_SHA256:
      raise ValueError(f"Unexpected Sparse initialization SHA256: {digest}")
    stream.seek(0)
    state = torch.load(stream, weights_only=True, map_location="cpu")
  restore_sparse(algorithm, state, restore_gae=restore_gae)
  print(f"[WBC] Restored Sparse weights and moments, SHA256={digest}", flush=True)
