"""Reusable, versioned training caches."""

import os
import sys
from importlib.metadata import version
from pathlib import Path

from src import SRC_PATH

DEFAULT_CACHE_ROOT = SRC_PATH.resolve().parent / ".cache" / "compiled"
CACHE_DIRS = {
  "TORCHINDUCTOR_CACHE_DIR": "inductor",
  "TRITON_CACHE_DIR": "triton",
  "WARP_CACHE_PATH": "warp",
  "TORCH_EXTENSIONS_DIR": "extensions",
}


def configure_compiler_cache():
  """Share versioned build artifacts across training runs in this checkout."""
  root = os.environ.get("WBC_CACHE_ROOT") or os.environ.get("SUPERMIMIC_CACHE_ROOT")
  root = Path(root).expanduser().resolve() if root else DEFAULT_CACHE_ROOT
  runtime = (
    f"py{sys.version_info.major}.{sys.version_info.minor}"
    f"-torch{version('torch')}-triton{version('triton')}-warp{version('warp-lang')}"
  )
  paths = {}
  for variable, directory in CACHE_DIRS.items():
    path = Path(os.environ.get(variable, root / runtime / directory)).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(path)
    paths[variable] = str(path)
  return paths


def configure_training_compiler():
  """Configure SuperMimic training before any kernels are built.

  The entrypoint has already imported torch, so update its live config too.
  """
  disabled = [
    name
    for name in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE")
    if os.environ.get(name) == "1"
  ]
  if disabled:
    raise RuntimeError(
      f"Unset {', '.join(disabled)} and restart for compiled training, "
      "or set --agent.algorithm.compile False for eager training."
    )
  paths = configure_compiler_cache()
  os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
  os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "0"
  os.environ["TORCH_COMPILE_FORCE_DISABLE_CACHES"] = "0"
  os.environ["TORCH_COMPILE_DISABLE"] = "0"
  os.environ.pop("TORCHDYNAMO_SUPPRESS_ERRORS", None)
  import torch

  if torch._dynamo.config.disable:
    raise RuntimeError(
      "Torch was imported with compilation disabled; restart without that setting"
    )
  torch._dynamo.config.suppress_errors = False
  torch._dynamo.config.fail_on_recompile_limit_hit = True
  torch._inductor.config.fx_graph_cache = True
  torch._inductor.config.force_disable_caches = False
  return paths
