"""Motion source paths default to the project root for both trainers."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src import SRC_PATH

MJLAB_LAYOUTS = {"mjlab_g1": "g1", "mjlab_rp1": "rp1"}
PROJECT_ROOT = SRC_PATH.resolve().parent


@dataclass
class MotionSourceCfg:
  name: str
  path: str
  weight: float
  fps: float | None = None
  shard: bool = False
  layout: str | None = None


@dataclass
class MotionMixtureCfg:
  sources: dict[str, MotionSourceCfg] = field(default_factory=dict)


def load_motion_config(path: Path) -> MotionMixtureCfg:
  path = path.expanduser().resolve()
  raw = yaml.safe_load(path.read_text())
  if not isinstance(raw, dict) or set(raw) != {"sources"}:
    raise ValueError("Motion config must contain a 'sources' mapping.")
  motion_cfgs = raw["sources"]
  if not isinstance(motion_cfgs, dict) or not motion_cfgs:
    raise ValueError("Expected at least one motion source")
  result = MotionMixtureCfg()
  for name, raw in motion_cfgs.items():
    if not isinstance(name, str) or not name.strip() or not isinstance(raw, dict):
      raise ValueError(f"Invalid motion source {name!r}")
    if (
      not {"path", "weight"}
      <= raw.keys()
      <= {"path", "weight", "fps", "shard", "layout"}
    ):
      raise ValueError(
        f"Invalid motion config keys for {name} (require path and weight)"
      )
    if not isinstance(raw["path"], str) or not raw["path"].strip():
      raise ValueError(f"Empty motion path for {name}")
    if not isinstance(raw.get("shard", False), bool):
      raise ValueError(f"Expected boolean shard option for {name}")
    if raw.get("layout") not in (None, *MJLAB_LAYOUTS):
      raise ValueError(f"Unsupported motion layout for {name}: {raw['layout']}")
    for key in ("weight", "fps"):
      v = raw.get(key)
      if key == "fps" and v is None:
        continue
      if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"Expected a finite positive {key} for {name}")

    # Check before Path normalizes away the explicit "./" prefix.
    source = raw["path"]
    base = path.parent if source.partition("/")[0] in (".", "..") else PROJECT_ROOT
    raw["path"] = str((base / Path(source).expanduser()).resolve())
    result.sources[name] = MotionSourceCfg(name=name, **raw)
  return result
