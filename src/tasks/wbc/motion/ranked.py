"""Load a precomputed FP16 motion shard for the current worker."""

import hashlib
import json
import math
import os
from pathlib import Path

import torch

from src.assets.robots import DEFAULT_ROBOT

from .dataset import MotionSource
from .host_ranked import HostRankedDataset


def load_ranked_motion(
  pattern: str,
  configs,
  *,
  target_fps: int,
  num_envs: int,
  body_names: list[str],
  joint_names: list[str],
  robot: str = DEFAULT_ROBOT,
) -> HostRankedDataset:
  rank = int(os.environ.get("RANK", "0"))
  world = int(os.environ.get("WORLD_SIZE", "1"))
  if world > 1 and "{rank}" not in pattern:
    raise ValueError("Distributed motion-rank-manifest must contain {rank}")
  path = Path(pattern.replace("{rank}", str(rank)))
  manifest = json.loads(path.read_text())
  override = os.environ.get("WBC_DATA_ROOT")
  if override:
    # Releases can share block names, file sizes and clip boundaries.
    other = Path(override).expanduser() / f"rank{manifest['rank']}.json"
    if other.is_file() and json.loads(other.read_text()) != manifest:
      raise ValueError(f"WBC_DATA_ROOT points to a different motion manifest: {other}")
  if world > 1 and rank != manifest["rank"]:
    raise ValueError(f"Expected {path} for rank {rank}")
  if target_fps != manifest["fps"]:
    raise ValueError(f"Unexpected motion rate in {path}")
  if "robot" in manifest and manifest["robot"] != robot:
    raise ValueError(f"Expected {robot} motion in {path}")
  bodies, joints = manifest["body_names"], manifest.get("joint_names")
  if joints != list(joint_names):
    raise ValueError(f"Unexpected {robot} joint order in {path}")
  if not set(body_names) <= set(bodies):
    raise ValueError(f"Missing requested robot bodies in {path}")
  if not {cfg.name for cfg in configs} <= manifest["units"].keys():
    raise ValueError(f"Motion sources do not match {path}")
  shapes = {
    "body_pos_w": (len(bodies), 3),
    "body_lin_vel_w": (len(bodies), 3),
    "body_quat_w": (len(bodies), 4),
    "body_ang_vel_w": (len(bodies), 3),
    "joint_pos": (len(joints),),
    "joint_vel": (len(joints),),
  }
  datasets = []
  for cfg in configs:
    unit = manifest["units"][cfg.name]
    folder = Path(override or cfg.path).expanduser() / unit["id"]
    if not folder.is_dir():
      raise FileNotFoundError(
        f"Missing {folder}. Import the motion cache or set WBC_DATA_ROOT (docs/data.md)."
      )
    raw = (folder / "ends.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != unit["ends_sha256"]:
      raise ValueError(f"Changed motion boundaries in {folder}")
    ends = torch.frombuffer(bytearray(raw), dtype=torch.long)
    spans = unit.get("source_ranges", [(0, unit["frames"])])
    previous = total = 0
    for lo, hi in spans:
      if not previous <= lo < hi <= unit["frames"]:
        raise ValueError(f"Invalid source ranges in {folder}")
      total += hi - lo
      previous = hi
    if (
      len(ends) != unit["motions"]
      or int(ends[-1]) != total
      or int(ends[0]) <= 0
      or (ends[1:] <= ends[:-1]).any()
    ):
      raise ValueError(f"Incorrect motion boundaries in {folder}")
    fields = {}
    for name, shape in shapes.items():
      count = unit["frames"] * math.prod(shape)
      field_path = folder / f"{name}.memmap"
      if field_path.stat().st_size != count * 2:
        raise ValueError(f"Unexpected file size for {field_path}")
      fields[name] = torch.from_file(
        str(field_path), size=count, dtype=torch.float16
      ).view(-1, *shape)
    datasets.append(MotionSource(bodies, joints, ends, fields, spans))
  return HostRankedDataset(motion_cfgs=configs, datasets=datasets, num_envs=num_envs)
