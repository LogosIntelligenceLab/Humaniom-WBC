"""Source validation and loading for user-provided robot clips."""

import os
from pathlib import Path

from src.assets.robots import DEFAULT_ROBOT

from .dataset import load_clips

_FLOAT_MOTION_DATA_FIELD_NAMES = (
  "body_pos_w",
  "body_lin_vel_w",
  "body_quat_w",
  "body_ang_vel_w",
  "joint_pos",
  "joint_vel",
)


def load_motion_dataset_collection(
  motion_cfgs,
  *,
  target_fps: int,
  num_envs: int,
  body_names,
  joint_names,
  robot: str = DEFAULT_ROBOT,
):
  from .host_ranked import HostRankedDataset

  rank, size = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
  datasets = []
  for cfg in motion_cfgs:
    path = Path(cfg.path)
    paths = [path] if path.is_file() else sorted(path.rglob("*.npz"))
    if cfg.shard:
      paths = paths[rank::size]
    if not paths:
      raise FileNotFoundError(f"No NPZ clips for rank {rank} in {path}")
    datasets.append(
      load_clips(
        paths,
        target_fps=target_fps,
        body_names=body_names,
        joint_names=joint_names,
        source_fps=cfg.fps,
        layout=cfg.layout,
        robot=robot,
      )
    )
  return HostRankedDataset(
    motion_cfgs=motion_cfgs, datasets=datasets, num_envs=num_envs
  )
