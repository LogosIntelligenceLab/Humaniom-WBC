"""Resolve simulation order to native entity/sensor tensor indices."""

import torch

from mjlab.utils.lab_api.string import resolve_matching_names


def cached_device_indices(owner, indices):
  """Cache fixed imagined indices during warmup to avoid host copies in a graph."""
  cache = getattr(owner, "device_index_cache", None)
  if cache is None or isinstance(indices, slice):
    return indices
  key = tuple(indices)
  if key not in cache:
    cache[key] = torch.tensor(key, dtype=torch.long, device=owner.device)
  return cache[key]


def find_sensor_bodies(
  asset, contact_sensor, body_names: str | list[str]
) -> tuple[list[int], list[str]]:
  """Select names in simulation order and map them to native indices."""
  _, body_names = find_bodies(asset, body_names)
  names = contact_sensor.primary_names
  body_ids = [names.index(name) for name in body_names]
  return body_ids, body_names


def find_joints(asset, joint_names: str | list[str]) -> tuple[list[int], list[str]]:
  """Select names in simulation order and map them to native indices."""
  _, joint_names = resolve_matching_names(joint_names, asset.cfg.joint_names_simulation)
  joint_ids = [asset.joint_names.index(name) for name in joint_names]
  return joint_ids, joint_names


def find_bodies(asset, body_names: str | list[str]) -> tuple[list[int], list[str]]:
  """Select names in simulation order and map them to native indices."""
  _, body_names = resolve_matching_names(body_names, asset.cfg.body_names_simulation)
  body_ids = [asset.body_names.index(name) for name in body_names]
  return body_ids, body_names


class _TensorView:
  """Compile-friendly attribute view for imagined MDP terms."""

  def __init__(self, **fields):
    for k, v in fields.items():
      setattr(self, k, v)
