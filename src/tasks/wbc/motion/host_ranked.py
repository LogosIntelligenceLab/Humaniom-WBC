"""Keep the FP16 table in RAM and sample frames on the training device."""

import logging
import math
from dataclasses import dataclass

import torch

from .dataset import MotionData, MotionSource
from .multi_dataset import _FLOAT_MOTION_DATA_FIELD_NAMES


@dataclass
class MotionSample:
  motion_id: torch.Tensor
  motion_len: torch.Tensor
  start_t: torch.Tensor


class HostRankedDataset:
  """Share one table between real rollouts and prefetched imagined trajectories."""

  cuda_graph_safe = False

  def __init__(self, *, motion_cfgs, datasets: list[MotionSource], num_envs: int):
    if num_envs < 1 or not datasets or len(motion_cfgs) != len(datasets):
      raise ValueError(
        "Expected one dataset per motion source and a positive env count"
      )
    self.source_names = [cfg.name for cfg in motion_cfgs]
    self.body_names = datasets[0].body_names
    self.joint_names = datasets[0].joint_names
    fields = _FLOAT_MOTION_DATA_FIELD_NAMES
    self.shapes = [datasets[0].fields[k].shape[1:] for k in fields]
    self.widths = [math.prod(s) for s in self.shapes]
    self.num_envs = num_envs
    self.num_steps = sum(int(d.ends[-1]) for d in datasets)
    self.frames = torch.empty(
      self.num_steps, sum(self.widths), device="cpu", dtype=torch.float16
    )
    ends = []
    offset = 0
    for ds in datasets:
      if ds.body_names != self.body_names or ds.joint_names != self.joint_names:
        raise ValueError("Body and joint order must match across sources")
      ends.append(ds.ends + offset)
      for lo, hi in ds.source_ranges or [(0, int(ds.ends[-1]))]:
        for i in range(lo, hi, 65536):
          end = min(i + 65536, hi)
          torch.cat(
            [ds.fields[k][i:end].flatten(1) for k in fields],
            dim=1,
            out=self.frames[offset : offset + end - i],
          )
          offset += end - i
    weights = torch.tensor([float(cfg.weight) for cfg in motion_cfgs])
    self.probs = weights / weights.sum()
    self.ends = torch.cat(ends)
    self.starts = torch.cat((self.ends.new_zeros(1), self.ends[:-1]))
    self.lengths = self.ends - self.starts
    self.num_motions = len(self.ends)
    self.route_ends = torch.tensor([len(d.ends) for d in datasets]).cumsum(0)
    self.route_offsets = torch.cat((self.route_ends.new_zeros(1), self.route_ends[:-1]))
    self.source_ids = torch.full((num_envs,), -1, dtype=torch.long)
    self.motion_ids = torch.full_like(self.source_ids, -1)
    self.sample_ends = self.ends
    self._unsafe = (
      torch.cat([ds.unsafe for ds in datasets])
      if all(ds.unsafe is not None for ds in datasets)
      else None
    )
    self.to("cpu")

  def _screen_cache(self, pelvis, fps):
    """Legacy FP16 shards lack original qpos. Reject only unambiguous violations."""
    unsafe = torch.zeros(self.num_motions, dtype=torch.bool)
    rounding = torch.finfo(torch.float16).eps / 2
    for offset in range(0, self.num_steps, 65536):
      # One overlapping frame keeps the difference at the chunk boundary.
      begin = max(0, offset - 1)
      rows = self.frames[begin : offset + 65536]
      fields = self.unpack_frames(rows, as_float=False)
      angular = fields["body_ang_vel_w"][:, pelvis].float()
      bad = (
        ~torch.isfinite(rows.abs().amax(1))
        | (fields["joint_vel"].abs().amax(1) > 50)
        | (angular.norm(dim=1) > 40 * (1 + rounding))
        | (fields["body_pos_w"][:, :, 2].amin(1) < -0.08)
      )
      unsafe[
        torch.bucketize(bad.nonzero().flatten() + begin, self.ends, right=True)
      ] = True

      # Bound the displacement error of both rounded positions, including
      # subnormals. Never compare the first frame to the preceding clip.
      pos = fields["body_pos_w"][:, pelvis].float()
      error = (pos[1:].abs() + pos[:-1].abs()) * rounding + 2**-24
      distance = (pos.diff(dim=0).abs() - error).clamp_min_(0).norm(dim=1)
      fast = (distance > 25 / fps).nonzero().flatten() + begin + 1
      ids = torch.bucketize(fast, self.ends, right=True)
      unsafe[ids[fast != self.starts[ids]]] = True
    return unsafe

  def screen(self, root: str, fps: int = 50):
    """Quarantine whole clips without renumbering the original frame table."""
    unsafe = self._unsafe
    if unsafe is None:
      unsafe = self._screen_cache(self.body_names.index(root), fps)
    if not unsafe.any():
      return
    for name, lo, hi in zip(
      self.source_names, self.route_offsets, self.route_ends, strict=True
    ):
      excluded = unsafe[lo:hi].nonzero().flatten()
      if len(excluded) == hi - lo:
        raise ValueError(f"No safe motions in {name}")
      if len(excluded):
        logging.warning(
          "Excluded %d unsafe motions in %s, first IDs %s",
          len(excluded),
          name,
          excluded[:10].tolist(),
        )
    self.sample_ends = self.lengths.masked_fill(unsafe, 0).cumsum(0)

  def to(self, device):
    self.device = torch.device(device)
    self._cache = None
    for name in (
      "starts",
      "ends",
      "sample_ends",
      "lengths",
      "probs",
      "route_ends",
      "route_offsets",
      "source_ids",
      "motion_ids",
    ):
      setattr(self, name, getattr(self, name).to(device))
    return self

  def sample_motion(self, env_ids, *, terminated_t, rewind_mask, rewind_steps):
    """Draw twice per reset, including rows which later rewind."""
    if not len(env_ids):
      return MotionSample(env_ids, env_ids, env_ids)
    previous = self.motion_ids[env_ids]
    rewind = rewind_mask & (previous >= 0)
    sources = torch.multinomial(self.probs, len(env_ids), replacement=True)
    sources = torch.where(rewind, self.source_ids[env_ids], sources)
    high = self.sample_ends[self.route_ends[sources] - 1]
    low = torch.where(
      sources == 0, 0, self.sample_ends[self.route_offsets[sources] - 1]
    )
    # Float64 makes all frames reachable for sources exceeding 2**24 frames.
    u = torch.rand(len(env_ids), dtype=torch.float64, device=self.device)
    frames = (low + (u * (high - low)).long()).minimum(high - 1)
    ids = torch.bucketize(frames, self.sample_ends, right=True)
    start = torch.where(
      rewind,
      (terminated_t - rewind_steps).clamp_min(0),
      frames - self.sample_ends[ids] + self.lengths[ids],
    )
    ids = torch.where(rewind, previous, ids)
    self.source_ids[env_ids] = sources
    self.motion_ids[env_ids] = ids
    return MotionSample(ids, self.lengths[ids], start)

  def fetch_frames(self, index):
    host = torch.empty(
      index.numel(),
      self.frames.shape[1],
      dtype=self.frames.dtype,
      device="cpu",
      pin_memory=self.device.type == "cuda",
    )
    torch.index_select(self.frames, 0, index.flatten().cpu(), out=host)
    return host.to(self.device, non_blocking=True).view(
      *index.shape, self.frames.shape[1]
    )

  def frame_indices(self, ids, starts, steps):
    begin = self.starts[ids, None]
    return (begin + starts[:, None] + steps).clamp(
      min=begin, max=self.ends[ids, None] - 1
    )

  def unpack_frames(self, frames, *, as_float=True):
    parts = (frames.float() if as_float else frames).split(self.widths, -1)
    return {
      k: x.view(*frames.shape[:-1], *shape)
      for k, x, shape in zip(
        _FLOAT_MOTION_DATA_FIELD_NAMES, parts, self.shapes, strict=True
      )
    }

  def get_slice(self, motion_ids, starts, steps, *, cache=False):
    ids, starts, steps = (
      x.to(self.device, torch.long) for x in (motion_ids, starts, steps)
    )
    begin = self.starts[ids, None]
    index = self.frame_indices(ids, starts, steps)
    if cache:
      # Cache a dense window, including lags missing from the sparse observations.
      # Ring keys are absolute frame numbers, so resets need no notifications.
      if self._cache is None or self._cache[0] is not steps:
        low, high = int(steps.min()), int(steps.max())
        width = high - low + 1
        keys = torch.full((len(ids), width), -1, dtype=torch.long, device=self.device)
        rows = torch.empty(
          len(ids),
          width,
          self.frames.shape[1],
          dtype=self.frames.dtype,
          device=self.device,
        )
        self._cache = (
          steps,
          keys,
          rows,
          torch.arange(low, high + 1, device=self.device),
        )
      _, keys, rows, span = self._cache
      wanted = self.frame_indices(ids, starts, span)
      slots = wanted % len(span)
      missing = keys.gather(1, slots) != wanted
      # Clamped repeats target the same slot. Write each destination once.
      missing[:, 1:] &= wanted[:, 1:] != wanted[:, :-1]
      env, col = missing.nonzero(as_tuple=True)
      new = wanted[env, col]
      slot = slots[env, col]
      rows[env, slot] = self.fetch_frames(new)
      keys[env, slot] = new
      at = index % len(span)
      values = rows[torch.arange(len(ids), device=self.device)[:, None], at]
    else:
      values = self.fetch_frames(index)
    sources = torch.bucketize(ids, self.route_ends, right=True)
    return MotionData(
      # Partial resets assign to this TensorDict in place. Each column must
      # have its own storage even when every frame has the same motion ID.
      motion_id=(ids - self.route_offsets[sources])[:, None].expand_as(index).clone(),
      step=index - begin,
      **self.unpack_frames(values),
      batch_size=index.shape,
      device=self.device,
    )
