"""Stage imagination references before the captured actor update."""

import torch

from src.tasks.wbc.mdp.utils import _TensorView
from src.tasks.wbc.motion.host_ranked import HostRankedDataset


class MotionWindow:
  def __init__(self, dataset: HostRankedDataset, future_steps, horizon):
    self.dataset = dataset
    # The first reward reads t, so all H+1 windows are centered at t-1 ... t+H-1.
    low, high = int(future_steps.min()), int(future_steps.max())
    self.span = torch.arange(low - 1, horizon + high, device=dataset.device)
    steps = torch.arange(horizon + 1, device=dataset.device)
    self.columns = future_steps - low + steps[:, None]

  def fetch(self, start):
    index = self.dataset.frame_indices(start["motion_id"], start["motion_t"], self.span)
    return self.dataset.fetch_frames(index)

  def at(self, frames, step):
    selected = frames.index_select(1, self.columns[step])
    return _TensorView(**self.dataset.unpack_frames(selected))
