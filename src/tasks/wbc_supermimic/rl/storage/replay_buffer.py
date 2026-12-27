"""Time-major ring for consecutive simulator states and actions."""

import torch
from tensordict import TensorDict

from src.tasks.wbc.rl.utils.distributed import common_replay_mask


class ReplayBuffer:
  def __init__(self, capacity: int, required_horizon: int = 0):
    if capacity < 2:
      raise ValueError("Replay capacity must hold at least two rows.")
    self.capacity = capacity
    self.required_horizon = required_horizon
    self.steps = 0
    self.data: TensorDict | None = None

  def __len__(self) -> int:
    return min(self.steps, self.capacity)

  @torch.inference_mode(False)
  @torch.no_grad()
  def append(self, row: TensorDict) -> None:
    # The runner collects under inference_mode, but replay is for future training.
    if self.data is None:
      self.data = TensorDict(
        {
          key: value.new_empty((self.capacity, *value.shape))
          for key, value in row.items()
        },
        batch_size=(self.capacity, *row.batch_size),
        device=row.device,
      )
    self.data[self.steps % self.capacity] = row
    self.steps += 1

  def sample(
    self,
    horizon: int,
    batch_size: int,
    *,
    keys: tuple[str, ...] | None = None,
    batches: int | None = None,
  ) -> TensorDict | None:
    """Draw one [batch, horizon] window batch or a group of independent batches."""
    size = len(self)
    if size < horizon:
      return None
    assert self.data is not None
    device = self.data["done"].device
    shape = (batches or 1, 2 * batch_size)
    starts = torch.randint(size - horizon + 1, shape, device=device)
    envs = torch.randint(self.data.batch_size[1], shape, device=device)
    slots = (
      self.steps - size + starts[..., None] + torch.arange(horizon, device=device)
    ) % self.capacity
    # Only edges between rows matter, not the edge out of the final state.
    edges = (slots[..., :-1], envs[..., None])
    broken = self.data["done"][edges]
    if "pushed" in self.data.keys():
      broken |= self.data["pushed"][edges]
    valid = ~broken.any(dim=-1)
    # Compact once per group. Sample uniformly with replacement from each
    # batch's own valid proposals, gathering the large model inputs only once.
    keep = common_replay_mask(valid.any(1)).nonzero().flatten()
    if not len(keep):
      return None
    counts = valid[keep].cumsum(1)
    draws = torch.rand(len(keep), batch_size, device=device) * counts[:, -1:]
    choice = torch.searchsorted(counts, draws.long(), right=True)
    rows = (keep[:, None], choice)
    data = self.data if keys is None else self.data.select(*keys)
    windows = data[slots[rows], envs[rows].unsqueeze(-1)]
    return windows[0] if batches is None else windows

  def starts(self, batch_size: int, history_length: int) -> TensorDict | None:
    """Return start rows, environment IDs and oldest-to-newest proprio history."""
    if history_length < 1:
      raise ValueError("History length must be positive.")
    if self.data is None:
      return None
    size = len(self)
    base = self.steps - size
    device = self.data["done"].device
    horizon = self.required_horizon
    draws = 2 * batch_size if horizon else batch_size
    ages = torch.randint(size, (draws,), device=device)
    envs = torch.randint(self.data.batch_size[1], ages.shape, device=device)
    if horizon:
      pos = (base + ages) % self.capacity
      valid = (
        self.data["motion_t"][pos, envs] + horizon < self.data["motion_len"][pos, envs]
      )
      if not common_replay_mask(valid.any()):
        return None
      # Keep candidate order and cycle through valid starts for short batches.
      counts = valid.cumsum(0)
      draws = torch.arange(batch_size, device=device) % counts[-1]
      select = torch.searchsorted(counts, draws, right=True)
      ages, envs = ages[select], envs[select]
    history_ages = ages[:, None] + torch.arange(1 - history_length, 1, device=device)
    slots = (base + history_ages.clamp_min(0)) % self.capacity
    resets = (history_ages >= 0) & self.data["done"][slots, envs[:, None]]
    resets[:, -1] = False  # Done on the start row is an edge after its state.
    first = torch.where(resets, history_ages + 1, 0).amax(dim=1, keepdim=True)
    slots = (base + torch.maximum(history_ages, first)) % self.capacity
    # Transition labels train dynamics only. History includes the current reading.
    fields = self.data.exclude(
      "action", "done", "pushed", "proprio", "binary_targets", "ankle_qacc"
    )
    start = fields[slots[:, -1], envs]
    proprio = self.data["proprio"][slots, envs[:, None]]
    return start.set("history", proprio).set("env_id", envs)
