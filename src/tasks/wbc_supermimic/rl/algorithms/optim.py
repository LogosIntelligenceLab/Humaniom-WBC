"""Actor learning rate schedule for imagined policy updates."""

import math


def actor_cosine_lr(step, start, stop, initial, final):
  """Use completed collection steps as the clock, independent of replay ratio."""
  if not 0 <= start < stop or not 0 <= final <= initial:
    raise ValueError("Invalid actor cosine schedule")
  if step <= start:
    return initial
  if step >= stop:
    return final
  phase = math.pi * (step - start) / (stop - start)
  return final + 0.5 * (initial - final) * (1 + math.cos(phase))
