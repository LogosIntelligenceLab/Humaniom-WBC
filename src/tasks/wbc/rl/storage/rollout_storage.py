# MIT License
#
# Copyright (c) 2023 Botian Xu, Tsinghua University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict


def make_batch(tensordict: TensorDict, num_minibatches: int, indices=None):
  flat = tensordict.reshape(-1)
  size = len(flat) if indices is None else len(indices)
  order = torch.randperm(size, device=flat.device)
  if indices is not None:
    order = indices[order]
  for batch in order.tensor_split(num_minibatches):
    yield flat[batch]


class GroupedRolloutStorage(RolloutStorage):
  """Use native transition storage; retain grouped rewards and reset masks."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    # Keep the step-major API but write into the PPO batch layout directly.
    for key, x in self.observations.items():
      self.observations[key] = x.transpose(0, 1).contiguous().transpose(0, 1)
    self.next_data = None

  def add_transition(self, transition, next_data):
    index = self.step
    super().add_transition(transition)
    next_data = next_data.select("reward", "done", "terminated", "discount")
    if self.next_data is None:
      self.next_data = (
        next_data.unsqueeze(1)
        .expand(self.num_envs, self.num_transitions_per_env)
        .clone()
      )
    self.next_data[:, index] = next_data

  def batch(self):
    data = self.observations.transpose(0, 1).contiguous()
    for key, value in (
      ("action", self.actions),
      ("action_log_prob", self.actions_log_prob.squeeze(-1)),
      ("loc", self.distribution_params[0]),
      ("scale", self.distribution_params[1]),
    ):
      data[key] = value.transpose(0, 1).contiguous()
    # GAE replaces grouped rewards and adds next values to this batch.
    data["next"] = self.next_data.copy()
    return data
