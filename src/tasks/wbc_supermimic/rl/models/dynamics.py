"""GenCoord dynamics for WBC SuperMimic."""

import torch
import torch.distributed as dist
from rsl_rl.modules import EmpiricalNormalization
from torch import nn
from torch.nn.functional import normalize

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul
from src.tasks.wbc.rl.utils.distributed import get_world_size


def gravity(quat: torch.Tensor) -> torch.Tensor:
  down = torch.zeros_like(quat[..., 1:])
  down[..., 2] = -1
  return quat_apply_inverse(quat, down)


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
  layers = []
  for width in hidden:
    layers.extend((nn.Linear(in_dim, width), nn.LayerNorm(width), nn.GELU()))
    in_dim = width
  return nn.Sequential(*layers, nn.Linear(in_dim, out_dim))


class RunningNormalization(EmpiricalNormalization):
  @torch.jit.unused
  def update(self, x):
    world = get_world_size()
    if world > 1:
      if not self.training or (self.until is not None and self.count >= self.until):
        return
      var, mean = torch.var_mean(x, dim=0, correction=0, keepdim=True)
      moments = torch.stack((mean, var + mean.square()))
      dist.all_reduce(moments)
      mean, second = (moments / world).unbind()
      var = (second - mean.square()).clamp_min(0.0)
      count = x.shape[0] * world
      self.count.add_(count)
      rate = count / self.count
      delta = mean - self._mean
      self._mean.add_(rate * delta)
      self._var.add_(rate * (var - self._var + delta * (mean - self._mean)))
      self._std.copy_(self._var.sqrt())
      return
    # CUDA Graphs keep reading the original buffer address between updates.
    std = self._std
    super().update(x)
    if std is not self._std:
      std.copy_(self._std)
      self._std = std


def split_state(state: torch.Tensor):
  joints = (state.shape[-1] - 13) // 2
  return state.split((3, 4, joints, 3, 3, joints), dim=-1)


def gencoord(state: torch.Tensor) -> torch.Tensor:
  pos, quat, q, v, w, dq = split_state(state)
  return torch.cat(
    (
      pos[..., 2:3],
      gravity(quat),
      quat_apply_inverse(quat, v),
      quat_apply_inverse(quat, w),
      q,
      dq,
    ),
    dim=-1,
  )


class Dynamics(nn.Module):
  """Predict velocity deltas and binary logits with one output layer."""

  def __init__(
    self,
    joints,
    context_dim,
    binary_dim,
    scale,
    offset,
    dt,
    decimation,
    hidden,
    qacc_dim=0,
  ):
    super().__init__()
    self.joints, self.dt = joints, dt
    self.binary_dim = binary_dim
    self.qacc_dim = qacc_dim
    self.pose_weight = (decimation + 1) / (2 * decimation)
    self.register_buffer("scale", scale.clone())
    self.register_buffer("offset", offset.clone())
    self.state_norm = RunningNormalization(10 + 2 * joints)
    self.action_norm = RunningNormalization(joints)
    self.net = mlp(
      10 + 3 * joints + context_dim, hidden, 6 + joints + binary_dim + qacc_dim
    )

  def forward(self, state, action, context):
    """Return the next state, contact logits and optional scaled qacc."""
    pos, quat, q, _, _, dq = split_state(state)
    rep = gencoord(state)
    action = self.action_norm(action * self.scale + self.offset)
    model_input = torch.cat((self.state_norm(rep), action, context), dim=-1)
    with torch.autocast("cuda", torch.bfloat16, enabled=state.is_cuda):
      output = self.net(model_input).float()
    dv, dw, ddq, labels = output.split(
      (3, 3, self.joints, self.binary_dim + self.qacc_dim), dim=-1
    )
    v, w = rep[..., 4:7], rep[..., 7:10]
    c = self.pose_weight
    pos = pos + quat_apply(quat, v + c * dv) * self.dt
    # Angular velocity is expressed in the old root frame. Right-compose the turn.
    omega = (w + c * dw) * self.dt
    angle = (omega.square().sum(dim=-1, keepdim=True) + 1e-8).sqrt() / 2
    turn = torch.cat((angle.cos(), 0.5 * torch.sinc(angle / torch.pi) * omega), dim=-1)
    return torch.cat(
      (
        pos,
        normalize(quat_mul(quat, turn), dim=-1),
        q + (dq + c * ddq) * self.dt,
        quat_apply(quat, v + dv),
        quat_apply(quat, w + dw),
        dq + ddq,
        labels,
      ),
      dim=-1,
    )

  @torch.no_grad()
  def observe(self, rep, action):
    self.state_norm.update(rep)
    self.action_norm.update(action * self.scale + self.offset)
