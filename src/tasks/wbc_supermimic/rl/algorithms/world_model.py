"""SuperMimic's supervised update with WBC actuator conditioning."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from mjlab.utils.lab_api.math import quat_conjugate, quat_mul
from src.tasks.wbc.rl.utils.distributed import average_gradients

from ..models.dynamics import gencoord, split_state
from .cuda_graph import CapturedUpdate

WINDOW_KEYS = ("state", "action", "context", "binary_targets")


def angle_squared(a, b):
  delta = quat_mul(a, quat_conjugate(b))
  # Stable derivatives even when the orientations match exactly.
  v = (delta[..., 1:].square().sum(-1) + 1e-12).sqrt()
  return (2 * torch.atan2(v, delta[..., 0].abs())).square()


def _optimize_step(loss, model, opts):
  for opt in opts:
    opt.zero_grad(set_to_none=True)
  loss.backward()
  average_gradients(model.parameters())
  norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
  # Runs before the optimizer writes parameters, including on CUDA graph replay.
  torch._assert_async(
    norm.isfinite() & loss.detach().isfinite(),
    "Non-finite world model loss or gradient",
  )
  for opt in opts:
    opt.step()


def world_model_loss(pred: torch.Tensor, target: torch.Tensor, state_dim: int):
  """Return the total, continuous and binary losses, in that order."""
  pos, quat, q, _, _, dq = split_state(pred[..., :state_dim])
  ref_pos, ref_quat, ref_q, _, _, ref_dq = split_state(target[..., :state_dim])
  # Bryson scaling of root position, root rotation and joint position/velocity.
  continuous_loss = (
    ((pos - ref_pos) / 0.01).square().sum(-1)
    + angle_squared(quat, ref_quat) / 0.02**2
    + ((q - ref_q) / 0.1).square().sum(-1)
    + ((dq - ref_dq) / 3.14).square().sum(-1)
  ).mean() / (6 + 2 * q.shape[-1])
  binary_loss = (
    F.binary_cross_entropy_with_logits(pred[..., state_dim:], target[..., state_dim:])
    if target.shape[-1] > state_dim
    else continuous_loss.new_zeros(())
  )
  return continuous_loss + 0.1 * binary_loss, continuous_loss, binary_loss


class WorldModelTrainer:
  mirror = None

  def __init__(self, dynamics, opts, cfg):
    self.cfg = cfg
    self.dynamics = dynamics
    self.window_keys = WINDOW_KEYS
    if getattr(dynamics, "qacc_dim", 0):
      self.window_keys += ("ankle_qacc",)
    self.opts = opts
    cuda = next(dynamics.parameters()).is_cuda
    graph = cfg["cuda_graph"] and cuda
    self.rollout_loss = (
      torch.compile(self._rollout_loss)
      if cfg["compile"] and cuda
      else self._rollout_loss
    )
    self.captured_update = CapturedUpdate(self._fit) if graph else None
    self.updates = 0

  @torch.inference_mode(False)
  @torch.no_grad()
  def observe(self, state, action):
    self.dynamics.observe(gencoord(state), action)

  def _rollout_loss(self, states, actions, context, binary_targets, ankle_qacc=None):
    state_dim = states.shape[-1]
    # The label on the source row describes the transition to the next state.
    target = torch.cat((states[:, 1:], binary_targets[:, :-1]), dim=-1)
    state = states[:, 0]
    weight = self.cfg.get("wm_mirror_weight", 0.0)
    if weight:
      # Pair the same H8 sequence with its reflection. Only the first half
      # uses labels, keeping the supervised batch and update budget fixed.
      state = torch.cat((state, self.mirror.state(state)))
      actions = torch.cat((actions, self.mirror.action(actions)))
      context = torch.cat((context, self.mirror.context(context)))
    predicted = []
    for action, control in zip(
      actions[:, :-1].unbind(dim=1), context[:, :-1].unbind(dim=1), strict=True
    ):
      prediction = self.dynamics(state, action, control)
      state = prediction[..., :state_dim]
      predicted.append(prediction)
    pred = torch.stack(predicted, dim=1)
    width = target.shape[-1]
    if weight:
      pred, paired = pred.chunk(2, dim=0)
      a = paired[..., :state_dim]
      b = self.mirror.state(pred[..., :state_dim])
      # Bryson state scales as in the supervised loss, plus base velocities.
      consistency = world_model_loss(a, b, state_dim)[1]
      delta = split_state(a - b)
      consistency = consistency + 0.1 * (
        delta[3].square().mean() + (delta[4] / 3.14).square().mean()
      )
      consistency = (
        consistency
        + 0.1
        * (
          paired[..., state_dim:width].sigmoid()
          - self.mirror.binary(pred[..., state_dim:width].sigmoid())
        )
        .square()
        .mean()
      )
      consistency = (
        consistency
        + (paired[..., width:] - self.mirror.ankle(pred[..., width:])).square().mean()
      )
    losses = world_model_loss(pred[..., :width], target, state_dim)
    if ankle_qacc is None:
      return losses
    # Keep signed accelerations outside the Bernoulli channels. The source
    # row contains the label for the action that produced the next state.
    mse = F.mse_loss(pred[..., width:], ankle_qacc[:, :-1] / 1000.0)
    if weight:
      return (
        losses[0] + mse + weight * consistency,
        losses[1],
        losses[2],
        mse,
        consistency,
      )
    return losses[0] + mse, losses[1], losses[2], mse

  def _fit(self, batches):
    losses = []
    for batch in batches:
      if self.cfg.get("wm_mirror", False):
        mask = torch.rand(len(batch["state"]), device=batch["state"].device) < 0.5
        batch = self.mirror.window(batch, mask)
      batch_losses = self.rollout_loss(
        batch["state"],
        batch["action"],
        batch["context"],
        batch["binary_targets"],
        batch.get("ankle_qacc", None),
      )
      _optimize_step(batch_losses[0], self.dynamics, self.opts)
      losses.append(torch.stack([loss.detach() for loss in batch_losses]))
    return torch.stack(losses).mean(dim=0)

  def fit_world_model(self, windows):
    """Fit one group of sampled windows, or return None if it is empty."""
    if windows is None:
      return None
    total_loss, continuous_loss, binary_loss, *aux = (
      self.captured_update(windows)
      if self.captured_update is not None and len(windows) == self.cfg["wm_batches"]
      else self._fit(windows)
    ).tolist()
    if not math.isfinite(total_loss):
      raise FloatingPointError("Non-finite SuperMimic world model loss")
    self.updates += len(windows)
    metrics = {
      "world_model/loss": total_loss,
      "world_model/continuous_loss": continuous_loss,
      "world_model/binary_loss": binary_loss,
    }
    if aux:
      metrics["world_model/ankle_qacc_rmse"] = 1000.0 * math.sqrt(aux[0])
    if len(aux) > 1:
      metrics["world_model/mirror_mse"] = aux[1]
    return metrics
