"""Score a predicted WBC transition with the real reward term configuration."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch

from mjlab.managers import RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply
from src.tasks.wbc.mdp import pelvis_xy, rewards, terminations
from src.tasks.wbc.mdp.transforms import (
  _compute_current_tracking_state,
  _compute_tracking_errors,
)
from src.tasks.wbc.mdp.utils import _TensorView

from ..rl.models.dynamics import split_state
from ..rl.models.forward_kinematics import ForwardKinematics


@dataclass(kw_only=True)
class WbcRewardTermCfg(RewardTermCfg):
  # Stateless terms already work with a tensor-backed environment view.
  imagined_func: Callable | None = None
  # Read the resolved term's bool [num_envs, width] labels. The imagined
  # function then receives the corresponding probabilities as argument three.
  binary_target_fn: Callable[[rewards.ManagerTermBase], torch.Tensor] | None = None


class Kinematics(NamedTuple):
  position: torch.Tensor
  orientation: torch.Tensor
  linear: torch.Tensor  # MuJoCo cvel, about the root subtree COM.
  angular: torch.Tensor
  joint_pos: torch.Tensor
  joint_vel: torch.Tensor


def windowed_root_displacement(inputs, term):
  i = term.body_indices_tracking[0]
  error = inputs.tracking_position[:, i] - inputs.reference_position[:, i]
  xy = (error[:, :2] - inputs.start["root_past_error"]).norm(dim=-1)
  return term.score(rewards.root_displacement_error(xy, error[:, 2]))


def self_collisions(inputs, term, prediction):
  return prediction.squeeze(-1)


def motion_quality(inputs, term):
  return term.score(
    inputs.start["ankle_qacc"],
    inputs.ref_body_pos,
    inputs.ref_body_quat,
    inputs.body.position[:, term.rows],
    inputs.body.orientation[:, term.rows],
    inputs.origin,
  )


def _feet_elapsed(body, start, term):
  height = rewards.foot_height(term, body.position)
  return start["air_time"] + term.air_time_increment(term.height_ratio(height))


def feet_air_time(inputs, term, prediction):
  first_contact = (1.0 - inputs.start["foot_contact"].to(prediction.dtype)) * prediction
  return term.score(inputs.air_time, first_contact)


def pelvis_transition(pos, quat, ref_pos, ref_quat, in_motion):
  """At the reference boundary, bootstrap only the surviving probability mass."""
  height = (pos[:, 2] - ref_pos[:, 2]).abs()
  tilt = 2 * (quat[:, 1:3].square().sum(-1) - ref_quat[:, 1:3].square().sum(-1)).abs()
  error = torch.maximum(height / 0.23, tilt / 0.63)
  nonfailure = torch.sigmoid((1.0 - error) / 0.05)
  return nonfailure * in_motion, nonfailure * (1.0 - in_motion)


class ImaginedRewards:
  def __init__(self, env, prediction_slices, *, compile_kernels=False):
    self.command = env.command_manager.get_term("motion")
    self.control = env.action_manager.get_term("action")
    self.origins = env.scene.env_origins
    self.prediction_slices = prediction_slices
    self._score = (
      torch.compile(self._score_transition, fullgraph=True)
      if compile_kernels
      else self._score_transition
    )
    self.terms = {
      name: env.reward_manager.get_term_cfg(name)
      for name in env.reward_manager.active_terms
    }
    for name, term in self.terms.items():
      imagined = getattr(term, "imagined_func", None)
      if (
        isinstance(term.func, rewards.ManagerTermBase)
        and imagined is None
        and term.weight
      ):
        raise ValueError(f"Stateful reward {name!r} needs an imagined_func.")
    functions = [term.func for term in self.terms.values()]
    self.root = next(
      x for x in functions if isinstance(x, rewards.windowed_root_displacement_exp)
    )
    self.feet = next(x for x in functions if isinstance(x, rewards.feet_air_time))
    self.foot_columns = next(
      prediction_slices[name]
      for name, term in self.terms.items()
      if term.func is self.feet
    )
    # Use the same reference clock and drift counter as the real environment.
    manager = env.termination_manager
    self.xy_timeout = manager.get_term_cfg("pelvis_xy_timeout").func
    if (
      manager.get_term_cfg("motion_timeout").func is not terminations.motion_timeout
      or manager.get_term_cfg("pelvis_failure").func is not terminations.pelvis_failure
      or not isinstance(self.xy_timeout, pelvis_xy.PelvisXYTimeout)
      or len(manager.active_terms) != 3
    ):
      raise ValueError("Real and imagined WBC terminations must agree.")
    self.env = env
    asset = self.command.asset
    self.body_ids = asset.indexing.body_ids
    self.body_rows = torch.as_tensor(
      self.command.tracking_body_indices_asset, device=env.device
    )
    self.joint_rows = torch.as_tensor(
      self.command.tracking_joint_indices_asset, device=env.device
    )
    self.device_index_cache = {}
    self.fk = ForwardKinematics(
      env.sim.mj_model,
      self.body_ids.cpu(),
      asset.indexing.joint_q_adr.cpu(),
      torch.arange(len(self.body_ids)),
      device=env.device,
    )

  def start_fields(self, horizon):
    """Take the reward history snapshot before env.step advances or resets it."""
    history = self.root.history
    offsets = torch.arange(horizon, device=history.valid_steps.device)
    past_errors = history.error_history.new_zeros((self.env.num_envs, horizon, 2))
    for lag in history.history_steps:
      indices = (history.write_index - lag + offsets) % history.capacity
      valid = (history.valid_steps[:, None] + offsets >= lag) & (offsets < lag)
      delta = history.error_history[:, indices]
      past_errors += torch.where(valid[..., None], delta, 0.0)
    past_errors /= len(history.history_steps)
    return dict(
      xy_steps=self.xy_timeout.steps.clone(),
      motion_id=self.command.motion_ids.clone(),
      motion_t=self.command.t.clone(),
      motion_len=self.command.motion_len.clone(),
      episode_step=self.env.episode_length_buf.clone(),
      root_past_errors=past_errors,
      foot_contact=self.feet.current_contact.clone(),
      air_time=self.feet.current_air_time.clone(),
    )

  def kinematics(self, state, origin, mass, ipos):
    pos, quat, q, v, w, dq = split_state(state)
    p, r, linear, angular = self.fk(pos + origin, quat, q, v, w, dq)
    com = p + quat_apply(r, ipos)
    subtree_com = (com * mass[..., None]).sum(dim=1) / mass.sum(dim=1, keepdim=True)
    cvel = linear + torch.cross(angular, subtree_com[:, None] - p, dim=-1)
    return Kinematics(p, r, cvel, angular, q, dq)

  def compute_terms(self, start, actions, body, probabilities, motion):
    # Reward uses the +1 column of the same observation window.
    frame = self.command.reward_current_step_index
    return self._score(
      start,
      actions,
      body,
      probabilities,
      motion.body_pos_w[:, frame],
      motion.body_quat_w[:, frame],
      motion.body_lin_vel_w[:, frame],
      motion.body_ang_vel_w[:, frame],
      motion.joint_pos[:, frame],
      motion.joint_vel[:, frame],
    )

  def _score_transition(
    self,
    start,
    actions,
    body,
    probabilities,
    ref_body_pos,
    ref_body_quat,
    ref_body_lin,
    ref_body_ang,
    ref_q,
    ref_dq,
  ):
    action = actions[:, 0]
    command = self.command
    origin = start["origin"]
    indices = command._tracking_body_indices_motion_device
    ref_pos = ref_body_pos[:, indices] + origin[:, None]
    ref_ori = ref_body_quat[:, indices]
    pos, ori = body.position[:, self.body_rows], body.orientation[:, self.body_rows]
    ref_pl, ref_ql, pl, ql = _compute_current_tracking_state(
      ref_body_pos[:, command.anchor_body_idx_motion] + origin,
      ref_body_quat[:, command.anchor_body_idx_motion],
      body.position[:, command.anchor_body_idx_asset],
      body.orientation[:, command.anchor_body_idx_asset],
      ref_pos,
      ref_ori,
      pos,
      ori,
    )
    ref_joints = command._tracking_joint_indices_motion_device
    ep, eo, eol, ev, ew, eq, edq = _compute_tracking_errors(
      ref_ori,
      ref_body_lin[:, indices],
      ref_body_ang[:, indices],
      ref_pl,
      ref_ql,
      ori,
      body.linear[:, self.body_rows],
      body.angular[:, self.body_rows],
      pl,
      ql,
      ref_q[:, ref_joints],
      ref_dq[:, ref_joints],
      body.joint_pos[:, self.joint_rows],
      body.joint_vel[:, self.joint_rows],
    )
    # Existing stateless kernels only read these tensors. Never mutate or query
    # the live reward manager for a counterfactual action.
    tracking = _TensorView(
      device=action.device,
      device_index_cache=self.device_index_cache,
      tracking_body_names=command.tracking_body_names,
      tracking_joint_names=command.tracking_joint_names,
      body_pos_error_local=ep,
      body_ori_error=eo,
      body_ori_error_local=eol,
      body_lin_vel_error=ev,
      body_ang_vel_error=ew,
      ref_joint_pos_asset=ref_q[:, command._asset_joint_idx_motion_device],
      joint_pos_error=eq,
      joint_vel_error=edq,
    )
    control = _TensorView(
      device=action.device,
      device_index_cache=self.device_index_cache,
      action_buf=actions,
      action_scaling=self.control.action_scaling,
    )
    view = _TensorView(
      command_manager=_TensorView(get_term=lambda _: tracking),
      action_manager=_TensorView(get_term=lambda _: control),
      scene={
        "robot": _TensorView(
          device=action.device,
          device_index_cache=self.device_index_cache,
          data=_TensorView(
            joint_pos=body.joint_pos,
            joint_vel=body.joint_vel,
            joint_pos_limits=start["limits"],
          ),
        )
      },
      num_envs=len(action),
      device=action.device,
    )
    inputs = _TensorView(
      start=start,
      ref_body_pos=ref_body_pos,
      ref_body_quat=ref_body_quat,
      air_time=_feet_elapsed(body, start, self.feet),
      origin=origin,
      body=body,
      tracking_position=pos,
      reference_position=ref_pos,
    )
    values = {}
    for name, term in self.terms.items():
      imagined = getattr(term, "imagined_func", None)
      if term.weight == 0:
        value = action.new_zeros(len(action))
      elif imagined is not None:
        columns = self.prediction_slices.get(name)
        if columns is None:
          value = imagined(inputs, term.func)
        else:
          value = imagined(inputs, term.func, probabilities[:, columns])
      else:
        value = term.func(view, **term.params)
      values[name] = term.weight * value

    # Carry the expected air-time accumulator and consecutive failure counters
    # along the imagined trajectory. Binary labels give the real hard updates.
    contact = probabilities[:, self.foot_columns]
    start["air_time"] = inputs.air_time * (1.0 - contact)
    start["foot_contact"] = contact
    in_motion = (start["motion_t"] < start["motion_len"]).to(action.dtype)
    start["motion_t"] = start["motion_t"] + 1
    start["episode_step"] = start["episode_step"] + 1
    root_row = self.root.body_indices_tracking[0]
    root_error = pos[:, root_row, :2] - ref_pos[:, root_row, :2]

    i, j = command.anchor_body_idx_asset, command.anchor_body_idx_motion
    continued, timeout = pelvis_transition(
      body.position[:, i],
      body.orientation[:, i],
      ref_body_pos[:, j] + origin,
      ref_body_quat[:, j],
      in_motion,
    )
    start["xy_steps"], cut = pelvis_xy.advance(
      start["xy_steps"], body.position[:, i], ref_body_pos[:, j] + origin
    )
    # Bootstrap only the surviving mass. Never double-count a motion end.
    timeout = timeout + continued * cut
    continued = continued * (~cut)
    return values, continued, root_error, timeout
