"""Rebuild the existing WBC actor and critic inputs from an imagined state."""

import torch

from src.tasks.wbc.mdp import observations as obs
from src.tasks.wbc.mdp.transforms import (
  _body_pose_in_anchor_frame,
  _compute_motion_local_obs,
  _compute_root_diff_obs,
)
from src.tasks.wbc.mdp.utils import _TensorView
from src.tasks.wbc.rl.modules.normalization import VecNorm

from ..rl.models.dynamics import gravity, split_state


class ImaginedObservations:
  def __init__(self, env, normalizers, *, compile_kernels=False):
    self.command = env.command_manager.get_term("motion")
    self.control = env.action_manager.get_term("action")
    self.normalizers = normalizers
    manager = env.observation_manager
    self.groups = {
      group: [manager.get_term_cfg(group, name) for name in manager.active_terms[group]]
      for group in ("command", "priv")
    }
    self._assemble = self._assemble_observations
    if compile_kernels:
      # Keep the observation noise on the same generator as the eager path.
      options = {"fallback_random": True}
      self._assemble = torch.compile(
        self._assemble_observations, fullgraph=True, options=options
      )
      self.proprio = torch.compile(self.proprio, fullgraph=True, options=options)
    self.device_index_cache = {}
    self.obs_body_rows = torch.as_tensor(
      self.command.obs_body_indices_tracking, device=env.device
    )
    self.body_rows = torch.as_tensor(
      self.command.tracking_body_indices_asset, device=env.device
    )
    self.policy = []
    # Replay keeps the current sensor readings and action history separately.
    current = []
    offset = 0
    for name, (width,) in zip(
      manager.active_terms["policy"], manager.group_obs_term_dim["policy"], strict=True
    ):
      cfg = manager.get_term_cfg("policy", name)
      history = cfg.params.get("history_steps", range(cfg.params.get("steps", 1)))
      frame_dim = width // len(history)
      span = None
      if name != "prev_actions":
        span = slice(len(current), len(current) + frame_dim)
        first = offset + history.index(0) * frame_dim
        current.extend(range(first, first + frame_dim))
      self.policy.append((name, cfg, span))
      offset += width
    self.proprio_ids = torch.tensor(current, device=env.device)
    self.history_length = (
      max(max(cfg.params.get("history_steps", [0])) for _, cfg, _ in self.policy) + 1
    )
    self.fk = manager.get_term_cfg("feedback", "sparse_error").func.fk
    self.joint_span = next(
      span for name, _, span in self.policy if name == "joint_pos_history"
    )
    self.gravity_term = manager.get_term_cfg("policy", "projected_gravity_history").func

  def start_fields(self):
    return dict(
      sparse_origin=self.command.sparse_origin.clone(),
      # The newest action is already the first block of the dynamics context.
      past_actions=self.control.action_buf[:, 1:].clone(),
      gravity_bias=self.gravity_term.bias_quat.clone(),
    )

  def proprio(self, state, gravity_bias, offset):
    _, quat, q, _, w, dq = split_state(state)
    frames = []
    for name, cfg, _ in self.policy:
      term = cfg.func
      if name == "root_ang_vel_history":
        value = obs.quat_rotate_inverse(quat, w)
        if term.noise_std:
          value = obs.add_spherical_noise(value, term.noise_std)
      elif name == "projected_gravity_history":
        biased_quat = obs.quat_mul(gravity_bias, quat)
        if term.noise_std:
          biased_quat = obs.perturb_quaternion(biased_quat, term.noise_std)
        value = gravity(biased_quat)
      elif name in ("joint_pos_history", "joint_vel_history"):
        value = (q - offset if name == "joint_pos_history" else dq)[:, term.joint_ids]
        if term.noise_std:
          value = obs.random_noise(value, term.noise_std)
      elif name == "prev_actions":
        continue
      else:
        raise ValueError(f"No imagined observation for WBC term {name!r}.")
      frames.append(value)
    return torch.cat(frames, dim=-1)

  def __call__(self, start, history, actions, body, applied, torque, motion):
    command = self.command
    origins = start["origin"][:, None]
    current = (
      motion.body_pos_w[:, command.obs_current_step_index, command.root_body_idx_motion]
      + origins[:, 0]
    )
    sparse_origin = torch.where(
      (start["episode_step"] == 1)[:, None], current, start["sparse_origin"]
    )
    with VecNorm.freeze():
      groups = self._assemble(
        history,
        actions,
        body,
        applied,
        torque,
        origins,
        motion.body_pos_w,
        motion.body_quat_w,
        motion.joint_pos,
        motion.body_lin_vel_w,
        motion.body_ang_vel_w,
        sparse_origin,
        start["episode_step"],
      )
    start["sparse_origin"] = current
    return groups

  def _assemble_observations(
    self,
    history,
    actions,
    body,
    applied,
    torque,
    origins,
    ref_pos,
    ref_quat,
    ref_q,
    ref_lin,
    ref_ang,
    sparse_origin,
    episode_step,
  ):
    command = self.command
    indices = command._tracking_body_indices_motion_device
    position = ref_pos[:, :, indices] + origins[:, None]
    rotation = ref_quat[:, :, indices]
    anchor_pos = ref_pos[:, :, command.anchor_body_idx_motion] + origins
    anchor_quat = ref_quat[:, :, command.anchor_body_idx_motion]
    local_pos = _compute_motion_local_obs(
      anchor_pos[:, command.obs_current_step_index],
      anchor_quat[:, command.obs_current_step_index],
      position[:, :, self.obs_body_rows],
      command.use_twist,
    )
    root = command.asset.body_names.index(command.root_body_name)
    root_pos, root_ori = _compute_root_diff_obs(
      body.position[:, root],
      body.orientation[:, root],
      ref_pos[:, :, command.root_body_idx_motion] + origins,
      ref_quat[:, :, command.root_body_idx_motion],
    )
    view = _TensorView(
      cfg=command.cfg,
      device=history.device,
      device_index_cache=self.device_index_cache,
      obs_body_names=command.obs_body_names,
      tracking_body_names=command.tracking_body_names,
      obs_current_step_index=command.obs_current_step_index,
      ref_joint_pos_future_=ref_q[:, :, command._tracking_joint_indices_motion_device],
      ref_root_pos_future_b=root_pos,
      ref_root_ori_future_b_matrix=root_ori,
      ref_body_pos_future_local=local_pos,
    )
    env = _TensorView(
      command_manager=_TensorView(get_term=lambda _: view),
      num_envs=len(history),
    )
    policy = []
    for name, cfg, columns in self.policy:
      values = (
        actions[:, : cfg.params.get("steps", 1)]
        if name == "prev_actions"
        else history[:, -1 - cfg.func.history_offsets, columns]
      )
      policy.append(values.flatten(1))
    groups = {"policy": torch.cat(policy, dim=-1)}
    groups["command"] = torch.cat(
      [cfg.func(env, **cfg.params) for cfg in self.groups["command"]], dim=-1
    )
    indices_sparse = command.sparse_body_indices
    positions = ref_pos[:, :, indices_sparse] + origins[:, None]
    pos, quat = command.relocated_observation(
      body.orientation[:, root],
      sparse_origin,
      positions,
      ref_quat[:, :, indices_sparse],
    )
    measured = self.fk(history[:, -1, self.joint_span])
    if "sparse_command" in self.normalizers:
      groups["sparse_command"] = obs.pack_sparse_pose(pos, quat)
    groups["feedback"] = obs.sparse_feedback(pos[:, :, 1:], quat[:, :, 1:], *measured)
    rows, anchor = self.body_rows, command.anchor_body_idx_asset
    view.ref_body_pos_future_w, view.ref_body_quat_future_w = position, rotation
    view.ref_anchor_pos_future_w, view.ref_anchor_quat_future_w = (
      anchor_pos,
      anchor_quat,
    )
    view.robot_body_pos_local, view.robot_body_quat_local = _body_pose_in_anchor_frame(
      body.position[:, anchor, None],
      body.orientation[:, anchor, None],
      body.position[:, rows],
      body.orientation[:, rows],
    )
    diff_steps = command.diff_future_step_indices
    view.diff_body_lin_vel_future = (
      ref_lin[:, diff_steps][:, :, indices] - body.linear[:, None, rows]
    )
    view.diff_body_ang_vel_future = (
      ref_ang[:, diff_steps][:, :, indices] - body.angular[:, None, rows]
    )
    env.action_manager = _TensorView(
      get_term=lambda _: _TensorView(applied_action=applied)
    )
    asset = command.asset
    env.scene = {
      "robot": _TensorView(
        joint_names=asset.joint_names,
        cfg=asset.cfg,
        device=history.device,
        device_index_cache=self.device_index_cache,
        data=_TensorView(actuator_force=torque),
      )
    }
    groups["priv"] = torch.cat(
      [cfg.func(env, **cfg.params) for cfg in self.groups["priv"]], dim=-1
    )
    reset = (episode_step == 0)[:, None]
    return {
      key: self.normalizers[key](value.masked_fill(reset, 0.0))
      for key, value in groups.items()
    }
