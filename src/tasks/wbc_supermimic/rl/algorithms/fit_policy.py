"""SuperMimic's actor and critic updates on imagined WBC rollouts."""

import torch
from torch import nn

from src.tasks.wbc.mdp.actions import delayed_action
from src.tasks.wbc.rl.utils.distributed import average_gradients

from ...mdp.imagined_observations import ImaginedObservations
from ...mdp.imagined_rewards import ImaginedRewards
from .cuda_graph import CapturedUpdate
from .motion_window import MotionWindow


def advance_controller(actions, applied, action, alpha, delay, decimation):
  actions = torch.cat((action[:, None], actions[:, :-1]), dim=1)
  for substep in range(decimation):
    target = delayed_action(actions, delay, decimation, substep)
    applied = torch.lerp(applied, target, alpha)
  return actions, applied


def gae_targets(values, rewards, continued, gamma, lam=0.95):
  discount = gamma * continued.unsqueeze(-1)
  deltas = rewards + discount * values[1:] - values[:-1]
  targets = []
  advantage = 0.0
  for t in reversed(range(len(rewards))):
    advantage = deltas[t] + discount[t] * lam * advantage
    targets.append(values[t] + advantage)
  return torch.stack(targets[::-1])


class ImaginedPolicy:
  imagine_mirror = False
  actor_mirror_weight = 0.0
  _advance_controller = staticmethod(advance_controller)

  def __init__(
    self, env, actor, critic, dynamics, actor_opts, critic_opts, physics_context, cfg
  ):
    raw = env.unwrapped
    compile_kernels = cfg["compile"] and next(dynamics.parameters()).is_cuda
    self.rewards = ImaginedRewards(
      raw, env.prediction_slices, compile_kernels=compile_kernels
    )
    self.observations = ImaginedObservations(
      raw, actor.normalizers, compile_kernels=compile_kernels
    )
    self.history_length = self.observations.history_length
    self.actor, self.critic = actor, critic
    self._actor_mlp, self._critic_mlp = actor.mlp, critic.mlp
    self._amp_critic = (
      cfg.get("train_amp_dtype") == "bf16" and next(critic.parameters()).is_cuda
    )
    self.actor_opts, self.critic_opts = actor_opts, critic_opts
    self.dynamic_actor_lr = cfg.get("actor_lr_end") is not None
    self.dynamics = dynamics
    self.predict = dynamics
    if compile_kernels:
      self.predict = torch.compile(dynamics.forward)
      self._critic_mlp = torch.compile(critic.mlp, fullgraph=True)
      self._actor_mlp = torch.compile(actor.mlp, fullgraph=True)
      self._advance_controller = torch.compile(advance_controller, fullgraph=True)
      self.rewards.kinematics = torch.compile(self.rewards.kinematics, fullgraph=True)
    self.physics_context = physics_context
    self.decimation = raw.cfg.decimation
    self.control = self.rewards.control
    self.clip = env.clip_actions
    self.horizon = cfg["policy_horizon"]
    command = self.rewards.command
    self.motion_window = MotionWindow(
      command.dataset, command.future_steps, self.horizon
    )
    capture = cfg["cuda_graph"] and next(dynamics.parameters()).is_cuda
    self.captured_update = CapturedUpdate(self._fit_policy) if capture else None
    self.num_mini_batches = cfg["num_mini_batches"]
    self.num_learning_epochs = cfg["num_learning_epochs"]
    self.max_grad_norm = cfg["max_grad_norm"]
    self.lam = cfg["lam"]
    self.gamma = cfg["gamma"]
    self.reward_scale = raw.step_dt if raw.cfg.scale_rewards_by_dt else 1.0
    self.reward_groups = {
      group: [key for key in self.rewards.terms if key.split("/", 1)[0] == group]
      for group in raw.cfg.reward_groups
    }
    self.max_group_value = torch.tensor(
      [
        self.reward_scale
        * sum(max(self.rewards.terms[key].weight, 0.0) for key in keys)
        / (1 - self.gamma)
        for keys in self.reward_groups.values()
      ],
      device=raw.device,
    )
    self.max_value = self.max_group_value.sum()
    asset = self.rewards.command.asset
    self.actuator_ids = asset.indexing.ctrl_ids
    model = raw.sim.mj_model
    actuator_rows = self.actuator_ids.tolist()
    joint_rows = {row: i for i, row in enumerate(asset.indexing.joint_ids.tolist())}
    self.actuator_joints = torch.tensor(
      [joint_rows[int(model.actuator_trnid[row, 0])] for row in actuator_rows],
      device=raw.device,
    )
    force_ranges = raw.sim.get_default_field("actuator_forcerange")[self.actuator_ids]
    force_limited = torch.as_tensor(
      model.actuator_forcelimited[actuator_rows], device=raw.device, dtype=torch.bool
    )
    self.torque_min = torch.where(force_limited, force_ranges[:, 0], -torch.inf)
    self.torque_max = torch.where(force_limited, force_ranges[:, 1], torch.inf)

  def _torque(self, default_ctrl, applied, body, kp, kd):
    # Dynamics does not predict actuator force. Estimate it with the position servo.
    ctrl = default_ctrl.index_add(
      1, self.control.joint_ids, applied * self.control.action_scaling
    )
    joints = self.actuator_joints
    return (
      kp * (ctrl[:, joints] - body.joint_pos[:, joints])
      - kd * body.joint_vel[:, joints]
    ).clamp(self.torque_min, self.torque_max)

  def start_fields(self):
    return dict(
      self.rewards.start_fields(self.horizon), **self.observations.start_fields()
    )

  def imagined_return(self, start):
    start = dict(start.items())
    frames = start.pop("motion_frames")
    state, context, history = start["state"], start["context"], start["history"]
    dynamics = self.dynamics
    physics = self.physics_context
    d = dynamics.joints
    ids, decimation = self.control.joint_ids, self.decimation
    applied = context[:, d : 2 * d]
    alpha = context[:, 3 * d : 3 * d + 1]
    delay = (context[:, 3 * d + 1 : 3 * d + 2] * decimation).round().long()
    offset = state.new_zeros(
      len(state), self.control.default_joint_pos.shape[-1]
    ).index_copy(1, ids, context[:, 2 * d : 3 * d])
    physical = context[:, 3 * d + 2 :]
    actions = torch.cat((context[:, None, :d], start.pop("past_actions")), dim=1)
    env_ids = start.pop("env_id")
    start["origin"] = self.rewards.origins[env_ids]
    start["limits"] = self.rewards.command.asset.data.joint_pos_limits[env_ids]
    default_ctrl = self.control.default_joint_pos[env_ids] + offset
    kp = physics.model_field("actuator_gainprm", physical)[:, self.actuator_ids, 0]
    kd = -physics.model_field("actuator_biasprm", physical)[:, self.actuator_ids, 2]
    bodies = self.rewards.body_ids
    mass = physics.model_field("body_mass", physical)[:, bodies]
    ipos = physics.model_field("body_ipos", physical)[:, bodies]
    body = self.rewards.kinematics(state, start["origin"], mass, ipos)
    survival, returns = state.new_ones(len(state)), state.new_zeros(len(state))
    reward_log, root_errors = [], []
    critic_inputs, critic_values, mirror_inputs = [], [], []
    grouped_rewards, continuations = [], []
    lags = self.rewards.root.history.history_steps
    timeout = None
    before_timeout = survival
    for step in range(self.horizon + 1):
      motion = self.motion_window.at(frames, step)
      # Only the bootstrap propagates gradients through applied action and torque.
      final = step == self.horizon
      with torch.set_grad_enabled(final):
        torque = self._torque(default_ctrl, applied, body, kp, kd)
      obs = self.observations(
        start,
        history,
        actions,
        body,
        applied if final else applied.detach(),
        torque,
        motion,
      )
      features = self.critic.get_latent(obs)
      value = self._critic_mlp(features)
      critic_values.append(value.detach())
      if timeout is not None:
        # Fold the pre-reset value into the preceding reward and cut its GAE trace.
        bonus = self.gamma * timeout[:, None] * value.clamp(max=self.max_group_value)
        grouped_rewards[-1] = grouped_rewards[-1] + bonus.detach()
        returns = returns + self.gamma ** (step - 1) * before_timeout * bonus.sum(-1)
      if final:
        break

      # Reuse flat inputs for regression and thin the mirror batch before stacking.
      # Only regression uses BF16. Rollout values and GAE stay in FP32.
      features = features.detach()
      critic_inputs.append(features.bfloat16() if self._amp_critic else features)
      actor_input = self.actor.get_latent(obs)
      if self.actor_mirror_weight:
        mirror_inputs.append(actor_input[::4].detach())
      distribution = self.actor.distribution
      distribution.update(self._actor_mlp(actor_input))
      action = distribution.sample()
      if self.clip is not None:
        action = action.clamp(-self.clip, self.clip)
      prediction = self.predict(state, action, context)
      if dynamics.qacc_dim:
        state, binary, scaled_qacc = prediction.split(
          (state.shape[-1], dynamics.binary_dim, dynamics.qacc_dim), dim=-1
        )
        start["ankle_qacc"] = scaled_qacc * 1000.0
      else:
        state, binary = prediction.split((state.shape[-1], dynamics.binary_dim), dim=-1)
      body = self.rewards.kinematics(state, start["origin"], mass, ipos)
      past_error = start["root_past_errors"][:, step]
      for lag in lags:
        if step >= lag:
          past_error = past_error + root_errors[step - lag] / len(lags)
      start["root_past_error"] = past_error
      actions, applied = self._advance_controller(
        actions, applied, action, alpha, delay, decimation
      )
      terms, continued, root_error, timeout = self.rewards.compute_terms(
        start, actions, body, binary.sigmoid(), motion
      )
      before_timeout = survival
      root_errors.append(root_error)
      group_reward = (
        torch.stack(
          [sum(terms[key] for key in keys) for keys in self.reward_groups.values()],
          dim=-1,
        )
        * self.reward_scale
      )
      grouped_rewards.append(group_reward.detach())
      continuations.append(continued.detach())
      reward = group_reward.sum(dim=-1)
      returns = returns + self.gamma**step * survival * reward
      reward_log.append(torch.stack(tuple(terms.values())).detach().mean(dim=1))
      survival = survival * continued
      context = torch.cat((action, applied, context[:, 2 * d :]), dim=-1)
      proprio = self.observations.proprio(state, start["gravity_bias"], offset)
      history = torch.cat((history[:, 1:], proprio[:, None]), dim=1)

    bootstrap = (
      self.gamma**self.horizon * survival * value.sum(-1).clamp(max=self.max_value)
    )
    return (
      returns + bootstrap,
      tuple(terms),
      torch.stack(reward_log).mean(dim=0),
      bootstrap,
      (
        torch.stack(critic_inputs),
        torch.stack(grouped_rewards),
        torch.stack(continuations),
        torch.stack(critic_values),
      ),
      torch.cat(mirror_inputs) if mirror_inputs else None,
    )

  def fit_policy(self, start):
    # Stage fresh host frames alongside the start rows before CUDA graph replay.
    start["motion_frames"] = self.motion_window.fetch(start)
    if self.imagine_mirror:
      mask = torch.rand(len(start["state"]), device=start["state"].device) < 0.5
      self.mirror.start(start, mask)
    update = self.captured_update or self._fit_policy
    average, keys, values, bootstrap, norm, critic_loss, mirror_loss = update(start)
    if self.dynamic_actor_lr:
      # A captured Python float would freeze the cosine schedule.
      for opt in self.actor_opts:
        opt.step()
    return {
      "fit_policy/cuda_graph_replayed": int(
        self.captured_update is not None and self.captured_update.graph is not None
      ),
      "fit_policy/imagined_return": average.item() / self.horizon / self.reward_scale,
      "fit_policy/actor_grad_norm": norm.item(),
      "fit_policy/mirror_mse": mirror_loss.item(),
      "fit_policy/bootstrap": bootstrap.item(),
      **dict(
        zip(
          (f"critic/{group}.value_loss" for group in self.reward_groups),
          critic_loss.tolist(),
          strict=True,
        )
      ),
      **dict(
        zip((f"imagined_reward/{key}" for key in keys), values.tolist(), strict=True)
      ),
    }

  def _fit_policy(self, start):
    # Capture the actor, GAE and all critic minibatches in the same graph.
    # Freeze the world model and critic weights without detaching their inputs.
    frozen = [
      p
      for module in (self.dynamics, self.critic)
      for p in module.parameters()
      if p.requires_grad
    ]
    for param in frozen:
      param.requires_grad_(False)
    try:
      average, keys, values, bootstrap, norm, data, mirror_loss = self._fit_actor(start)
    finally:
      for param in frozen:
        param.requires_grad_(True)
    return average, keys, values, bootstrap, norm, self._fit_critic(*data), mirror_loss

  def _fit_actor(self, start):
    returns, keys, values, bootstrap, critic_data, mirror_inputs = self.imagined_return(
      start
    )
    for opt in self.actor_opts:
      opt.zero_grad(set_to_none=True)
    loss = -returns.mean()
    mirror_loss = loss.new_zeros(())
    if mirror_inputs is not None:
      # Both branches are differentiable on detached inputs.
      x_pair = self.mirror.actor_pair(mirror_inputs)
      means = self._actor_mlp(torch.cat((mirror_inputs, x_pair)))
      real, reflected = means.chunk(2)
      mismatch = (reflected - self.mirror.action(real)).square().mean(-1)
      alive = critic_data[2][:, ::4]
      valid = torch.cat((torch.ones_like(alive[:1]), alive[:-1].cumprod(0))).flatten()
      mirror_loss = (mismatch * valid).sum() / valid.sum().clamp_min(1)
      loss = loss + self.actor_mirror_weight * mirror_loss
    loss.backward()
    average_gradients(self.actor.parameters())
    capturing = returns.is_cuda and torch.cuda.is_current_stream_capturing()
    norm = nn.utils.clip_grad_norm_(
      self.actor.parameters(), self.max_grad_norm, error_if_nonfinite=not capturing
    )
    if capturing:
      # Check on-device before the optimizer writes any parameters.
      torch._assert_async(norm.isfinite(), "Non-finite actor gradient norm")
    nn.utils.clip_grad_value_(self.actor.parameters(), 0.1)
    if not self.dynamic_actor_lr:
      for opt in self.actor_opts:
        opt.step()
    return (
      returns.detach().mean(),
      keys,
      values,
      bootstrap.detach().mean(),
      norm,
      critic_data,
      mirror_loss.detach(),
    )

  def _fit_critic(self, inputs, rewards, continued, values):
    # The rollout already evaluated every state before any critic update.
    inputs = inputs.flatten(0, 1)
    with torch.no_grad():
      target = gae_targets(values, rewards, continued, self.gamma, self.lam)
      target = target.clamp(max=self.max_group_value).flatten(0, 1)

      order = torch.randperm(len(target), device=target.device)
      batches = tuple(
        zip(
          inputs[order].tensor_split(self.num_mini_batches),
          target[order].tensor_split(self.num_mini_batches),
          strict=True,
        )
      )
    losses = []
    for _ in range(self.num_learning_epochs):
      for x, y in batches:
        for opt in self.critic_opts:
          opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._amp_critic):
          prediction = self._critic_mlp(x)
        loss = (prediction.float() - y).square().mean(dim=0)
        loss.mean().backward()
        average_gradients(self.critic.parameters())
        norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        torch._assert_async(norm.isfinite(), "Non-finite critic gradient norm")
        for opt in self.critic_opts:
          opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean(dim=0)
