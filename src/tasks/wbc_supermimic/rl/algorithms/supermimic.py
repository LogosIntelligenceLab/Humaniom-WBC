"""WBC SuperMimic rollout collection and joint training."""

from __future__ import annotations

import torch
import torch.distributed as dist
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from src.tasks.wbc.mdp.observations import full_state
from src.tasks.wbc.rl.algorithms.optim import make_optimizers
from src.tasks.wbc.rl.models.factory import make_models
from src.tasks.wbc.rl.modules.normalization import VecNorm
from src.tasks.wbc.rl.utils.distributed import common_replay_mask

from ..models.dynamics import Dynamics
from ..storage.replay_buffer import ReplayBuffer
from .fit_policy import ImaginedPolicy
from .optim import actor_cosine_lr
from .physics_context import PhysicsContext
from .world_model import WorldModelTrainer


class SuperMimicAlgorithm(PPO):
  @staticmethod
  def construct_algorithm(obs, env, cfg, device):
    cfg["algorithm"]["rnd_cfg"] = None
    cfg["algorithm"]["symmetry_cfg"] = None
    models = make_models(obs, env, cfg, device, sync_batch=True)
    algorithm = cfg["algorithm"]
    horizon = algorithm["policy_horizon"] if algorithm["full_horizon"] else 0
    replay = ReplayBuffer(algorithm["replay_capacity"], horizon)
    return SuperMimicAlgorithm(*models, replay, env, cfg, device)

  def __init__(self, actor, critic, replay: ReplayBuffer, env, runner_cfg, device):
    algorithm = runner_cfg["algorithm"]
    # Reuse the native runner hooks, without PPO storage or its joint optimizer.
    super().__init__(
      actor,
      critic,
      storage=None,
      device=device,
      optimizer="adam",
      multi_gpu_cfg=runner_cfg["multi_gpu"],
      learning_rate=algorithm["learning_rate"],
    )
    del self.optimizer
    self.env = env
    self.replay = replay
    self.algorithm_cfg = algorithm
    self.ema_decay = algorithm.get("actor_ema_decay")
    if self.ema_decay is not None and not 0 < self.ema_decay < 1:
      raise ValueError("actor_ema_decay must be strictly between zero and one")
    self.ema_params = {}
    self.ema_updates = 0
    self.schedule_steps = algorithm.get("actor_cosine_stop") or runner_cfg.get(
      "max_iterations"
    )
    self.policy_warmup_updates = (
      algorithm["policy_warmup_groups"] * algorithm["wm_batches"]
    )
    self.world_model_budget = 0
    raw = env.unwrapped
    self.motion = raw.command_manager.get_term("motion")
    # A full imagined rollout reserves one more frame for the next state.
    minimum = max(algorithm["wm_horizon"] - 1, replay.required_horizon + 1)
    if not common_replay_mask(
      (
        self.motion.dataset.sample_ends.diff(prepend=self.motion.dataset.starts[:1])
        >= minimum
      ).any()
    ):
      raise ValueError(f"Each rank needs a motion of at least {minimum} frames")
    self.control = raw.action_manager.get_term("action")
    self.physics_context = PhysicsContext(raw)
    joints = self.control.action_dim
    self.dynamics = Dynamics(
      joints,
      3 * joints + 2 + self.physics_context.dim,
      env.binary_dim,
      self.control.action_scaling,
      self.control.default_joint_pos[0, self.control.joint_ids],
      raw.step_dt,
      raw.cfg.decimation,
      algorithm["dynamics_hidden_dims"],
      qacc_dim=4 if getattr(env, "ankle_qacc", None) is not None else 0,
    ).to(device)
    graph = algorithm["cuda_graph"] and torch.device(device).type == "cuda"
    self.actor_opts = make_optimizers(
      actor.update_parameters(), self.learning_rate, capturable=graph
    )
    self.critic_opts = make_optimizers(
      critic.update_parameters(), self.learning_rate, capturable=graph
    )
    self.wm_opts = make_optimizers(
      self.dynamics.parameters(),
      algorithm["wm_learning_rate"],
      capturable=graph,
    )
    self.world_model_trainer = WorldModelTrainer(self.dynamics, self.wm_opts, algorithm)
    self.num_updates = 0
    self.vecnorms = actor.normalizers
    self.joint_names = self.control.joint_names
    self.policy_trainer = ImaginedPolicy(
      env,
      actor,
      critic,
      self.dynamics,
      self.actor_opts,
      self.critic_opts,
      self.physics_context,
      algorithm,
    )
    if (
      algorithm["wm_mirror"]
      or algorithm["imagine_mirror"]
      or algorithm["actor_mirror_weight"]
      or algorithm["wm_mirror_weight"]
    ):
      from .mirror import WbcMirror

      mirror = WbcMirror(self)
      self.world_model_trainer.mirror = mirror
      self.policy_trainer.mirror = mirror
      self.policy_trainer.imagine_mirror = algorithm["imagine_mirror"]
      self.policy_trainer.actor_mirror_weight = algorithm["actor_mirror_weight"]
      print(
        "[mirror] active",
        {k: v for k, v in algorithm.items() if "mirror" in k},
        flush=True,
      )

  @torch.no_grad()
  def broadcast_parameters(self):
    # The three learners run independent forward paths and explicitly reduce
    # gradients before their optimizer steps. Initialize all model state alike.
    for model in (self._raw_actor, self._raw_critic, self.dynamics):
      for tensor in model.state_dict().values():
        dist.broadcast(tensor, src=0)

  def normalize(self, obs):
    for key, norm in self.vecnorms.items():
      obs[key] = norm(obs[key])
    return obs

  def _world_model_context(self):
    ctrl = self.control
    return torch.cat(
      (
        ctrl.raw_action,
        ctrl.applied_action,
        ctrl.offset[:, ctrl.joint_ids],
        ctrl.alpha,
        ctrl.delay / self.env.unwrapped.cfg.decimation,
        self.physics_context(),
      ),
      dim=-1,
    )

  def act(self, obs):
    env = self.env.unwrapped
    env.current_iter = self.num_updates
    self._replay_state = full_state(env)
    self._replay_context = self._world_model_context()
    # Cache the current frame, before VecNorm replaces obs["policy"].
    policy = obs["policy"]
    policy = torch.where(obs["is_init"], self.env.reset_policy, policy)
    self._replay_proprio = policy.index_select(
      1, self.policy_trainer.observations.proprio_ids
    )
    self._replay_policy = self.policy_trainer.start_fields()
    # The reset observation is all zeros. Even without warmup, collect real
    # measurements until the first world-model update before freezing VecNorm.
    if self.world_model_trainer.updates < max(1, self.policy_warmup_updates):
      self.normalize(obs)
    else:
      with VecNorm.freeze():
        self.normalize(obs)
    mean = self._raw_actor(obs)
    distribution = self._raw_actor.distribution
    distribution.update(mean)
    self._replay_action = distribution.sample()
    return self._replay_action

  def process_env_step(self, obs, rewards, dones, extras):
    transition = extras["transition"]
    action = self._replay_action
    clip = self.env.clip_actions
    if clip is not None:
      action = action.clamp(-clip, clip)
    row = dict(
      state=self._replay_state,
      action=action,
      done=dones.bool(),
      pushed=transition["pushed"],
      proprio=self._replay_proprio,
      context=self._replay_context,
      binary_targets=transition["binary_targets"],
    )
    if self.dynamics.qacc_dim:
      row["ankle_qacc"] = transition["ankle_qacc"]
    row.update(self._replay_policy)
    self.replay.append(TensorDict(row, [self.env.num_envs]))
    self.world_model_trainer.observe(self._replay_state, action)

  def compute_returns(self, obs):
    # The native runner calls this hook even when collecting without PPO.
    pass

  @torch.no_grad()
  def _update_actor_ema(self):
    # Outside CUDA capture. Initialize only after seed loading, broadcast
    # and the first real actor update. Use current normalization buffers.
    params = dict(self._raw_actor.named_parameters())
    if not self.ema_params:
      self.ema_params = {k: p.detach().clone() for k, p in params.items()}
    else:
      torch._foreach_lerp_(
        list(self.ema_params.values()),
        [params[k] for k in self.ema_params],
        1 - self.ema_decay,
      )
    self.ema_updates += 1

  def update(self):
    info = {}
    cfg = self.algorithm_cfg
    if cfg.get("actor_lr_end") is not None:
      self.learning_rate = actor_cosine_lr(
        self.num_updates + 1,
        cfg["actor_cosine_start"],
        self.schedule_steps,
        cfg["learning_rate"],
        cfg["actor_lr_end"],
      )
      for opt in self.actor_opts:
        for group in opt.param_groups:
          group["lr"] = self.learning_rate
      info["actor/lr"] = self.learning_rate
    horizon, batches, batch_size = (
      cfg["wm_horizon"],
      cfg["wm_batches"],
      cfg["wm_batch_size"],
    )
    if self.replay.steps >= horizon:
      self.world_model_budget += self.env.num_envs * cfg["replay_ratio"]
    cost = batches * batch_size * horizon
    trainer = self.world_model_trainer
    while self.world_model_budget >= cost:
      self.world_model_budget -= cost
      metrics = trainer.fit_world_model(
        self.replay.sample(
          horizon, batch_size, keys=trainer.window_keys, batches=batches
        )
      )
      if metrics is None:
        continue
      info.update(metrics)
      if trainer.updates > self.policy_warmup_updates:
        start = self.replay.starts(
          cfg["policy_batch_size"],
          history_length=self.policy_trainer.history_length,
        )
        if start is None:
          continue
        info.update(self.policy_trainer.fit_policy(start))
        self._raw_actor.distribution.project_std()
        if cfg.get("actor_ema_decay") is not None:
          self._update_actor_ema()
          info["actor/ema_updates"] = self.ema_updates
    info["world_model/updates"] = trainer.updates
    # Count completed collection iterations for checkpoints, not optimizer steps.
    self.num_updates += 1
    info.update(self._raw_actor.distribution.metrics(self.joint_names))
    info.update(self.env.metrics.stats_ema)
    info["replay/steps"] = self.replay.steps
    info["replay/size"] = len(self.replay)
    return info

  def save(self):
    state = {
      "actor_state_dict": self._raw_actor.state_dict(),
      "critic_state_dict": self._raw_critic.state_dict(),
      "world_model_state_dict": self.dynamics.state_dict(),
      "actor_optimizer_state_dict": [opt.state_dict() for opt in self.actor_opts],
      "critic_optimizer_state_dict": [opt.state_dict() for opt in self.critic_opts],
      "world_model_optimizer_state_dict": [opt.state_dict() for opt in self.wm_opts],
      "completed_iterations": self.num_updates,
      "world_model_updates": self.world_model_trainer.updates,
    }
    if self.ema_decay is not None:
      state["ema_updates"] = self.ema_updates
      state["actor_ema_state_dict"] = {**state["actor_state_dict"], **self.ema_params}
    return state

  def load(self, loaded_dict, load_cfg=None, strict=True):
    if load_cfg is None:
      load_cfg = dict.fromkeys(
        ("actor", "critic", "world_model", "optimizer", "iteration"), True
      )
    for name, model, opts in (
      ("actor", self._raw_actor, self.actor_opts),
      ("critic", self._raw_critic, self.critic_opts),
      ("world_model", self.dynamics, self.wm_opts),
    ):
      if load_cfg.get(name):
        model.load_state_dict(loaded_dict[f"{name}_state_dict"], strict=strict)
      if load_cfg.get("optimizer"):
        for opt, state in zip(
          opts, loaded_dict[f"{name}_optimizer_state_dict"], strict=True
        ):
          # Capture mode belongs to the current run. Restore moments and LR
          # without inheriting the checkpoint's eager/graph execution choice.
          if "capturable" in opt.defaults:
            state = dict(
              state,
              param_groups=[
                dict(group, capturable=opt.defaults["capturable"])
                for group in state["param_groups"]
              ],
            )
          opt.load_state_dict(state)
    if load_cfg.get("actor") and self.ema_decay is not None:
      self.ema_updates = int(loaded_dict.get("ema_updates", 0))
      self.ema_params = {}
      if self.ema_updates:
        avg = loaded_dict["actor_ema_state_dict"]
        self.ema_params = {
          k: avg[k].detach().to(p).clone()
          for k, p in self._raw_actor.named_parameters()
        }
    if load_cfg.get("optimizer"):
      self.learning_rate = self.actor_opts[0].param_groups[0]["lr"]
    if load_cfg.get("iteration"):
      self.num_updates = loaded_dict["completed_iterations"]
      if load_cfg.get("world_model"):
        self.world_model_trainer.updates = loaded_dict["world_model_updates"]
    return load_cfg.get("iteration", False)
