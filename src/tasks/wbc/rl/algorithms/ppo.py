"""RSL-RL PPO extensions for WBC grouped returns and update rules."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from tensordict import TensorDict
from torch.nn.parallel import DistributedDataParallel as DDP

from mjlab.rl import RslRlPpoAlgorithmCfg
from src.tasks.wbc.rl.models.factory import make_models

from ..modules.normalization import VecNorm
from ..storage.rollout_storage import GroupedRolloutStorage, make_batch
from ..utils import distributed as aa
from .gae import GAE
from .optim import MuonAdamWWrapper

ACTION_KEY = "action"
REWARD_KEY = ("next", "reward")
TERM_KEY = ("next", "terminated")
DONE_KEY = ("next", "done")


def _ppo_probability_ratio(log_ratio):
  bounded = torch.where(
    torch.isfinite(log_ratio), log_ratio.clamp(-20.0, 20.0), log_ratio
  )
  return torch.exp(bounded)


def validate_value_chunk_size(chunk: int | None) -> None:
  if chunk is not None and (type(chunk) is not int or chunk < 1):
    raise ValueError("value_chunk_size must be None or a positive integer.")


class GroupedPPO(PPO):
  @staticmethod
  def construct_algorithm(obs, env, cfg, device):
    cfg["algorithm"]["rnd_cfg"] = None
    cfg["algorithm"]["symmetry_cfg"] = None
    models = make_models(obs, env, cfg, device, sync_batch=True)
    storage = GroupedRolloutStorage(
      "rl",
      env.num_envs,
      cfg["num_steps_per_env"],
      obs,
      [env.num_actions],
      device,
    )
    return GroupedPPO(*models, storage, env, cfg, device)

  def __init__(self, actor, critic, storage, env, runner_cfg, device):
    algorithm = runner_cfg["algorithm"]
    native_keys = {f.name for f in fields(RslRlPpoAlgorithmCfg)} - {
      "class_name",
      "share_cnn_encoders",
      "optimizer",
    }
    # Reuse the base configuration/lifecycle, replacing only the optimizer policy.
    super().__init__(
      actor,
      critic,
      storage,
      device=device,
      optimizer="adam",
      multi_gpu_cfg=runner_cfg["multi_gpu"],
      **{key: algorithm[key] for key in native_keys},
    )
    if (
      algorithm["optimizer"] != "muon"
      or self.use_clipped_value_loss
      or self.normalize_advantage_per_mini_batch
    ):
      raise ValueError(
        "WBC requires Muon, unclipped values, and global advantage normalization"
      )
    if algorithm["value_loss_coef"] != 1.0 or algorithm["share_cnn_encoders"]:
      raise ValueError("Unsupported WBC value/CNN configuration")
    self.env = env
    self.num_updates = 0
    # Native storage requires values, but we evaluate the critic after rollout.
    self._placeholder_values = torch.zeros(env.num_envs, 1, device=device)
    self.reward_groups = list(env.cfg.reward_groups)
    self.reward_scales = torch.ones(len(self.reward_groups), device=device)
    self.reward_scales /= self.reward_scales.sum()
    self.gae = GAE(self.gamma, self.lam)
    self.vecnorms = actor.normalizers
    self.joint_names = env.unwrapped.action_manager.get_term("action").joint_names
    self.actor_parameters = actor.update_parameters()
    self.critic_parameters = critic.update_parameters()
    self.optimizer = MuonAdamWWrapper(
      {"actor": self.actor_parameters, "critic": self.critic_parameters},
      self.learning_rate,
    )
    for key in (
      "desired_kl_end",
      "epoch_kl_early_stop",
      "kl_lr_high_threshold_ratio",
      "entropy_coef_end",
      "value_chunk_size",
      "train_amp_dtype",
    ):
      setattr(self, key, algorithm[key])
    self.initial_desired_kl = self.desired_kl
    self.entropy_coef_start = self.entropy_coef
    self.entropy_decay_start = (
      algorithm["entropy_decay_start"] * runner_cfg["max_iterations"]
    )
    self.entropy_decay_end = (
      algorithm["entropy_decay_end"] * runner_cfg["max_iterations"]
    )
    if self.is_multi_gpu:
      rank = runner_cfg["multi_gpu"]["local_rank"]
      kwargs = dict(
        device_ids=[rank],
        output_device=rank,
        broadcast_buffers=False,
        find_unused_parameters=False,
        bucket_cap_mb=algorithm["ddp_bucket_cap_mb"],
        gradient_as_bucket_view=algorithm["ddp_gradient_as_bucket_view"],
      )
      self.actor, self.critic = DDP(actor, **kwargs), DDP(critic, **kwargs)

  def normalize(self, obs):
    for key, norm in self.vecnorms.items():
      obs[key] = norm(obs[key])
    return obs

  def act(self, obs):
    self.env.unwrapped.current_iter = (
      self.num_updates * self.storage.num_transitions_per_env + self.storage.step
    )
    self.normalize(obs)
    mean = self._raw_actor(obs)
    distribution = self._raw_actor.distribution
    distribution.update(mean)
    actions = distribution.sample()
    self.transition.observations = obs
    self.transition.actions = actions
    self.transition.actions_log_prob = distribution.log_prob(actions)
    self.transition.distribution_params = distribution.params
    self.transition.values = self._placeholder_values
    return actions

  def process_env_step(self, obs, rewards, dones, extras):
    self.transition.rewards, self.transition.dones = rewards, dones
    self.storage.add_transition(self.transition, extras["transition"])
    self.transition.clear()

  @torch.no_grad()
  def _values(self, data):
    flat = data.reshape(-1)
    chunk = self.value_chunk_size
    validate_value_chunk_size(chunk)
    if chunk is None or flat.numel() <= chunk:
      values = self._raw_critic(flat)
    else:
      values = torch.empty(flat.numel(), len(self.reward_groups), device=self.device)
      for start in range(0, flat.numel(), chunk):
        values[start : start + chunk] = self._raw_critic(flat[start : start + chunk])
    return values.view(*data.batch_size, -1)

  @VecNorm.freeze()
  def compute_returns(self, obs):
    self.data = self.storage.batch()
    values = self._values(self.data)
    last_value = self._raw_critic(self.normalize(obs.copy()))
    next_values = torch.empty_like(values)
    next_values[:, :-1].copy_(values[:, 1:])
    next_values[:, -1].copy_(last_value)
    self.data["state_value"] = values
    self.data["next", "state_value"] = torch.where(
      self.data["next", "done"], values, next_values
    )

  def update(self):
    info = self.train_policy(self.data)
    if "loco/motion_quality" in getattr(self.env.cfg, "rewards", {}):
      quality = self.env.unwrapped.reward_manager.get_term_cfg("loco/motion_quality")
      info.update(quality.func.metrics(self.env.metrics.last_invalid))
      info["controlled/nominal_local_batch"] = self.data.numel()
      info["controlled/global_batch"] = self.data.numel() * aa.get_world_size()
      info["controlled/valid_rows"] = (~self.data["is_init"]).sum().item()
    self.data = None
    self.num_updates += 1
    info.update(self._raw_actor.distribution.metrics(self.joint_names))
    info.update(self.env.metrics.stats_ema)
    self.storage.clear()
    return info

  def save(self):
    return {**super().save(), "completed_iterations": self.num_updates}

  def load(self, loaded_dict, load_cfg=None, strict=True):
    resume = super().load(loaded_dict, load_cfg, strict)
    if resume:
      self.num_updates = loaded_dict["completed_iterations"]
      self.learning_rate = next(
        group["lr"] for group in self.optimizer.param_groups if group["role"] == "actor"
      )
    return resume

  def train_policy(self, tensordict: TensorDict):
    self._compute_advantage(tensordict)
    # Filter once. tensor_split gives the same per-rank sizes every epoch,
    # even if resets leave a rank without samples in one or more batches.
    valid = (~tensordict["is_init"]).flatten().nonzero().flatten()
    sizes = [len(chunk) for chunk in valid.tensor_split(self.num_mini_batches)]
    if self.is_multi_gpu:
      counts = torch.tensor(sizes, device=self.device)
      dist.all_reduce(counts)
      sizes = counts.tolist()
    if not sum(sizes):
      return {"actor/epochs_completed": 0}
    inputs = tensordict.select(
      *self.vecnorms, ACTION_KEY, "action_log_prob", "loc", "scale", "adv", "ret"
    )
    inputs["reward"] = tensordict[REWARD_KEY]

    current_iter = self.num_updates
    if current_iter <= self.entropy_decay_start:
      schedule_progress = 0.0
    elif current_iter >= self.entropy_decay_end:
      schedule_progress = 1.0
    else:
      schedule_progress = (current_iter - self.entropy_decay_start) / (
        self.entropy_decay_end - self.entropy_decay_start
      )
    self.entropy_coef = (
      self.entropy_coef_start
      + (self.entropy_coef_end - self.entropy_coef_start) * schedule_progress
    )
    kl_high_threshold_ratio = self.kl_lr_high_threshold_ratio
    if self.initial_desired_kl is not None:
      desired_kl_end = (
        self.initial_desired_kl if self.desired_kl_end is None else self.desired_kl_end
      )
      self.desired_kl = (
        self.initial_desired_kl
        + (desired_kl_end - self.initial_desired_kl) * schedule_progress
      )

    epoch_p90 = None
    early_stop = False
    epochs = []
    for _ in range(self.num_learning_epochs):
      batches = make_batch(inputs, self.num_mini_batches, valid)
      # DDP averages gradients, so normalize each local sum by global_count / world.
      updates = [
        self._update_ppo(batch, self.gpu_world_size / size)
        for batch, size in zip(batches, sizes, strict=True)
        if size
      ]
      keys = tuple(updates[0])
      metrics = torch.stack([torch.stack(tuple(row.values())) for row in updates])
      if self.is_multi_gpu:
        dist.all_reduce(metrics)
        metrics.div_(self.gpu_world_size)
      epochs.append(metrics)
      if self.epoch_kl_early_stop and self.desired_kl is not None:
        epoch_p90 = torch.quantile(metrics[:, keys.index("actor/kl")], 0.9).item()
        if epoch_p90 > self.desired_kl * kl_high_threshold_ratio:
          early_stop = True
          break

    # Recover whole-batch diagnostics from the same global, valid samples.
    # Small tensors move together to avoid a host sync per scalar.
    results = dict(zip(keys, torch.cat(epochs).cpu().T, strict=True))
    weights = torch.tensor([n for n in sizes if n] * len(epochs), dtype=torch.float32)
    weights /= weights.sum()
    infos = {key: values.dot(weights).item() for key, values in results.items()}
    count = sum(sizes)
    for name in self.reward_groups:
      prefix = f"critic/{name}"
      variance = results[f"{prefix}.second"] - results[f"{prefix}.ret_mean"].square()
      mse = results[f"{prefix}.value_loss"]
      explained = torch.where(variance > 0, 1 - mse / variance, 0.0)
      infos[f"{prefix}.explained_var"] = explained.dot(weights).item()
      variance = infos.pop(f"{prefix}.second") - infos[f"{prefix}.ret_mean"] ** 2
      infos[f"{prefix}.ret_std"] = (max(variance, 0) * count / max(count - 1, 1)) ** 0.5
    kl_updates = results["actor/kl"]
    clamp_updates = results["actor/clamp_ratio"]
    infos["actor/kl_update_max"] = kl_updates.max().item()
    infos["actor/kl_update_p90"] = torch.quantile(kl_updates, 0.9).item()
    infos["actor/kl_update_last"] = kl_updates[-1].item()
    infos["actor/clamp_ratio_update_max"] = clamp_updates.max().item()
    if self.schedule == "adaptive" and self.desired_kl is not None:
      mean_kl = infos["actor/kl"]
      tail_kl = infos["actor/kl_update_p90"]
      if tail_kl > (self.desired_kl * kl_high_threshold_ratio):
        self.learning_rate = self.learning_rate / 1.2
      elif 0.0 < mean_kl < self.desired_kl / 2.0 and (tail_kl < self.desired_kl):
        self.learning_rate = min(1e-2, self.learning_rate * 1.2)
      for group in self.optimizer.param_groups:
        if group["role"] == "actor":
          group["lr"] = self.learning_rate
    infos["actor/lr"] = self.learning_rate
    infos["actor/entropy_coef"] = self.entropy_coef
    infos["actor/kl_high_threshold_ratio"] = kl_high_threshold_ratio
    if self.desired_kl is not None:
      infos["actor/desired_kl"] = self.desired_kl
      infos["actor/kl_high_threshold"] = self.desired_kl * kl_high_threshold_ratio
    infos["actor/epochs_completed"] = len(epochs)
    infos["actor/kl_early_stop"] = float(early_stop)
    if epoch_p90 is not None:
      infos["actor/kl_epoch_last_p90"] = epoch_p90

    return dict(sorted(infos.items()))

  @torch.no_grad()
  def _compute_advantage(self, tensordict: TensorDict):
    values = tensordict["state_value"]
    next_values = tensordict["next", "state_value"]

    rewards = tensordict[REWARD_KEY]
    if isinstance(rewards, TensorDict):
      rewards = torch.cat(
        [rewards[group_name] for group_name in self.reward_groups], dim=-1
      )
      tensordict.set(REWARD_KEY, rewards)
    discount = tensordict["next", "discount"]
    terms = tensordict[TERM_KEY]
    dones = tensordict[DONE_KEY]

    adv, ret = self.gae(rewards, terms, dones, values, next_values, discount)

    def _global_mean_std(x, mask):
      count = mask.sum().float()
      total = (x * mask.unsqueeze(-1)).sum(dim=(0, 1))
      squared = (x * x * mask.unsqueeze(-1)).sum(dim=(0, 1))
      count = count.expand_as(total)
      if aa.is_distributed():
        stats = torch.stack([total, squared, count])
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total, squared, count = stats
      count = count.clamp_min(1)
      mean = total / count
      var = (squared / count) - (mean * mean)
      return mean, var.clamp_min(0.0).sqrt()

    mask = ~tensordict["is_init"].squeeze(-1)

    adv *= self.reward_scales
    adv_sum = adv.sum(dim=2, keepdim=True)
    mean, std = _global_mean_std(adv_sum, mask)
    tensordict.set("adv", (adv_sum - mean) / (std + 1e-5))
    tensordict.set("ret", ret)
    return tensordict

  def _train_autocast(self):
    if self.train_amp_dtype is None:
      return nullcontext()
    return torch.autocast(
      device_type=torch.device(self.device).type,
      dtype=torch.bfloat16,
      enabled=torch.device(self.device).type == "cuda",
    )

  def _update_ppo(self, tensordict: TensorDict, scale: float):
    # Empty local batches contribute zero gradients to the same DDP collectives.
    distribution = self._raw_actor.distribution
    with self._train_autocast():
      distribution.update(self.actor(tensordict))
      log_probs = distribution.log_prob(tensordict[ACTION_KEY])
      entropy = distribution.entropy.float().sum() * scale

    log_ratio = (log_probs.float() - tensordict["action_log_prob"]).unsqueeze(-1)
    ratio = _ppo_probability_ratio(log_ratio)
    adv = tensordict["adv"]
    surr1 = adv * ratio
    surr2 = adv * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
    policy_loss = -torch.min(surr1, surr2).sum() * scale

    targets = tensordict["ret"]
    with self._train_autocast():
      values = self.critic(tensordict)
    value_loss = F.mse_loss(targets, values.float(), reduction="none").sum(0) * scale
    loss = policy_loss - self.entropy_coef * entropy + value_loss.mean()

    self.optimizer.zero_grad()
    loss.backward()
    actor_grad_norm = nn.utils.clip_grad_norm_(
      self.actor_parameters,
      self.max_grad_norm,
      error_if_nonfinite=True,
    )
    critic_grad_norm = nn.utils.clip_grad_norm_(
      self.critic_parameters,
      self.max_grad_norm,
      error_if_nonfinite=True,
    )
    self.optimizer.step()
    distribution.project_std()

    with torch.no_grad():
      clipfrac = ((ratio - 1.0).abs() > self.clip_param).float().sum() * scale
      old = (tensordict["loc"], tensordict["scale"])
      kl = distribution.kl_divergence(old, distribution.params).sum() * scale
      first, second = targets.sum(0) * scale, targets.square().sum(0) * scale
      negative = (tensordict["reward"] <= 0).float().sum(0) * scale

    info = {
      "actor/policy_loss": policy_loss.detach(),
      "actor/clamp_ratio": clipfrac,
      "actor/entropy": entropy.detach(),
      "actor/mean_std": distribution.std.detach().mean(-1).sum() * scale,
      "actor/kl": kl,
      "opt/grad_norm.actor": actor_grad_norm.detach(),
      "opt/grad_norm.critic": critic_grad_norm.detach(),
    }
    for i, name in enumerate(self.reward_groups):
      info[f"critic/{name}.ret_mean"] = first[i]
      info[f"critic/{name}.neg_rew_ratio"] = negative[i]
      info[f"critic/{name}.second"] = second[i]
      info[f"critic/{name}.value_loss"] = value_loss[i].detach()
    return info
