"""Native mjlab training lifecycle with WBC checkpoint metadata."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.distributed as dist

from mjlab.rl import MjlabOnPolicyRunner

from ..export import deployment_config
from ..modules.normalization import ObservationNormalizer
from .logger import JsonlLogger


class OnPolicyRunner(MjlabOnPolicyRunner):
  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    train_cfg["check_for_nan"] = False  # Wrapper handles off/error/sanitize.
    super().__init__(env, train_cfg, log_dir, device)
    self.logger = JsonlLogger(
      log_dir,
      self.cfg,
      env.cfg,
      env.num_envs,
      self.is_distributed,
      self.gpu_world_size,
      self.gpu_global_rank,
      device,
      metrics=env.metrics,
      vecnorms=self.alg.vecnorms,
    )
    if (initial := train_cfg.get("sparse_initial")) and not train_cfg["resume"]:
      from src.tasks.wbc.rl.sparse_initial import load_sparse_initial

      load_sparse_initial(self.alg, Path(initial), restore_gae=hasattr(self.alg, "gae"))
      self.alg.get_policy().distribution.project_std()
      env.unwrapped.seed(train_cfg["seed"])
    self._prepared = False

  def learn(self, num_learning_iterations, init_at_random_ep_len=False):
    if init_at_random_ep_len:
      raise ValueError("WBC initializes episode lengths to zero")
    if not self._prepared:
      self.env.reset()
      self._prepared = True
      if (
        not self.alg.num_updates
        and self.logger.log_dir is not None
        and not self.logger.disable_logs
      ):
        Path(self.logger.log_dir).mkdir(parents=True, exist_ok=True)
        self.save(str(Path(self.logger.log_dir) / "checkpoint_0.pt"))
    original = self.cfg
    # RSL-RL calls save with a zero-based index. Check completed updates instead.
    self._interval = original["save_interval"]
    self._final = self.alg.num_updates + num_learning_iterations
    self.cfg = dict(original, save_interval=1)
    try:
      super().learn(num_learning_iterations, init_at_random_ep_len=False)
    finally:
      self.cfg = original
      self._interval = None
    if self.is_distributed and self.cfg["algorithm"].get("cuda_graph"):
      # Free captured NCCL collectives before destroying the process group.
      torch.cuda.synchronize()
      dist.barrier()
      for trainer in (self.alg.policy_trainer, self.alg.world_model_trainer):
        capture = getattr(trainer, "captured_update", None)
        if capture is not None and capture.graph is not None:
          capture.graph.reset()
          capture.graph = None
      dist.barrier()

  def save(self, path, infos=None):
    cfg = self.cfg
    if interval := getattr(self, "_interval", None):
      step = self.alg.num_updates
      if step % interval and step != self._final:
        return
      if step == getattr(self, "_last_save", None):
        return
      cfg = dict(cfg, save_interval=interval)
    # Native saves occur after an update: name files by completed updates.
    path = Path(path).with_name(f"checkpoint_{self.alg.num_updates}.pt")
    infos = {
      **(infos or {}),
      "runner_cfg": cfg,
      "obs_shapes": {
        key: list(value.shape[1:]) for key, value in self.env.get_observations().items()
      },
      "deployment": deployment_config(self.env, self.alg.get_policy()),
    }
    if interval and not cfg["upload_model"]:
      temporary = path.with_suffix(".pt.tmp")
      super().save(str(temporary), infos)
      temporary.replace(path)
    else:
      super().save(str(path), infos)
    self._last_save = self.alg.num_updates
    latest = path.with_name("checkpoint_latest.pt")
    link = latest.with_suffix(".pt.tmp")
    link.unlink(missing_ok=True)
    link.symlink_to(path.name)
    link.replace(latest)

  def load(self, *args, **kwargs):
    infos = super().load(*args, **kwargs)
    robot = infos["deployment"].get("robot", "g1")
    if robot != self.env.unwrapped.cfg.robot_name:
      raise ValueError(
        f"Cannot resume {self.env.unwrapped.cfg.robot_name} from a {robot} checkpoint"
      )
    self.alg.get_policy().distribution.project_std()
    self.current_learning_iteration = self.alg.num_updates
    return infos

  def get_inference_policy(self, device=None):
    actor = super().get_inference_policy()
    # The Gaussian caches tensors with grad_fn after an update. Inference only
    # needs its deterministic mean, so omit that cache when copying the model.
    policy = copy.deepcopy(actor, {id(actor.distribution): None}).to(device).eval()
    policy.obs_normalizer = ObservationNormalizer(
      policy.normalizers, policy.obs_groups, policy.obs_sizes
    )
    return policy
