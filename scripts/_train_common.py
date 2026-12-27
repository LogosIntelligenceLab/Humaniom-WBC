"""Shared process launch and on-policy training for the task entry points."""

import logging
import os
from argparse import ArgumentParser
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

import tyro

import mjlab
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.wrappers import VideoRecorder
from src.tasks.wbc.motion.config import load_motion_config
from src.tasks.wbc.wbc_env_cfg import make_wbc_env
from src.tasks.wbc_supermimic.rl.config import SuperMimicRunnerCfg
from src.utils.compile_cache import (
  configure_compiler_cache,
  configure_training_compiler,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  motion_config: Path
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  torchrunx_log_dir: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])
  log_dir: Path | None = None
  stop_after: int | None = None
  dry_run: bool = False
  motion_rank_manifest: str | None = None
  checkpoint: Path | None = None
  """Resume from a checkpoint. Iteration counts specify additional updates."""
  num_envs: int | None = None
  max_iterations: int | None = None
  seed: int | None = None
  checkpoint_interval: int | None = None

  @classmethod
  def from_task(cls, task_id: str) -> Self:
    env_cfg = load_env_cfg(task_id)
    agent_cfg = replace(load_rl_cfg(task_id), logger="tensorboard")
    return cls(
      env=env_cfg,
      agent=agent_cfg,
      motion_config=CONFIG_DIR / f"example_{env_cfg.robot_name}.yaml",
    )


def validate_train_config(cfg: TrainConfig) -> None:
  if cfg.video and (cfg.video_interval <= 0 or cfg.video_length <= 0):
    raise ValueError("Video interval and length must be positive.")
  if (
    min(cfg.env.scene.num_envs, cfg.agent.max_iterations, cfg.agent.save_interval) <= 0
  ):
    raise ValueError("Environment, iteration, and checkpoint counts must be positive.")
  if cfg.agent.clip_actions is not None and cfg.agent.clip_actions <= 0:
    raise ValueError("clip_actions must be positive when set.")
  if cfg.stop_after is not None and cfg.stop_after <= 0:
    raise ValueError("stop_after must be positive.")
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True


def save_configs(log_dir: Path, env: ManagerBasedRlEnvCfg, agent: RslRlBaseRunnerCfg):
  dump_yaml(log_dir / "params" / "env.yaml", asdict(env))
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent))


def _load_checkpoint(runner, path, device):
  import torch.distributed as dist

  # External torchrun workers may have started on opposite sides of a save.
  if dist.is_initialized():
    paths = [path]
    dist.broadcast_object_list(paths, src=0)
    path = paths[0]
  print(f"[INFO]: Loading model checkpoint from: {path}")
  runner.load(str(path), map_location=device)


def run_on_policy(
  task_id: str,
  cfg: TrainConfig,
  log_dir: Path,
  resume_path: Path | None,
  *,
  wrap_env: type[RslRlVecEnvWrapper],
) -> None:
  import torch
  import torch.distributed as dist

  rank = int(os.environ.get("RANK", "0"))
  seed = cfg.agent.seed + rank
  visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
  if visible_devices == "" or (
    visible_devices is None and not torch.cuda.is_available()
  ):
    device = "cpu"
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)

  # Use the TF32 API supported by the pinned PyTorch Inductor release.
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True
  torch.backends.cudnn.benchmark = True
  if isinstance(cfg.agent, SuperMimicRunnerCfg) and cfg.agent.algorithm.compile:
    configure_training_compiler()
  else:
    configure_compiler_cache()
  cfg.agent.seed = cfg.env.seed = seed
  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  env = None
  failed = False
  try:
    render_mode = "rgb_array" if cfg.video and rank == 0 else None
    env = make_wbc_env(cfg.env, device, render_mode=render_mode)
    # Only record videos on rank 0 to avoid multiple workers writing to the same files.
    if cfg.video and rank == 0:
      env = VideoRecorder(
        env,
        video_folder=Path(log_dir) / "videos" / "train",
        step_trigger=lambda step: step % cfg.video_interval == 0,
        video_length=cfg.video_length,
        disable_logger=True,
      )
      print("[INFO] Recording videos during training.")

    env = wrap_env(env, clip_actions=cfg.agent.clip_actions)

    runner_cls = load_runner_cls(task_id)
    if runner_cls is None:
      runner_cls = MjlabOnPolicyRunner

    # RSL-RL 5 mutates agent_cfg during runner construction. Serialize it first.
    if rank == 0:
      save_configs(log_dir, cfg.env, cfg.agent)

    runner = runner_cls(env, asdict(cfg.agent), str(log_dir), device)

    if (Path(".git") / "HEAD").is_file():
      runner.add_git_repo_to_log(__file__)
    if cfg.agent.resume:
      _load_checkpoint(runner, resume_path, device)

    runner.learn(
      num_learning_iterations=min(
        cfg.stop_after or cfg.agent.max_iterations, cfg.agent.max_iterations
      ),
      init_at_random_ep_len=False,
    )
  except BaseException:
    failed = True
    logging.exception("Training failed on rank %s", rank)
    raise
  finally:
    distributed = dist.is_initialized()
    # If a rank failed, its peers may still be inside a collective. Let the
    # process launcher tear them down rather than blocking on NCCL cleanup.
    if not (failed and distributed):
      if env is not None:
        env.close()
      if distributed:
        dist.destroy_process_group()


def launch_workers(
  task_id: str,
  args: TrainConfig,
  worker: Callable[[str, TrainConfig, Path, Path | None], None],
) -> None:
  if args.dry_run:
    import yaml

    print(
      yaml.dump({"env": asdict(args.env), "agent": asdict(args.agent)}, sort_keys=False)
    )
    return

  # Create log directory once before launching workers.
  log_root_path = (Path("logs") / "rsl_rl" / args.agent.experiment_name).resolve()
  externally_launched = "LOCAL_RANK" in os.environ and "RANK" in os.environ
  if externally_launched:
    # All nodes must use the same run name, regardless of their wall clocks.
    run_id = Path(os.environ.get("TORCHELASTIC_RUN_ID", "") or "external").name
    log_dir_name = f"distributed_{run_id}"
  else:
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = (
    args.log_dir.expanduser().resolve()
    if args.log_dir
    else log_root_path / log_dir_name
  )
  # torchrunx creates its log directory before workers start. Resolve here so
  # load_run='.*' cannot select that new, empty directory as the latest run.
  primary = int(os.environ.get("RANK", "0")) == 0
  resume_path = args.checkpoint
  if primary and args.agent.resume and resume_path is None:
    resume_path = get_checkpoint_path(
      log_dir.parent, args.agent.load_run, args.agent.load_checkpoint
    ).resolve(strict=True)
  if primary and (log_dir / "params" / "env.yaml").exists():
    raise FileExistsError(f"Run already exists: {log_dir}")

  os.environ.setdefault("MUJOCO_GL", "egl")
  if externally_launched:
    # torchrun owns device visibility and worker launch in this mode.
    worker(task_id, args, log_dir, resume_path)
    return

  # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # Set environment variables for all modes.
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))

  if num_gpus <= 1:
    # CPU or single GPU: run directly without torchrunx.
    worker(task_id, args, log_dir, resume_path)
  else:
    # Multi-GPU: use torchrunx.
    import torchrunx

    # torchrunx redirects stdout to logging.
    logging.basicConfig(level=logging.INFO)

    os.environ.setdefault(
      "TORCHRUNX_LOG_DIR", args.torchrunx_log_dir or str(log_dir / "torchrunx")
    )
    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # Let rsl_rl handle process group initialization.
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY
      + ("MUJOCO*", "WBC_*", "SUPERMIMIC_*", "WARP_CACHE_PATH", "TRITON_CACHE_DIR"),
    ).run(worker, task_id, args, log_dir, resume_path)


def prepare_train_config(cfg: TrainConfig) -> TrainConfig:
  """Apply common overrides to a private copy supplied by the task registry."""
  env, agent = cfg.env, cfg.agent
  if cfg.num_envs is not None:
    env.scene.num_envs = cfg.num_envs
  if cfg.seed is not None:
    agent.seed = cfg.seed
  if cfg.max_iterations is not None:
    agent.max_iterations = cfg.max_iterations
  if cfg.checkpoint_interval is not None:
    agent.save_interval = cfg.checkpoint_interval
  if cfg.checkpoint is not None:
    cfg = replace(cfg, checkpoint=cfg.checkpoint.expanduser().resolve(strict=True))
    agent.resume = True
  if agent.sparse_initial:
    if env.robot_name != "g1":
      raise ValueError("The Sparse initialization checkpoint is G1-only.")
    if agent.resume or "sparse_command" not in agent.obs_groups["actor"]:
      raise ValueError("Sparse initialization is only for a fresh Sparse training run.")
    agent.sparse_initial = str(
      Path(agent.sparse_initial).expanduser().resolve(strict=True)
    )
  env.total_iters = agent.max_iterations
  motion = env.commands["motion"]
  motion.motion = load_motion_config(cfg.motion_config)
  if cfg.motion_rank_manifest:
    motion.rank_manifest = str(Path(cfg.motion_rank_manifest).expanduser().resolve())
  elif cfg.motion_config.resolve().with_name("rank0.json").is_file():
    motion.rank_manifest = str(cfg.motion_config.resolve().with_name("rank{rank}.json"))
  used = {name for group in agent.obs_groups.values() for name in group}
  env.observations = {k: v for k, v in env.observations.items() if k in used}
  validate_train_config(cfg)
  if min(agent.log_interval, agent.num_steps_per_env) < 1:
    raise ValueError("Logging and rollout intervals must be positive.")
  alg = agent.algorithm
  if min(alg.num_learning_epochs, alg.num_mini_batches, alg.max_grad_norm) <= 0:
    raise ValueError("Epochs, minibatches and gradient clipping must be positive.")
  if isinstance(agent, SuperMimicRunnerCfg):
    from src.tasks.wbc_supermimic.rl.algorithms.optim import actor_cosine_lr

    if alg.policy_horizon * alg.policy_batch_size < alg.num_mini_batches:
      raise ValueError("Each imagined critic minibatch needs at least one transition.")
    if agent.num_steps_per_env != 1:
      raise ValueError("SuperMimic collects one real step per iteration.")
    if not 2 <= alg.wm_horizon <= alg.replay_capacity:
      raise ValueError("World model horizon must be between 2 and replay capacity.")
    if (
      min(
        alg.wm_batches,
        alg.wm_batch_size,
        alg.replay_ratio,
        alg.policy_batch_size,
        alg.policy_horizon,
      )
      <= 0
      or alg.policy_warmup_groups < 0
    ):
      raise ValueError("Invalid world model or imagination batch settings.")
    if alg.actor_lr_end is not None:
      actor_cosine_lr(
        0,
        alg.actor_cosine_start,
        alg.actor_cosine_stop,
        alg.learning_rate,
        alg.actor_lr_end,
      )
  else:
    from src.tasks.wbc.rl.algorithms.ppo import validate_value_chunk_size

    validate_value_chunk_size(alg.value_chunk_size)
    if agent.num_steps_per_env < 2 or (
      alg.num_mini_batches > agent.num_steps_per_env * env.scene.num_envs
    ):
      raise ValueError(
        "PPO needs at least two rollout steps and one sample per minibatch."
      )
  return cfg


def train(tasks: tuple[str, ...], wrapper: type[RslRlVecEnvWrapper]) -> None:
  from functools import partial

  parser = ArgumentParser(add_help=False, allow_abbrev=False)
  parser.add_argument("--task", choices=tasks, default=tasks[0])
  selected, remaining = parser.parse_known_args()
  args = tyro.cli(
    TrainConfig,
    args=remaining,
    default=TrainConfig.from_task(selected.task),
    config=mjlab.TYRO_FLAGS,
    description=f"Select --task {' or '.join(tasks)}. Default is {tasks[0]}.",
  )
  cfg = prepare_train_config(args)
  worker = partial(run_on_policy, wrap_env=wrapper)
  launch_workers(selected.task, cfg, worker)
