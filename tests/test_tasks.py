"""Task selection and defaults shared by both training commands."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from scripts._train_common import TrainConfig, prepare_train_config
from src.assets.robots import ROBOTS
from src.tasks import TASKS
from src.tasks.wbc.config import ROBOT_CONFIGS as PPO_CONFIGS
from src.tasks.wbc.rl.config import GroupedPpoCfg
from src.tasks.wbc_supermimic.config import ROBOT_CONFIGS as SUPERMIMIC_CONFIGS
from src.tasks.wbc_supermimic.rl.config import SuperMimicAlgorithmCfg


def test_registered_tasks():
  assert PPO_CONFIGS.keys() == SUPERMIMIC_CONFIGS.keys() == ROBOTS.keys()
  assert len(TASKS) == 16
  assert set(TASKS) == {
    f"{robot}-WBC{algo}{variant}"
    for robot in ("Unitree-G1", "Unitree-R1", "Unitree-H2", "RoboParty-RP1")
    for algo in ("", "-SuperMimic")
    for variant in ("", "-Sparse")
  }


@pytest.mark.parametrize("task", TASKS)
def test_training_recipe(task):
  cfg = TrainConfig.from_task(task)
  robot = task.split("-")[1].lower()
  sparse = task.endswith("-Sparse")
  configs = SUPERMIMIC_CONFIGS if "SuperMimic" in task else PPO_CONFIGS
  # Compare the dry-run representation. Each terrain has its own spec lambda.
  env = configs[robot].env_cfg(sparse=sparse)
  assert yaml.dump(asdict(cfg.env), sort_keys=False) == yaml.dump(
    asdict(env), sort_keys=False
  )
  assert cfg.agent == configs[robot].runner_cfg(sparse=sparse)
  assert cfg.agent.experiment_name == task.split("-", 1)[1].lower().replace("-", "_")
  assert cfg.env.total_iters == cfg.agent.max_iterations
  cfg = prepare_train_config(cfg)
  agent = cfg.agent
  motion = cfg.env.commands["motion"]
  command = "sparse_command" if sparse else "command"
  assert agent.obs_groups == {
    "actor": ("policy", command, "feedback"),
    "critic": ("priv", "policy", "command"),
  }
  assert set(cfg.env.observations) == {"policy", "priv", "command", "feedback", command}
  assert not agent.resume and agent.sparse_initial is None
  assert cfg.env.scene.num_envs == 4096
  assert agent.seed == 0
  assert agent.actor.hidden_dims == (1024, 1024, 1024)
  assert agent.critic.hidden_dims == (1024, 512, 512)
  assert list(motion.motion.sources) == ["take102"]
  sample = motion.motion.sources["take102"]
  root = Path(__file__).resolve().parents[1]
  assert cfg.env.robot_name == robot
  assert agent.actor.distribution_cfg["init_std"] == (0.5 if robot == "rp1" else 1.0)
  assert agent.hip_knee_std_scale == (0.5 if robot == "h2" else 1.0)
  assert cfg.motion_config == root / "configs" / f"example_{robot}.yaml"
  assert Path(sample.path) == root / "examples" / robot
  assert list(Path(sample.path).glob("*.npz")) == [Path(sample.path) / "take102.npz"]
  assert motion.rank_manifest is None
  assert cfg.env.quality_rollout_steps == 32
  if "SuperMimic" in task:
    alg = agent.algorithm
    assert isinstance(alg, SuperMimicAlgorithmCfg)
    assert alg.compile and alg.cuda_graph
    assert alg.train_amp_dtype == "bf16"
    assert cfg.env.rollout_compile == ("observations", "rewards", "nan_guard")
    assert (agent.num_steps_per_env, agent.max_iterations) == (1, 24_000)
    assert (alg.wm_horizon, alg.policy_horizon, alg.full_horizon) == (8, 32, True)
    assert alg.wm_mirror and alg.imagine_mirror
    assert alg.wm_mirror_weight == alg.actor_mirror_weight == 0.1
    assert alg.actor_ema_decay == 0.995
    assert (alg.num_learning_epochs, alg.num_mini_batches, alg.max_grad_norm) == (
      5,
      4,
      1.0,
    )
    assert (alg.actor_cosine_start, alg.actor_cosine_stop) == (6000, 24000)
  else:
    assert isinstance(agent.algorithm, GroupedPpoCfg)
    assert (agent.num_steps_per_env, agent.max_iterations) == (32, 4_000)


def test_local_config_and_overrides_are_isolated(tmp_path):
  path = tmp_path / "local.yaml"
  path.write_text("sources: {walk: {path: ./clips, weight: 1}}")
  (tmp_path / "rank0.json").write_text("{}")
  base = TrainConfig.from_task(TASKS[0])
  cfg = prepare_train_config(replace(base, motion_config=path, num_envs=8, seed=42))
  motion = cfg.env.commands["motion"]
  assert motion.rank_manifest == str(tmp_path / "rank{rank}.json")
  assert motion.motion.sources["walk"].path == str(tmp_path / "clips")
  assert cfg.env.scene.num_envs == 8 and cfg.agent.seed == 42
  assert TrainConfig.from_task(TASKS[0]).agent.seed == 0
  cfg.agent.sparse_initial = "sparse.pt"
  with pytest.raises(ValueError, match="Sparse initialization"):
    prepare_train_config(cfg)


@pytest.mark.parametrize("chunk", [0, -1, True, 1.5])
def test_invalid_ppo_value_chunk_size(chunk):
  cfg = TrainConfig.from_task(TASKS[0])
  cfg.agent.algorithm.value_chunk_size = chunk
  with pytest.raises(ValueError, match="value_chunk_size"):
    prepare_train_config(cfg)


def test_critic_minibatches_need_samples():
  cfg = TrainConfig.from_task(TASKS[2])
  alg = cfg.agent.algorithm
  alg.policy_horizon = 2
  alg.policy_batch_size = 1
  with pytest.raises(ValueError, match="transition"):
    prepare_train_config(cfg)
  alg.num_mini_batches = 2
  prepare_train_config(cfg)
