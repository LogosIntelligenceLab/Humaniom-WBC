"""Check compiled SuperMimic observations and rewards with identical RNG draws."""

import os
from pathlib import Path

import pytest
import torch

from mjlab.managers import ObservationManager
from src.tasks.wbc.mdp.rewards import WbcRewardManager
from src.tasks.wbc.motion.config import load_motion_config
from src.tasks.wbc.wbc_env_cfg import make_wbc_env
from src.tasks.wbc_supermimic.config.env_cfgs import (
  wbc_supermimic_env_cfg,
)
from src.tasks.wbc_supermimic.rl.env.vec_env import VecEnvWrapper


@pytest.mark.skipif(
  os.environ.get("WBC_TEST_TRAINING") != "1",
  reason="Set WBC_TEST_TRAINING=1 to run compiled GPU rollouts",
)
@pytest.mark.parametrize("sparse", [False, True])
@torch.inference_mode()
def test_compiled_rollout_matches_eager(sparse):
  motion = load_motion_config(
    Path(__file__).resolve().parents[1] / "configs/example_g1.yaml"
  )
  cfg = wbc_supermimic_env_cfg(motion, sparse=sparse)
  assert set(cfg.rollout_compile) == {"observations", "rewards", "nan_guard"}
  cfg.seed = 0
  cfg.scene.num_envs = 32
  raw = make_wbc_env(cfg, "cuda:0")
  try:
    env = VecEnvWrapper(raw)
    env.reset()
    env.step(torch.zeros(env.num_envs, env.num_actions, device=env.device))
    assert env.metrics.pop()["env/nonfinite_rows_total"] == 0

    manager = raw.observation_manager
    state = torch.cuda.get_rng_state()
    compiled = {key: manager.compute_group(key) for key in manager.active_terms}
    final = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(state)
    raw.cfg.rollout_compile = ()
    for key, value in compiled.items():
      eager = ObservationManager.compute_group(manager, key)
      torch.testing.assert_close(value, eager, rtol=1e-4, atol=1e-4)
    assert torch.equal(final, torch.cuda.get_rng_state())

    rewards = raw.reward_manager
    rewards.compute_terms(raw.step_dt)
    compiled_terms = rewards._step_reward.clone()
    WbcRewardManager.compute_terms(rewards, raw.step_dt)
    torch.testing.assert_close(
      compiled_terms, rewards._step_reward, rtol=1e-4, atol=1e-4
    )
    # Inject faults after simulation so they exercise the actual compiled guard.
    raw.cfg.rollout_compile = ("observations", "rewards", "nan_guard")
    record = env._record_physics

    def inject(result):
      record(result)
      raw.sim.data.qacc[0, 0] = 1e10
      raw.sim.data.overflow[1] = 1
      result["ankle_qacc"][2, 0] = torch.nan

    env._record_physics = inject
    actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    obs, reward, done, extras = env.step(actions)
    assert done[:3].all() and obs["is_init"][:3].all()
    assert (reward[:3] == 0).all()
    assert (extras["transition"]["discount"][:3] == 0).all()
    assert torch.isfinite(extras["transition"]["ankle_qacc"]).all()
    metrics = env.metrics.pop()
    assert metrics["env/nonfinite_rows"] == 1 and metrics["env/diverged_rows"] == 2
    env._record_physics = record
    env.step(actions)
    metrics = env.metrics.pop()
    assert metrics["env/nonfinite_rows"] == metrics["env/diverged_rows"] == 0
  finally:
    raw.close()
