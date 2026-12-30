"""Reference timing and real/imagined reward contracts for WBC."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.assets.robots import ROBOTS
from src.tasks.wbc.config.env_cfgs import wbc_env_cfg
from src.tasks.wbc.mdp import motion_quality, pelvis_xy, rewards, terminations
from src.tasks.wbc.mdp.actions import WbcJointPositionActionCfg
from src.tasks.wbc.mdp.rewards import WindowedRootDisplacementBuffer
from src.tasks.wbc.motion.config import MotionMixtureCfg, MotionSourceCfg
from src.tasks.wbc.motion.host_ranked import MotionSample
from src.tasks.wbc.rl.env.transition import RolloutStats
from src.tasks.wbc.rl.env.vec_env import VecEnvWrapper
from src.tasks.wbc.utils.math import (
  matrix_from_quat,
  quat_from_euler_xyz,
  quat_from_yaw,
  twist_yaw_quat,
)
from src.tasks.wbc.wbc_env_cfg import make_wbc_env
from src.tasks.wbc_supermimic.config.env_cfgs import (
  wbc_supermimic_env_cfg,
)
from src.tasks.wbc_supermimic.mdp.imagined_rewards import (
  ImaginedRewards,
  pelvis_transition,
)
from src.tasks.wbc_supermimic.rl.env.vec_env import VecEnvWrapper as SuperMimicWrapper


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("robot", ROBOTS)
def test_shared_real_environment(sparse, robot):
  ppo = wbc_env_cfg(sparse=sparse, robot=robot)
  sm = wbc_supermimic_env_cfg(sparse=sparse, robot=robot)
  assert ppo.commands == sm.commands
  assert ppo.actions == sm.actions
  assert ppo.observations == sm.observations
  assert ppo.terminations == sm.terminations
  assert tuple(ppo.rewards) == tuple(sm.rewards)
  assert ppo.rewards["loco/motion_quality"].params["clearance_weight"] == 3.0
  for name, real in ppo.rewards.items():
    adapted = sm.rewards[name]
    assert real.func is adapted.func
    assert real.params == adapted.params
    assert real.weight == adapted.weight

  command = ppo.commands["motion"]
  assert command.future_steps == (-8, -4, -2, 0, 1, 2, 3, 4)
  assert command.rewind_prob == 0.8
  frames = ROBOTS[robot]().frames
  assert command.obs_body_names == (frames.root,)
  assert command.sparse_body_names == (frames.root, *frames.effectors)
  assert ("sparse_command" in ppo.observations) is sparse
  assert "feedback" in ppo.observations
  for label, sigma in (("pos", 0.05), ("ori", 0.1)):
    term = ppo.rewards[f"tracking/arm_keypoint_{label}"]
    assert term.weight == 0.5
    assert term.params["sigma"] == sigma
    assert set(term.params["asset_cfg"].body_names) == set(frames.arm_keypoints)
  assert (
    ppo.rewards["tracking/body_pos"].params["asset_cfg"].body_names == frames.bodies
  )
  assert [
    key for key, term in sm.rewards.items() if getattr(term, "binary_target_fn", None)
  ] == [
    "loco/self_collisions",
    "loco/feet_air_time",
  ]


def test_action_delay_spans_multiple_control_steps():
  robot = SimpleNamespace(
    cfg=SimpleNamespace(joint_names_simulation=["joint"]),
    joint_names=["joint"],
    data=SimpleNamespace(default_joint_pos=torch.zeros(2, 1)),
    set_joint_position_target=lambda _: None,
  )
  env = SimpleNamespace(
    device="cpu", num_envs=2, scene={"robot": robot}, cfg=SimpleNamespace(decimation=4)
  )
  ctrl = WbcJointPositionActionCfg(scale={".*": 1.0}, max_delay=12).build(env)
  ctrl.delay[:, 0] = torch.tensor([9, 12])
  for value in range(1, 5):
    ctrl.process_actions(torch.full((2, 1), float(value)))
  for substep in range(4):
    ctrl.apply_actions()
    assert ctrl.applied_action[:, 0].tolist() == [1 if substep == 0 else 2, 1]

  direct = WbcJointPositionActionCfg(scale={".*": 1.0}, max_delay=0).build(env)
  direct.reset(torch.arange(2))
  direct.process_actions(torch.ones(2, 1))
  direct.apply_actions()
  torch.testing.assert_close(direct.applied_action, direct.raw_action)


def test_target_smoothness_uses_physical_angles():
  scale = torch.tensor([[0.15], [0.55]])
  targets = torch.tensor([[0.2, 0.1, 0.0], [0.2, 0.1, 0.2]])
  action = SimpleNamespace(
    action_buf=(targets / scale)[..., None], action_scaling=scale
  )
  env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: action))
  torch.testing.assert_close(rewards.action_rate_l2(env), torch.tensor([-0.01, -0.01]))
  torch.testing.assert_close(rewards.action_accel_l2(env), torch.tensor([0.0, -0.04]))


def test_soft_limits_follow_reference_only_on_used_side():
  data = SimpleNamespace(
    joint_pos=torch.tensor([[0.96], [-0.96], [0.96], [1.0], [-1.0]]),
    joint_pos_limits=torch.tensor([[[-1.0, 1.0]]]),
  )
  command = SimpleNamespace(
    ref_joint_pos_asset=torch.tensor([[0.97], [-0.97], [-0.97], [1.2], [0.0]])
  )
  env = SimpleNamespace(
    scene={"robot": SimpleNamespace(data=data)},
    command_manager=SimpleNamespace(get_term=lambda _: command),
  )
  cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
  cost = rewards.joint_pos_limits(env, cfg, 0.9, 0.98)
  torch.testing.assert_close(cost, torch.tensor([0.0, 0.0, -0.06, -0.02, -0.1]))


def test_twist_heading_crosses_vertical_without_flipping():
  pitch = torch.arange(80.0, 101.0).deg2rad()
  yaw = torch.full_like(pitch, 0.6)
  q = quat_from_euler_xyz(torch.stack([torch.zeros_like(yaw), pitch, yaw], -1))
  expected = matrix_from_quat(quat_from_yaw(yaw))
  for orientation in (q, -q):
    torch.testing.assert_close(matrix_from_quat(twist_yaw_quat(orientation)), expected)
  inverted = torch.tensor([[0.0, 1.0, 0.0, 0.0]], requires_grad=True)
  twist = twist_yaw_quat(inverted)
  torch.testing.assert_close(twist.norm(), torch.tensor(1.0))
  twist.sum().backward()
  assert inverted.grad.isfinite().all()


def test_root_error_history_wrap_and_partial_reset():
  history = WindowedRootDisplacementBuffer(2, [1, 3], "cpu")
  for step in range(1, 7):
    if step == 5:
      history.reset(torch.tensor([1]))
    ref = torch.full((2, 2), float(2 * step))
    delta = torch.tensor([[step, -step]]).expand(2, -1)
    _, residual = history.update(ref + delta, ref)
  # At step 6 only the first row has a valid three-step-old sample.
  torch.testing.assert_close(residual, torch.tensor([[2.0, -2.0], [3.5, -3.5]]))


def test_clearance_penalizes_only_missing_lift_up_to_twenty_mm():
  params = wbc_env_cfg().rewards["loco/motion_quality"].params
  reference = torch.tensor([[0, 0], [16, 0], [20, 20], [80, 90], [50, 50]]) / 1000
  actual = torch.tensor([[-2, 0], [1, 0], [21, 20], [20, 30], [0, -2]]) / 1000
  actual.requires_grad_()
  cost = motion_quality.reference_clearance_cost(
    reference, actual, params["clearance_cap"], params["clearance_scale"]
  )
  torch.testing.assert_close(cost, torch.tensor([0.0, 0.045, 0.0, 0.0, 0.16]))
  cost.sum().backward()
  # At ground level the policy still receives a gradient to lift the foot.
  torch.testing.assert_close(actual.grad[-1], torch.tensor([-8.0, 0.0]))


def test_quality_tracks_real_steps():
  for factory in (wbc_env_cfg, wbc_supermimic_env_cfg):
    env = SimpleNamespace(cfg=factory())
    for step, expected in ((0, 0), (31, 0), (32, 0.005), (3200, 0.5), (6401, 1)):
      env.current_iter = step
      assert motion_quality._ramp(env) == expected


def test_xy_timeout_requires_consecutive_world_frame_drift():
  pos = torch.tensor([[0.37, 0.0, 0.0], [0.0, 0.369, 1.0]])
  steps = torch.tensor([25, 26], dtype=torch.int32)
  steps, cut = pelvis_xy.advance(steps, pos, torch.zeros_like(pos))
  assert steps.tolist() == [26, 0]
  assert not cut.any()
  steps, cut = pelvis_xy.advance(steps, pos, torch.zeros_like(pos))
  assert cut.tolist() == [True, False]


def test_pelvis_hard_failure_and_imagined_bootstrap():
  pos = torch.tensor([[0.0, 0.0, dz] for dz in (0.23, 0.23, 0.25, 0.251)])
  quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(4, -1)
  reference = torch.zeros_like(pos)
  failed = terminations.pelvis_exceeded(pos, quat, reference, quat)
  assert failed.tolist() == [False, False, False, True]
  continued, timeout = pelvis_transition(
    pos, quat, reference, quat, torch.tensor([1.0, 0.0, 1.0, 0.0])
  )
  torch.testing.assert_close(continued[:2], torch.tensor([0.5, 0.0]))
  torch.testing.assert_close(timeout[:2], torch.tensor([0.0, 0.5]))


def test_success_requires_finishing_the_motion_without_failure_or_drift():
  flags = {
    "motion_timeout": torch.tensor([True, True, True, False]),
    "pelvis_failure": torch.tensor([False, True, False, False]),
    "pelvis_xy_timeout": torch.tensor([False, False, True, False]),
  }
  env = SimpleNamespace(
    cfg=None,
    num_envs=4,
    device="cpu",
    max_episode_length=100,
    episode_length_buf=torch.tensor([2, 1, 90, 99]),
    reward_manager=SimpleNamespace(active_terms=(), _step_reward=torch.empty(4, 0)),
    termination_manager=SimpleNamespace(
      active_terms=tuple(flags),
      get_term=flags.__getitem__,
      terminated=flags["pelvis_failure"],
    ),
  )
  meter = RolloutStats(env)
  stats = meter.compute()["stats"]
  meter.finish(stats, torch.arange(3))
  assert meter.pop()["train/stats/success"] == pytest.approx(1 / 3)
  assert all(value == 0 for value in meter.pop().values())
  assert stats["success"].flatten().tolist() == [1, 0, 0, 0]
  assert stats["long_episode"].flatten().tolist() == [0, 0, 1, 1]
  assert stats["first_step_failure"].flatten().tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("supermimic", [False, True])
def test_partial_reset_preserves_other_reference_windows(
  sparse, supermimic, tmp_path, monkeypatch
):
  """One row reaches the end, then switches clips by more than the failure threshold."""
  path = Path(__file__).resolve().parents[1] / "examples/g1/take102.npz"
  with np.load(path) as clip:
    qpos = clip["qpos"][:6].copy()
    joints = clip["joint_names"]
  qpos[:, 0] += np.arange(6) * 0.01
  np.savez(tmp_path / "a.npz", qpos=qpos, joint_names=joints)
  qpos[:, 2] += 0.5
  np.savez(tmp_path / "b.npz", qpos=qpos, joint_names=joints)
  motion = MotionMixtureCfg({"clips": MotionSourceCfg("clips", str(tmp_path), 1.0)})
  factory = wbc_supermimic_env_cfg if supermimic else wbc_env_cfg
  cfg = factory(motion, sparse=sparse)
  cfg.scene.num_envs = 4
  cfg.seed = 0
  cfg.rollout_compile = ()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  raw = make_wbc_env(cfg, device=device)
  try:
    env = SuperMimicWrapper(raw) if supermimic else VecEnvWrapper(raw)
    cmd = raw.command_manager.get_term("motion")
    samples = iter([([0] * 4, [0, 5, 1, 2]), ([1], [2])])

    def sample_motion(env_ids, **kwargs):
      clips, starts = next(samples)
      ids = env_ids.new_tensor(clips)
      return MotionSample(ids, cmd.dataset.lengths[ids], env_ids.new_tensor(starts))

    def check_reference(times, sparse_frames):
      assert cmd.t.tolist() == times
      torch.testing.assert_close(cmd.obs_motion_t, cmd.t - 1)
      ref = cmd.dataset.get_slice(cmd.motion_ids, cmd.t - 1, cmd.future_steps)
      for key in ref.keys():
        torch.testing.assert_close(
          getattr(cmd.future_ref_motion, key), getattr(ref, key)
        )
      pelvis = cmd.anchor_body_idx_motion
      origins = raw.scene.env_origins
      torch.testing.assert_close(
        cmd.ref_anchor_pos_future_w, ref.body_pos_w[:, :, pelvis] + origins[:, None]
      )
      origin = cmd.dataset.get_slice(
        cmd.motion_ids, cmd.t.new_tensor(sparse_frames), cmd.t.new_zeros(1)
      )
      torch.testing.assert_close(
        cmd.sparse_origin, origin.body_pos_w[:, 0, pelvis] + origins
      )

    monkeypatch.setattr(cmd.dataset, "sample_motion", sample_motion)
    obs, _ = env.reset()
    check_reference([0, 5, 1, 2], [0, 4, 0, 1])
    assert all(not obs[k].count_nonzero() for k in env.observation_keys)
    assert obs["feedback"].shape == (4, 288)
    assert obs["command"].shape == (4, 304)
    if sparse:
      assert obs["sparse_command"].shape == (4, 360)
    if supermimic:
      imagined = ImaginedRewards(raw, env.prediction_slices)
      assert imagined.foot_columns == slice(1, 3)
    actions = torch.zeros(4, env.num_actions, device=device)
    obs, reward, done, _ = env.step(actions)
    assert not done.any() and reward.isfinite().all()
    check_reference([1, 6, 2, 3], [0, 5, 1, 2])

    obs, _, done, extras = env.step(actions)
    assert done.tolist() == [0, 1, 0, 0]
    transition = extras["transition"]
    assert transition["truncated"][1] and not transition["terminated"][1]
    assert transition["stats", "success"].flatten().tolist() == [0, 1, 0, 0]
    assert transition["feedback"][1].count_nonzero()
    assert all(not obs[k][1].count_nonzero() for k in env.observation_keys)
    assert obs["is_init"].flatten().tolist() == [False, True, False, False]
    assert cmd.motion_ids.tolist() == [0, 1, 0, 0]
    check_reference([2, 2, 3, 4], [0, 1, 1, 2])

    obs, _, done, _ = env.step(actions)
    assert not done.any()
    check_reference([3, 3, 4, 5], [1, 2, 2, 3])
    assert obs["feedback"][1].count_nonzero()
  finally:
    raw.close()


def test_guard_separates_finite_divergence_and_nan(caplog):
  from tensordict import TensorDict

  from src.tasks.wbc.rl.env.transition import guard_transition

  n = 6
  data = SimpleNamespace(
    qpos=torch.zeros(n, 8),
    qvel=torch.zeros(n, 7),
    qacc=torch.zeros(n, 7),
    overflow=torch.zeros(n, dtype=torch.int32),
  )
  data.qpos[:, 0] = 2000
  origins = data.qpos[:, :3].clone()
  data.qvel[1, 0] = 1e8
  data.qacc[2, 1] = -1e9
  data.overflow[3] = 1
  term = SimpleNamespace(ankle_qacc=torch.zeros(n, 2))
  term.ankle_qacc[4, 0] = 1e12
  ds = SimpleNamespace(
    source_ids=torch.zeros(n, dtype=torch.long),
    source_names=["demo"],
    route_offsets=torch.tensor([7]),
    motion_ids=torch.arange(n) + 7,
  )
  command = SimpleNamespace(
    dataset=ds, motion_ids=ds.motion_ids.clone(), t=torch.full((n,), 30)
  )
  env = SimpleNamespace(
    sim=SimpleNamespace(data=data),
    scene=SimpleNamespace(env_origins=origins),
    reward_manager=SimpleNamespace(get_term_cfg=lambda key: SimpleNamespace(func=term)),
    command_manager=SimpleNamespace(get_term=lambda key: command),
  )
  metrics = SimpleNamespace(nonfinite_rows=0, diverged_rows=0)
  td = TensorDict(
    dict(
      reward=torch.ones(n, 1),
      discount=torch.ones(n, 1),
      terminated=torch.zeros(n, 1, dtype=torch.bool),
      truncated=torch.zeros(n, 1, dtype=torch.bool),
      done=torch.zeros(n, 1, dtype=torch.bool),
    ),
    [n],
  )
  td["reward"][5] = torch.nan
  ids, bad = guard_transition(td, env, metrics, mode="off")
  assert not len(ids) and bad is None
  ids, bad = guard_transition(td, env, metrics, mode="sanitize")
  assert ids.tolist() == [1, 2, 3, 4, 5]
  assert metrics.nonfinite_rows == 1 and metrics.diverged_rows == 4
  assert "source=demo motion=1 frame=29" in caplog.text
  assert torch.equal(bad, torch.arange(n) > 0)
  for name in ("done", "terminated"):
    assert torch.equal(td[name][:, 0], bad)
  for name in ("reward", "discount"):
    assert torch.equal(td[name][:, 0], (~bad).float())
  assert ds.motion_ids.tolist() == [7, -1, -1, -1, -1, -1]
  with pytest.raises(RuntimeError, match="Unstable transition"):
    guard_transition(td, env, metrics, mode="error")


def test_reward_ema_omits_unstable_rows():
  env = SimpleNamespace(
    cfg=None,
    num_envs=3,
    device="cpu",
    reward_manager=SimpleNamespace(
      active_terms=("loco/motion_quality",),
      _step_reward=torch.tensor([[4.0], [1e20], [torch.nan]]),
    ),
    termination_manager=SimpleNamespace(active_terms=()),
  )
  meter = RolloutStats(env)
  meter.update_ema(torch.tensor([False, True, False]))
  assert meter.stats_ema["reward.loco/motion_quality"] == 4.0
