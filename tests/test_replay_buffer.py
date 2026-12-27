import torch
from tensordict import TensorDict

from src.tasks.wbc_supermimic.rl.storage.replay_buffer import ReplayBuffer


def _wrapped_replay():
  replay = ReplayBuffer(5)
  episode = torch.zeros(2, dtype=torch.long)
  env = torch.arange(2)
  for time in range(7):
    done = torch.tensor([time == 4, time in (3, 6)])
    stamp = torch.full((2,), time)
    state = torch.stack((stamp, env, episode), -1)
    replay.append(
      TensorDict(
        dict(state=state, action=stamp[:, None], done=done, proprio=state),
        [2],
      )
    )
    episode += done
  return replay


def test_sample_preserves_environment_and_episode_after_ring_wrap():
  assert ReplayBuffer(5).sample(horizon=3, batch_size=64) is None
  replay = _wrapped_replay()
  assert replay.steps == 7
  assert len(replay) == 5
  sample = replay.sample(horizon=3, batch_size=64)
  assert sample is not None
  assert sample.batch_size == (64, 3)
  times, envs, episodes = sample["state"].unbind(-1)
  assert ((times >= 2) & (times <= 6)).all()
  assert (times.diff(dim=1) == 1).all()
  assert (envs.diff(dim=1) == 0).all()
  assert (episodes.diff(dim=1) == 0).all()
  assert not sample["done"][:, :-1].any()
  assert sample["done"][:, -1].all()
  torch.testing.assert_close(sample["action"].squeeze(-1), times)


def test_sample_returns_none_when_every_edge_has_a_reset():
  replay = ReplayBuffer(3)
  for _ in range(3):
    replay.append(TensorDict({"done": torch.ones(2, dtype=torch.bool)}, [2]))
  assert replay.sample(horizon=2, batch_size=8) is None


def test_sample_selected_keys_keep_the_same_windows():
  replay = _wrapped_replay()
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    full = replay.sample(horizon=3, batch_size=64)
    torch.manual_seed(42)
    selected = replay.sample(horizon=3, batch_size=64, keys=("state", "action"))
  assert full is not None and selected is not None
  assert set(selected.keys()) == {"state", "action"}
  for key, value in selected.items():
    torch.testing.assert_close(value, full[key], rtol=0, atol=0)


def test_push_breaks_model_windows_but_not_policy_history():
  replay = ReplayBuffer(4)
  for time in range(4):
    replay.append(
      TensorDict(
        dict(
          state=torch.tensor([[time]]),
          proprio=torch.tensor([[time]]),
          done=torch.tensor([False]),
          pushed=torch.tensor([time == 1]),
        ),
        [1],
      )
    )
  assert replay.sample(horizon=3, batch_size=32) is None
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    sample = replay.sample(horizon=2, batch_size=64)
    starts = replay.starts(batch_size=64, history_length=4)
  assert sample is not None and starts is not None
  assert not sample["pushed"][:, :-1].any()
  assert sample["pushed"][:, -1].any()
  latest = starts["state"].squeeze(-1) == 3
  assert latest.any()
  torch.testing.assert_close(
    starts["history"][latest, :, 0], torch.arange(4).expand(int(latest.sum()), -1)
  )


def test_starts_pads_history_at_reset_and_oldest_retained_step():
  assert ReplayBuffer(5).starts(batch_size=2, history_length=4) is None
  replay = _wrapped_replay()
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    start = replay.starts(batch_size=128, history_length=4)
  assert start is not None
  assert start["history"].shape == (128, 4, 3)
  time, env, episode = start["state"].unbind(-1)
  torch.testing.assert_close(start["env_id"], env)
  history_time, history_env, history_episode = start["history"].unbind(-1)
  assert (history_env == env[:, None]).all()
  assert (history_episode == episode[:, None]).all()
  reset_step = torch.where(env == 0, 4, 3)
  first = torch.where(time > reset_step, reset_step + 1, 2)
  expected = torch.maximum(time[:, None] + torch.arange(-3, 1), first[:, None])
  torch.testing.assert_close(history_time, expected)
  torch.testing.assert_close(start["history"][:, -1], start["state"])
  assert set(start.keys()) == {"state", "history", "env_id"}


def test_sample_group_batches_share_only_valid_edges():
  replay = _wrapped_replay()
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(9)
    grouped = replay.sample(3, 32, batches=8, keys=("state", "done"))
  assert grouped is not None and grouped.batch_size == (8, 32, 3)
  times, envs, episodes = grouped["state"].unbind(-1)
  assert set(grouped.keys()) == {"state", "done"}
  assert times.diff(dim=2).eq(1).all()
  assert envs.diff(dim=2).eq(0).all()
  assert episodes.diff(dim=2).eq(0).all()
  assert not grouped["done"][:, :, :-1].any()


def test_full_horizon_skips_empty_draws_then_reuses_the_only_eligible_row():
  replay = ReplayBuffer(4, required_horizon=3)
  for t in (2, 1, 0):
    replay.append(
      TensorDict(
        dict(
          motion_t=torch.tensor([t]),
          motion_len=torch.tensor([4]),
          done=torch.tensor([False]),
          proprio=torch.tensor([[t]]),
        ),
        [1],
      )
    )
    with torch.random.fork_rng(devices=[]):
      torch.manual_seed(9)
      start = replay.starts(32, history_length=1)
    if t:
      assert start is None
    else:
      assert start is not None and start["motion_t"].eq(0).all()
