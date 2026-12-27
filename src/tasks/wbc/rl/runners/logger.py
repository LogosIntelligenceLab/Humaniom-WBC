"""WBC training logs on top of the native RSL-RL logger."""

import json
from pathlib import Path

import torch
from rsl_rl.utils.logger import Logger

from ..modules.normalization import check_vecnorm_divergence


class JsonlLogger(Logger):
  def __init__(self, *args, metrics, vecnorms):
    super().__init__(*args)
    self.metrics = metrics
    self.vecnorms = vecnorms

  def log(self, *, loss_dict, **kwargs):
    steps = kwargs["it"] - kwargs["start_it"] + 1
    interval = self.cfg["log_interval"]
    count = (steps - 1) % interval + 1
    report = count == interval or kwargs["it"] + 1 == kwargs["total_it"]
    if count == 1:
      self._collect_time = self._learn_time = 0.0
      self._latest = {}
    # Learner updates can fall between reports. Keep the last value in this
    # interval for TensorBoard without inventing updates in per-step JSONL.
    self._latest.update(loss_dict)
    self._collect_time += kwargs["collect_time"]
    self._learn_time += kwargs["learn_time"]
    frames = self.cfg["num_steps_per_env"] * self.num_envs * self.gpu_world_size
    completed_episodes = tuple(self.ep_extras) if report else ()
    if report:
      # All ranks enter these collectives on exactly the same logging steps,
      # including a partial final interval and a resumed run.
      loss_dict.update(self.metrics.pop(distributed=self.gpu_world_size > 1))
      if self.gpu_world_size > 1:
        for name, (loc, scale) in check_vecnorm_divergence(self.vecnorms):
          for label, values in (("loc", loc), ("scale", scale)):
            loss_dict[f"vecnorm/{name}/{label}_diff_max"] = max(values)
            loss_dict[f"vecnorm/{name}/{label}_diff_mean"] = sum(values) / len(values)
      avg_collect = self._collect_time / count
      avg_learn = self._learn_time / count
      # The native logger accounts for a single step per call.
      if self.writer is not None:
        self.tot_timesteps += (count - 1) * frames
        self.tot_time += (count - 1) * (avg_collect + avg_learn)
      if "actor_std/mean" in loss_dict:
        kwargs["action_std"] = torch.tensor(loss_dict["actor_std/mean"])
      super().log(
        loss_dict={
          key: value for key, value in self._latest.items() if key.endswith("loss")
        },
        **{**kwargs, "collect_time": avg_collect, "learn_time": avg_learn},
      )
    if self.writer is None:
      return
    record = {
      **loss_dict,
      "iteration": kwargs["it"],
      "env_frames": (kwargs["it"] + 1) * frames,
      "performance/rollout_time": kwargs["collect_time"],
      "performance/training_time": kwargs["learn_time"],
      "performance/iter_time": kwargs["collect_time"] + kwargs["learn_time"],
      "performance/rollout_fps": frames / kwargs["collect_time"],
    }
    if report:
      record["performance/train_fps"] = frames / (avg_collect + avg_learn)
      for key, value in (self._latest | record).items():
        self.writer.add_scalar(key, value, kwargs["it"])
    # The native logger already writes these to TensorBoard. Keep the same
    # episode metrics in the WBC JSON log without writing duplicate events.
    episode_metrics = {}
    for extras in completed_episodes:
      for key, value in extras.items():
        if key.startswith("Episode_Metrics/"):
          episode_metrics.setdefault(key, []).append(value)
    if episode_metrics:
      means = torch.stack(
        [torch.stack(values).mean() for values in episode_metrics.values()]
      ).tolist()
      record.update(zip(episode_metrics, means, strict=True))
    with (Path(self.log_dir) / "metrics.jsonl").open("a") as stream:
      stream.write(json.dumps(record, sort_keys=True) + "\n")
