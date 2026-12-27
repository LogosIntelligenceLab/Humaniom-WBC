"""Parallel, fixed-width CUDA rollouts for variable-length robot references."""

from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from src.tasks.wbc.rl.export import load_checkpoint_actor
from src.utils.compile_cache import configure_compiler_cache

from .datasets import load_reference
from .gpu_obs import Observations, heading
from .gpu_plant import Plant
from .gpu_policy import OnnxActor
from .gpu_ref import reference_poses
from .sim import DECIMATION, Deployment, pelvis_failed, score_motion


class Batch:
  """One world per clip. A finished world cannot write another sample."""

  def __init__(self, spec, plant, actor, clips, device):
    self.plant, self.actor = plant, actor
    self.robot, self.joints = spec.robot, spec.joints
    self.trace = plant.force is not None
    self.onnx = isinstance(actor, OnnxActor)
    count = len(clips)
    self.default = torch.as_tensor(spec.default, device=device, dtype=torch.float32)
    self.scale = torch.as_tensor(spec.scale, device=device, dtype=torch.float32)
    self.controlled = torch.tensor(spec.controlled, device=device)
    self.groups = [
      torch.tensor(ids, device=device) for ids in (spec.bodies, spec.wrists, spec.feet)
    ]
    self.offsets = np.cumsum([0, *map(len, clips)])
    self.steps = max(map(len, clips)) - 1
    samples = torch.as_tensor(np.concatenate(clips), device=device, dtype=torch.float32)
    self.ref, self.pos, self.rot, self.vertical = reference_poses(
      spec.model, samples, spec.robot
    )
    self.obs = Observations(spec.model, spec.cfg, self.ref, self.offsets)
    bounds = torch.as_tensor(self.offsets, device=device)
    self.first, self.last = bounds[:-1], bounds[1:] - 1
    self.frame = self.first.clone()
    self.failed = torch.zeros(count, dtype=torch.bool, device=device)
    self.bad = torch.zeros((), dtype=torch.bool, device=device)
    # Store one target per 20 ms tick. A fractional tick uses the older
    # target for the first few 5 ms substeps and the newer one thereafter.
    ticks, self.partial = divmod(spec.delay, DECIMATION)
    self.pending = self.ref.new_empty(
      (ticks + bool(self.partial), count, spec.model.nq - 7)
    )
    self.errors = self.ref.new_empty((len(self.ref), 3))
    self.delta = torch.empty_like(self.errors)
    if self.trace:
      self.actual = torch.empty_like(self.ref)
      self.targets = torch.empty_like(self.ref[:, 7:])
      self.forces = self.ref.new_empty((len(self.ref), 7))

  def reset(self):
    initial = self.ref[self.first]
    self.plant.reset(initial)
    self.pending.copy_(initial[:, 7:])
    self.frame.copy_(self.first + 1)
    self.obs.action.zero_()
    self.failed.zero_()
    self.bad.zero_()
    self.observe()

  def observe(self):
    p = self.plant
    p.kinematics()
    cur = self.frame.minimum(self.last)
    inputs = self.obs.compute(
      p.qpos,
      p.qvel,
      p.pos,
      p.rot,
      self.ref,
      self.pos,
      self.rot,
      cur,
      self.first,
      self.last,
    )
    if self.onnx:
      self.actor.stage(inputs)
    else:
      self.obs.action.copy_(self.actor(inputs))

  def step(self):
    p = self.plant
    active = (self.frame <= self.last) & ~self.failed
    cur = self.frame.minimum(self.last)
    if self.onnx:
      self.obs.action.copy_(self.actor.action)
    action = self.obs.action
    target = self.default.expand_as(action).clone()
    target[:, self.controlled] += self.scale * action

    # Score the pre-step pose. The reset frame is unused, so it can absorb
    # writes from inactive worlds without overwriting their final sample.
    dest = torch.where(active, cur, self.first)
    r = self.obs.root
    delta = p.pos[:, r] - self.pos[cur, r]
    rot, ref = p.rot[:, r], self.rot[cur, r]
    local = (p.pos - p.pos[:, r, None]) @ heading(rot)
    goal = (self.pos[cur] - self.pos[cur, r, None]) @ heading(ref)
    diff = local - goal
    diff[:, :, 2] = p.pos[:, :, 2] - self.pos[cur, :, 2]
    distances = diff.norm(dim=-1)
    self.errors[dest] = torch.stack(
      [distances[:, idx].mean(1) for idx in self.groups], 1
    )
    self.delta[dest] = delta
    self.failed.logical_or_(
      active & pelvis_failed(delta[:, 2], rot[:, 2, 2] - self.vertical[cur])
    )
    if self.trace:
      self.actual[dest] = p.qpos
      self.targets[dest] = target
      forces = torch.zeros_like(p.force)

    queue = torch.cat((self.pending, target[None]))
    self.pending.copy_(queue[1:])
    for substep in range(DECIMATION):
      applied = queue[1 if self.partial and substep >= self.partial else 0]
      p.step(applied)
      self.bad.logical_or_(p.nacon[0] >= p.data.naconmax)
      if self.trace:
        forces.add_(p.force)
    if self.trace:
      self.forces[dest] = forces / DECIMATION
    self.bad.logical_or_(~torch.isfinite(action).all() | ~torch.isfinite(p.qpos).all())
    self.frame.add_(active)
    # Keep idle worlds near their initial pose, even on very long batches.
    p.qpos.copy_(torch.where(active[:, None], p.qpos, self.ref[self.first]))
    p.qvel.masked_fill_(~active[:, None], 0)
    self.observe()

  def run(self, stream, clips, traces):
    self.reset()
    for _ in range(3):
      if self.onnx:
        self.actor.run()
      self.step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with (
      torch.cuda.graph(graph, stream=stream),
      wp.ScopedCapture(external=True, force_module_load=False),
    ):
      self.step()
    self.reset()
    # ONNX Runtime owns its graph and host callbacks. Capture only the
    # physics and next observations in Warp, on the same CUDA stream.
    for tick in range(self.steps):
      if self.onnx:
        self.actor.run()
      graph.replay()
      if tick % 64 == 63 and (self.failed | (self.frame > self.last)).all().item():
        break
    if self.bad.item():
      raise RuntimeError(
        "Non-finite action, unstable GPU simulation or contact buffer overflow"
      )
    errors, delta = self.errors.cpu().numpy(), self.delta.cpu().numpy()
    ends = self.frame.tolist()
    failed = self.failed.tolist()
    rows = []
    for i, (clip, trace) in enumerate(zip(clips, traces, strict=True)):
      span = slice(self.offsets[i] + 1, ends[i])
      trajectory = {}
      if trace is not None:
        trajectory = dict(
          robot=self.robot,
          joint_names=self.joints,
          qpos=self.actual[span].cpu().numpy(),
          reference=(
            self.ref[span].cpu().numpy()
            if self.robot == "g1"
            else clip[1 : ends[i] - self.offsets[i]]
          ),
          target=self.targets[span].cpu().numpy(),
          contact_force=self.forces[span].cpu().numpy(),
        )
      rows.append(
        score_motion(
          len(clip) - 1, not failed[i], errors[span], delta[span], trace, **trajectory
        )
      )
    return rows


class GpuRollout(Deployment):
  def __init__(self, policy: Path | None, delay_ms=0, *, checkpoint=None, ema=False):
    self.net = None
    self.policy = policy
    if checkpoint is not None:
      actor, infos = load_checkpoint_actor(checkpoint, ema=ema)
      self.net = actor.as_onnx().eval()
      cfg = infos["deployment"]
    else:
      cfg = yaml.safe_load(policy.read_text())
    super().__init__(cfg, delay_ms)

  @torch.inference_mode()
  def run_many(self, jobs, batch_size):
    configure_compiler_cache()
    device = torch.device("cuda", torch.cuda.current_device())
    wp.init()
    stream = torch.cuda.Stream(device=device)
    # Group similar lengths to limit idle simulation, then restore input order.
    clips = [load_reference(path, fps, self.robot) for path, fps, _ in jobs]
    if min(map(len, clips)) < 2:
      raise ValueError("A motion needs a reset frame and at least one command")
    order = sorted(range(len(clips)), key=lambda i: -len(clips[i]))
    results = [None] * len(clips)
    with (
      torch.cuda.stream(stream),
      wp.ScopedDevice(str(device)),
      wp.ScopedStream(wp.stream_from_torch(stream)),
    ):
      if self.net is not None:
        self.net.to(device)
      for begin in range(0, len(order), batch_size):
        ids = order[begin : begin + batch_size]
        traces = [jobs[i][2] for i in ids]
        if begin == 0 or len(ids) != batch_size:
          plant = Plant(self, len(ids), device, traces[0] is not None)
          if self.net is None:
            actor = OnnxActor(
              self.policy.with_name("policy.onnx"),
              self.cfg["observation"],
              len(ids),
              device,
            )
          else:
            actor = self._predict
        refs = [clips[i] for i in ids]
        batch = Batch(self, plant, actor, refs, device)
        for i, row in zip(ids, batch.run(stream, refs, traces), strict=True):
          results[i] = row
        del batch
      stream.synchronize()
    return results

  def _predict(self, obs):
    return self.net(*(obs[k] for k in self.cfg["observation"]))
