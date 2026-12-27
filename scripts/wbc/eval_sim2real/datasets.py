"""MotionDecode splits pinned to the Sim2Real manifest in docs/evaluation.md."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn.functional import normalize

from src.tasks.wbc.motion.dataset import load_qpos, read_qpos

DEFAULT_ROOT = Path("data/eval/motiondecode")


def load_reference(path, fps, robot):
  """Match MotionDecode's FP32 sample times and shortest-arc interpolation."""
  if robot != "g1":
    return load_qpos(path, source_fps=fps, robot=robot)
  samples, fps = read_qpos(path, fps, robot=robot)
  q = torch.as_tensor(samples, dtype=torch.float32)
  if len(q) == 1 or fps == 50:
    return q.numpy()
  count = int((len(q) - 1) * 50 / fps + 1e-9) + 1
  t = torch.arange(count, dtype=torch.float32) * (fps / 50)
  end = t.ceil().long().clamp_(1, len(q) - 1)
  weight = (t - (end - 1))[:, None]
  a, b = q[end - 1], q[end]
  out = (1 - weight) * a + weight * b
  u, v = (normalize(x[:, 3:7], dim=1) for x in (a, b))
  dot = (u * v).sum(1, keepdim=True)
  v = torch.where(dot < 0, -v, v)
  angle = dot.abs().clamp_max(1).acos()
  step = angle * weight
  denom = angle.sin().clamp_min(1e-8)
  arc = ((angle - step).sin() / denom) * u + (step.sin() / denom) * v
  linear = (1 - weight) * u + weight * v
  out[:, 3:7] = normalize(torch.where(dot.abs() > 0.9995, linear, arc), dim=1)
  return out.numpy()


class Split(NamedTuple):
  count: int
  revision: str
  digest: str


MOTIONDECODE = {
  "locomotion": Split(
    80,
    "800e020a854af562e69056ca41bf2e6a6c2fb620",
    "c7587d5c023be7947d59f11e7285658a0bda789bcde29769f8950fefde0725c2",
  ),
  "manipulation": Split(
    48,
    "2764a2361b60226900c2942285a7d06040b1f51d",
    "ad45a66628f51611a8ae2d8a44eab4b78c832fbb14c7c1699b6d9f0b51d11cc5",
  ),
  "ground": Split(
    60,
    "e234795cb78b9042ccb0a0c6fcfb4f6860136074",
    "3d05280939446b7eae1ee5e163a79f0a0ea9be384148c259919d8a42a6eaf68f",
  ),
  "dance": Split(
    40,
    "f4df763cf0ab4ddf7b8cf16750214a61d6cdb7a2",
    "821750a61bc0d7c46398c66da696c91c691d9ed76069f7022ac27b750d4f5389",
  ),
}


def benchmark_roots(base):
  roots = []
  for name, split in MOTIONDECODE.items():
    root = base / name
    for filename in ("checksums.json", "manifest.json", "motion-list.txt"):
      if not (root / filename).is_file():
        raise FileNotFoundError(f"Missing {root / filename}")
    raw = (root / "checksums.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != split.digest:
      raise ValueError(f"Unexpected MotionDecode revision in {root}")
    _verify(root, root / "motion-list.txt", json.loads(raw))
    roots.append(root)
  return roots


def _verify(base, path, hashes):
  key = path.relative_to(base).as_posix()
  if hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(key):
    raise ValueError(f"Checksum mismatch for {path}")


def clips(root, joints, limit=None):
  """Use the owning dataset's frame rate even for a single file or subdirectory."""
  index = root / "motion-list.txt"
  if root.is_file():
    files = [root]
  elif index.is_file():
    files = [root / s.strip() for s in index.read_text().splitlines() if s.strip()]
  else:
    files = sorted(root.rglob("*.npz"))
  if not files:
    raise ValueError(f"No NPZ motions found in {root}")

  datasets = {}
  for path in files[:limit]:
    base = next((d for d in path.parents if (d / "manifest.json").is_file()), None)
    if base is None:
      yield path, None
      continue
    if base not in datasets:
      manifest = base / "manifest.json"
      checksums = base / "checksums.json"
      hashes = json.loads(checksums.read_text()) if checksums.exists() else None
      if hashes is not None:
        _verify(base, manifest, hashes)
        if (base / "motion-list.txt").exists():
          _verify(base, base / "motion-list.txt", hashes)
      meta = json.loads(manifest.read_text())
      if "qpos_names" in meta and meta["qpos_names"][7:] != joints:
        raise ValueError(f"Unexpected joint order in {manifest}")
      fps = 1 / meta["timestep"] if "timestep" in meta else None
      datasets[base] = fps, hashes
    fps, hashes = datasets[base]
    if hashes is not None:
      _verify(base, path, hashes)
    yield path, fps
