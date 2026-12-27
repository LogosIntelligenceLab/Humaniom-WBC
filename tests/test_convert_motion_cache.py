"""Portable packed releases and indexed views of shared data blocks."""

import hashlib
import json
import sys

import numpy as np
import pytest
import torch

from scripts.wbc.convert_motion_cache import FIELD_WIDTHS, import_release, main
from src.tasks.wbc.motion.config import load_motion_config
from src.tasks.wbc.motion.ranked import load_ranked_motion


def _release(root, *, starts=(0, 2), ends=(2, 5), storage="packed", logical_frames=5):
  cache = root / "cache/shared"
  cache.mkdir(parents=True)

  def store(name, **fields):
    raw = json.dumps(fields).encode()
    (cache / name).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()

  names = {"body_names": ["pelvis"], "joint_names": ["left_elbow_joint"]}
  unit = dict(
    id="shared",
    motions=2,
    frames=5,
    logical_frames=logical_frames,
    storage=storage,
    cache_dir="/old/root/shared",
    backing="/old/root/shared",
    meta_sha256=store("cache_meta.json", target_fps=50),
    backing_meta_sha256=store(
      "meta.json", total_length=5, dtype="torch.float16", **names
    ),
    index_sha256=store(
      "motion_index.json",
      target_fps=50,
      starts=starts,
      ends=ends,
      num_motions=2,
      total_length=5,
      joint_names=names["joint_names"],
      body_names=(["world"] if storage == "view" else []) + names["body_names"],
    ),
  )
  values = np.arange(10, 15, dtype=np.float16)
  for field, width in FIELD_WIDTHS.items():
    channels = names[field.split("_")[0] + "_names"]
    values.repeat(width * len(channels)).tofile(cache / f"{field}.memmap")
  for profile, weights in (
    ("walking", {"walk": 1.0}),
    ("kneeling", {"kneel": 1.0}),
    ("combined", {"walk": 0.75, "kneel": 0.25}),
  ):
    path = root / "training" / profile
    path.mkdir(parents=True)
    data = dict(source_weights=weights, units=[dict(unit, key=k) for k in weights])
    (path / "rank0.json").write_text(json.dumps(data))


def _load(root, name):
  cfg = load_motion_config(root / f"{name}.yaml")
  return load_ranked_motion(
    str(root / "rank0.json"),
    list(cfg.sources.values()),
    target_fps=50,
    num_envs=4,
    body_names=["pelvis"],
    joint_names=["left_elbow_joint"],
  )


def test_movable_release_uses_shared_blocks(tmp_path, monkeypatch):
  monkeypatch.delenv("WBC_DATA_ROOT", raising=False)
  source = tmp_path / "source"
  _release(source)
  output = tmp_path / "output"
  monkeypatch.setattr(
    sys,
    "argv",
    ["convert_motion_cache.py", str(source), "--output", str(output), "--link"],
  )
  main()
  moved = output.rename(tmp_path / "moved")
  for f in (source / "cache/shared").glob("*.memmap"):
    assert (moved / "shared" / f.name).samefile(f)
  manifest = moved / "rank0.json"
  assert "/old/root" not in manifest.read_text()
  for name, weights in (
    ("walking", [1]),
    ("combined", [0.75, 0.25]),
    ("kneeling", [1]),
  ):
    ds = _load(moved, name)
    assert ds.probs.tolist() == pytest.approx(weights)
    assert ds.lengths.tolist() == [2, 3] * len(weights)


def test_view_skips_holes_across_clips_and_sources(tmp_path, monkeypatch):
  monkeypatch.delenv("WBC_DATA_ROOT", raising=False)
  _release(tmp_path, storage="view", starts=(0, 3), logical_frames=4)
  output = tmp_path / "output"
  import_release(tmp_path, output, [0], link=True)
  ds = _load(output, "combined")
  assert ds.lengths.tolist() == [2, 2, 2, 2]
  motion = ds.get_slice(
    torch.arange(4), torch.zeros(4, dtype=torch.long), torch.arange(-1, 3)
  )
  # Each source exposes the same two clips. The frame with value 12 is excluded.
  expected = [[10, 10, 11, 11], [13, 13, 14, 14]] * 2
  assert motion.joint_pos[..., 0].tolist() == expected
  assert motion.body_pos_w[..., 0, 0].tolist() == expected
  assert motion.motion_id.tolist() == [[0] * 4, [1] * 4] * 2
  assert motion.step.tolist() == [[0, 0, 1, 1]] * 4


@pytest.mark.parametrize(
  "storage, starts, ends, logical_frames",
  [
    pytest.param("packed", (0, 3), (2, 5), 5, id="packed-gap"),
    pytest.param("view", (1, 2), (3, 5), 5, id="overlap"),
    pytest.param("view", (0, 3), (2, 5), 3, id="wrong-frame-count"),
    pytest.param("view", (0, 3), (2, 6), 5, id="out-of-bounds"),
  ],
)
def test_reject_invalid_clip_ranges(tmp_path, storage, starts, ends, logical_frames):
  _release(
    tmp_path, storage=storage, starts=starts, ends=ends, logical_frames=logical_frames
  )
  with pytest.raises(ValueError):
    import_release(tmp_path, tmp_path / "output", [0], link=True)
  assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("spans", [[(0, 2), (1, 3)], [(0, 3)]])
def test_loader_rejects_invalid_view_ranges(tmp_path, monkeypatch, spans):
  monkeypatch.delenv("WBC_DATA_ROOT", raising=False)
  _release(tmp_path, storage="view", starts=(0, 3), logical_frames=4)
  output = tmp_path / "output"
  import_release(tmp_path, output, [0], link=True)
  path = output / "rank0.json"
  manifest = json.loads(path.read_text())
  manifest["units"]["walk"]["source_ranges"] = spans
  path.write_text(json.dumps(manifest))
  with pytest.raises(ValueError, match="source ranges|motion boundaries"):
    _load(output, "walking")


def test_reject_modified_release_metadata(tmp_path):
  _release(tmp_path)
  (tmp_path / "cache/shared/meta.json").write_text("{}")
  with pytest.raises(ValueError, match="checksum"):
    import_release(tmp_path, tmp_path / "output", [0], link=True)
