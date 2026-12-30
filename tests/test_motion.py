"""Input, indexing and reset contracts shared by Dense and Sparse."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.wbc.motion.config import MotionSourceCfg, load_motion_config
from src.tasks.wbc.motion.dataset import MotionSource, joint_order, load_qpos
from src.tasks.wbc.motion.host_ranked import HostRankedDataset
from src.tasks.wbc.motion.multi_dataset import load_motion_dataset_collection
from src.tasks.wbc.motion.ranked import load_ranked_motion
from src.tasks.wbc_supermimic.rl.algorithms.motion_window import MotionWindow

ROOT = Path(__file__).resolve().parents[1]
PARAMS = dict(
  body_names=["pelvis", "left_palm_link", "right_palm_link"],
  joint_names=["left_elbow_joint"],
  target_fps=50,
  num_envs=2,
)


def test_motion_paths_use_project_root_unless_explicit(monkeypatch, tmp_path):
  monkeypatch.chdir(tmp_path)
  config = tmp_path / "nested/motions.yaml"
  config.parent.mkdir()
  config.write_text(
    f"""sources:
  project: {{path: data/clips, weight: 1}}
  local: {{path: ./clips, weight: 1}}
  parent: {{path: ../clips, weight: 1}}
  cache: {{path: ., weight: 1}}
  external: {{path: "{tmp_path}/external", weight: 1}}
"""
  )
  sources = load_motion_config(config).sources
  assert {k: Path(v.path) for k, v in sources.items()} == {
    "project": ROOT / "data/clips",
    "local": config.parent / "clips",
    "parent": tmp_path / "clips",
    "cache": config.parent,
    "external": tmp_path / "external",
  }


def test_example_loads_from_any_working_directory(monkeypatch, tmp_path):
  monkeypatch.chdir(tmp_path)
  cfg = load_motion_config(ROOT / "configs/example_g1.yaml")
  dataset = load_motion_dataset_collection(list(cfg.sources.values()), **PARAMS)
  assert dataset.lengths.tolist() == [1457]
  assert dataset.frames.dtype == torch.float16
  motion = dataset.get_slice(
    torch.tensor([0, 0]), torch.tensor([0, 1456]), torch.tensor([-3, 0, 1])
  )
  assert motion.step.tolist() == [[0, 0, 1], [1453, 1456, 1456]]
  assert motion.joint_pos.dtype == torch.float32
  assert not torch.equal(motion.joint_pos[0, 1], motion.joint_pos[0, 2])
  assert torch.isfinite(dataset.frames).all()


def test_qpos_resampling_and_validation(tmp_path):
  q = np.zeros((2, 36))
  q[0, 3] = 1
  q[1, 6] = 1
  q[1, 0] = 2
  path = tmp_path / "motion.npz"
  np.savez(path, qpos=q, timestep=0.04, joint_names=joint_order("g1"))
  interpolated = load_qpos(path)
  np.testing.assert_allclose(interpolated[:, 0], [0.0, 1.0, 2.0])
  np.testing.assert_allclose(interpolated[1, 3:7], [2**-0.5, 0.0, 0.0, 2**-0.5])
  np.testing.assert_array_equal(load_qpos(path, source_fps=50), q)
  q[0, 3] = 0.0
  np.savez(path, qpos=q, joint_names=joint_order("g1"))
  with pytest.raises(ValueError, match="quaternion"):
    load_qpos(path)


@pytest.mark.parametrize("robot", ["g1", "h2", "r1", "rp1"])
def test_mjlab_full_body_matches_native_qpos(tmp_path, robot):
  path = tmp_path / "motion.npz"
  with np.load(ROOT / f"examples/{robot}/take102.npz") as clip:
    q = clip["qpos"][:8]
  names = joint_order(robot)
  np.savez(path, qpos=q, joint_names=names, fps=25)
  expected = load_qpos(path, robot=robot)
  np.savez(
    path,
    body_pos_w=np.stack([q[:, :3], q[:, :3] + 1], axis=1),
    body_quat_w=np.stack([q[:, 3:7], -q[:, 3:7]], axis=1),
    joint_pos=q[:, 7:],
    body_names=["base_link", "waist_yaw_link"]
    if robot == "rp1"
    else ["pelvis", "torso_link"],
    joint_names=names,
    fps=[25],
  )
  np.testing.assert_array_equal(load_qpos(path, robot=robot), expected)


def test_partymimic_rp1_layout(tmp_path):
  path = tmp_path / "dance.npz"
  config = tmp_path / "motions.yaml"
  config.write_text(
    "sources: {dance: {path: ./dance.npz, weight: 1, layout: mjlab_rp1}}"
  )
  layout = load_motion_config(config).sources["dance"].layout
  q = load_qpos(ROOT / "examples/rp1/take102.npz", robot="rp1")[:8]
  fields = dict(
    body_pos_w=q[:, None, :3], body_quat_w=q[:, None, 3:7], joint_pos=q[:, 7:], fps=[50]
  )
  np.savez(path, **fields)
  np.testing.assert_allclose(load_qpos(path, robot="rp1", layout=layout), q)
  with pytest.raises(ValueError, match="Missing joint order"):
    load_qpos(path, robot="rp1")
  with pytest.raises(ValueError, match="layout"):
    load_qpos(path, robot="r1", layout=layout)
  np.savez(path, **fields, body_names=["pelvis"])
  with pytest.raises(ValueError, match="Expected base_link"):
    load_qpos(path, robot="rp1", layout=layout)
  np.savez(path, **fields, joint_names=joint_order("rp1")[::-1])
  with pytest.raises(ValueError, match="joint order"):
    load_qpos(path, robot="rp1", layout=layout)


def test_mjlab_layout_and_manifest(tmp_path):
  folder = tmp_path / "clips/motions"
  folder.mkdir(parents=True)
  path = folder / "lean.npz"
  with np.load(ROOT / "examples/g1/take102.npz") as clip:
    q = clip["qpos"][:8]
  fields = dict(
    body_pos_w=q[:, None, :3], body_quat_w=q[:, None, 3:7], joint_pos=q[:, 7:]
  )
  np.savez(path, **fields)
  with pytest.raises(ValueError, match="Missing joint order"):
    load_qpos(path)
  np.savez(path, **fields, joint_names=joint_order("g1"))
  with pytest.raises(ValueError, match="Missing body_names"):
    load_qpos(path)
  np.savez(path, **fields)
  config = tmp_path / "motions.yaml"
  config.write_text("sources:\n  dance: {path: ./clips, weight: 1, layout: mjlab_g1}\n")
  sources = list(load_motion_config(config).sources.values())
  split = load_motion_dataset_collection(sources, **PARAMS)
  with pytest.raises(ValueError, match="layout"):
    load_qpos(path, robot="h2", layout="mjlab_g1")

  manifest = tmp_path / "clips/manifest.json"
  meta = {"joint_names": joint_order("g1"), "body_names": ["pelvis"]}
  manifest.write_text(json.dumps(meta))
  np.testing.assert_allclose(load_qpos(path), q, atol=1e-6)
  manifest.write_text(json.dumps(dict(meta, joint_names=joint_order("h2"))))
  with pytest.raises(ValueError, match="joint order"):
    load_qpos(path, layout="mjlab_g1")
  manifest.unlink()
  np.savez(path, qpos=q)
  with pytest.raises(ValueError, match="Missing joint order"):
    load_qpos(path, layout="mjlab_g1")
  np.savez(path, qpos=q, joint_names=joint_order("g1"))
  native = load_motion_dataset_collection(sources, **PARAMS)
  assert torch.equal(split.frames, native.frames)


@pytest.mark.parametrize(
  ("override", "error"),
  [
    ({"body_names": ["torso_link"]}, "pelvis"),
    ({"joint_names": ["wrong"]}, "joint order"),
    ({"robot": "h2"}, "Expected g1"),
    ({"body_pos_w": np.zeros((2, 0, 3))}, "shapes"),
    ({"body_quat_w": np.zeros((3, 1, 4))}, "shapes"),
    ({"joint_pos": np.zeros((2, 24))}, "shapes"),
    ({"joint_pos": np.full((2, 29), np.nan)}, "finite"),
    ({"body_quat_w": np.zeros((2, 1, 4))}, "quaternion"),
  ],
)
def test_mjlab_layout_never_overrides_invalid_data(tmp_path, override, error):
  path = tmp_path / "bad.npz"
  fields = dict(
    body_pos_w=np.zeros((2, 1, 3)),
    body_quat_w=np.ones((2, 1, 4)),
    joint_pos=np.zeros((2, 29)),
  )
  np.savez(path, **(fields | override))
  with pytest.raises(ValueError, match=error):
    load_qpos(path, layout="mjlab_g1")


def test_motion_boundaries_and_rewind(tmp_path):
  q = np.zeros((4, 36))
  q[:, 3] = 1
  q[:, 0] = np.arange(4)
  np.savez(tmp_path / "first.npz", qpos=q, joint_names=joint_order("g1"))
  q[:, 0] += 100
  np.savez(tmp_path / "second.npz", qpos=q, joint_names=joint_order("g1"))
  dataset = load_motion_dataset_collection(
    [MotionSourceCfg("clips", str(tmp_path), 1.0)], **PARAMS
  )
  ids = torch.tensor([0, 1])
  steps = torch.tensor([-2, 0, 1, 3])
  motion = dataset.get_slice(ids, torch.tensor([3, 0]), steps, cache=True)
  assert motion.body_pos_w[:, :, 0, 0].tolist() == [[1, 3, 3, 3], [100, 100, 101, 103]]
  assert torch.all(motion.body_lin_vel_w[:, :, 0, 0] == 50)
  # Swap both clips to invalidate all overlapping ring entries.
  motion = dataset.get_slice(1 - ids, torch.tensor([0, 3]), steps, cache=True)
  assert motion.body_pos_w[:, :, 0, 0].tolist() == [[100, 100, 101, 103], [1, 3, 3, 3]]
  kwargs = dict(terminated_t=torch.tensor([3, 1]), rewind_steps=torch.tensor([2, 2]))
  first = dataset.sample_motion(
    ids, rewind_mask=torch.zeros(2, dtype=torch.bool), **kwargs
  )
  replay = dataset.sample_motion(
    ids, rewind_mask=torch.ones(2, dtype=torch.bool), **kwargs
  )
  assert torch.equal(replay.motion_id, first.motion_id)
  assert replay.start_t.tolist() == [1, 0]


def test_imagination_matches_real_windows_through_bootstrap():
  # Encode the absolute frame in every channel so crossing a clip boundary is visible.
  frame = torch.arange(32, dtype=torch.float32)[:, None]
  source = MotionSource(
    ["pelvis"],
    ["joint"],
    torch.tensor([12, 32]),
    dict(
      body_pos_w=frame[:, None].expand(-1, 1, 3),
      body_lin_vel_w=frame[:, None].expand(-1, 1, 3) + 100,
      body_quat_w=frame[:, None].expand(-1, 1, 4) + 200,
      body_ang_vel_w=frame[:, None].expand(-1, 1, 3) + 300,
      joint_pos=frame + 400,
      joint_vel=frame + 500,
    ),
  )
  dataset = HostRankedDataset(
    motion_cfgs=[MotionSourceCfg("clips", "", 1.0)], datasets=[source], num_envs=3
  )
  ids = torch.tensor([1, 1, 0])
  starts = torch.tensor([0, 9, 11])
  offsets = torch.tensor([-8, -4, -2, 0, 1, 2, 3, 4])
  horizon = 8
  window = MotionWindow(dataset, offsets, horizon)
  frames = window.fetch({"motion_id": ids, "motion_t": starts})
  for step in range(horizon + 1):
    real = dataset.get_slice(ids, starts - 1 + step, offsets, cache=True)
    imagined = window.at(frames, step)
    for name in source.fields:
      torch.testing.assert_close(getattr(imagined, name), getattr(real, name))


def test_ranked_data_root_and_corruption(tmp_path, monkeypatch):
  monkeypatch.setenv("WBC_DATA_ROOT", str(tmp_path))
  monkeypatch.setenv("WORLD_SIZE", "1")
  folder = tmp_path / "unit"
  folder.mkdir()
  ends = np.array([2, 5], dtype="<i8").tobytes()
  (folder / "ends.bin").write_bytes(ends)
  manifest = {
    "rank": 0,
    "fps": 50,
    "body_names": PARAMS["body_names"],
    "joint_names": PARAMS["joint_names"],
    "units": {
      "source": {
        "id": "unit",
        "motions": 2,
        "frames": 5,
        "ends_sha256": hashlib.sha256(ends).hexdigest(),
      }
    },
  }
  for key, width in {
    "body_pos_w": 9,
    "body_lin_vel_w": 9,
    "body_quat_w": 12,
    "body_ang_vel_w": 9,
    "joint_pos": 1,
    "joint_vel": 1,
  }.items():
    np.repeat(np.arange(5, dtype=np.float16), width).tofile(folder / f"{key}.memmap")
  path = tmp_path / "rank0.json"
  path.write_text(json.dumps(manifest))
  cfg = [MotionSourceCfg("source", "/missing", 1.0)]
  dataset = load_ranked_motion(str(path), cfg, **PARAMS)
  ref = dataset.get_slice(
    torch.tensor([0, 1]), torch.tensor([1, 0]), torch.tensor([-1, 0, 1])
  )
  assert ref.joint_pos[..., 0].tolist() == [[0, 1, 1], [2, 2, 3]]
  different = tmp_path / "other"
  different.mkdir()
  (different / "rank0.json").write_text(json.dumps(dict(manifest, units={})))
  monkeypatch.setenv("WBC_DATA_ROOT", str(different))
  with pytest.raises(ValueError, match="different motion manifest"):
    load_ranked_motion(str(path), cfg, **PARAMS)
  monkeypatch.setenv("WBC_DATA_ROOT", str(tmp_path))
  (folder / "ends.bin").write_bytes(b"bad")
  with pytest.raises(ValueError, match="boundaries"):
    load_ranked_motion(str(path), cfg, **PARAMS)


def test_import_preserves_relative_clip_boundaries(tmp_path, monkeypatch):
  from scripts.wbc.convert_motion_cache import main

  cache = tmp_path / "cache"
  backing = cache / "fp16"
  backing.mkdir(parents=True)
  index = b'{"ends": [2, 5], "motion_paths": ["/external/path/a", "/external/path/b"]}'
  meta = b'{"body_names": ["pelvis"], "joint_names": ["left_elbow_joint"]}'
  (cache / "motion_index.json").write_bytes(index)
  (backing / "meta.json").write_bytes(meta)
  for key, width in {
    "body_pos_w": 3,
    "body_lin_vel_w": 3,
    "body_quat_w": 4,
    "body_ang_vel_w": 3,
    "joint_pos": 1,
    "joint_vel": 1,
  }.items():
    np.ones((5, width), dtype=np.float16).tofile(backing / f"{key}.memmap")
  ends = np.array([2, 5], dtype="<i8").tobytes()
  unit = {
    "cache": "cache",
    "backing": "fp16",
    "frames": 5,
    "id": "walk",
    "index_sha256": hashlib.sha256(index).hexdigest(),
    "backing_meta_sha256": hashlib.sha256(meta).hexdigest(),
    "ends_sha256": hashlib.sha256(ends).hexdigest(),
  }
  output = tmp_path / "portable"
  manifests = tmp_path / "manifests"
  manifests.mkdir()
  path = manifests / "rank0.json"
  manifest = {"units": {"walk": unit}, "joint_names": ["right_elbow_joint"]}
  path.write_text(json.dumps(manifest))
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "convert_motion_cache.py",
      str(tmp_path),
      "--manifest-dir",
      str(manifests),
      "--output",
      str(output),
    ],
  )
  copied = output / "walk"
  with pytest.raises(ValueError, match="joint order"):
    main()
  assert not copied.exists()
  manifest["joint_names"] = ["left_elbow_joint"]
  path.write_text(json.dumps(manifest))
  main()
  assert (copied / "ends.bin").read_bytes() == ends
  assert not list(copied.glob("*.json"))
  assert not (copied / "body_pos_w.memmap").samefile(backing / "body_pos_w.memmap")


def test_h2_rejects_g1_clips_even_with_same_width(tmp_path):
  g1 = ROOT / "examples/g1/take102.npz"
  with pytest.raises(ValueError, match="Expected h2 motion"):
    load_qpos(g1, robot="h2")
  with np.load(g1) as data:
    path = tmp_path / "wrong-order.npz"
    np.savez(path, qpos=data["qpos"], joint_names=data["joint_names"])
  with pytest.raises(ValueError, match="joint order"):
    load_qpos(path, robot="h2")


def test_qpos_needs_an_order_and_accepts_motiondecode_manifest(tmp_path):
  folder = tmp_path / "motions"
  folder.mkdir()
  path = folder / "motion.npz"
  with np.load(ROOT / "examples/h2/take102.npz") as clip:
    qpos = clip["qpos"][:2]
  np.savez(path, qpos=qpos)
  with pytest.raises(ValueError, match="Missing joint order"):
    load_qpos(path, robot="h2")
  names = ["root"] * 7 + list(joint_order("h2"))
  manifest = tmp_path / "manifest.json"
  manifest.write_text(json.dumps({"qpos_names": names}))
  np.testing.assert_allclose(load_qpos(path, robot="h2"), qpos, atol=1e-6)
  with pytest.raises(ValueError, match="joint order"):
    load_qpos(path, robot="g1")
  np.savez(path, qpos=qpos, joint_names=joint_order("g1"), qpos_names=names)
  with pytest.raises(ValueError, match="joint order"):
    load_qpos(path, robot="h2")


@pytest.mark.parametrize("robot", ["g1", "r1", "h2", "rp1"])
def test_ranked_motion_checks_order_before_loading_files(tmp_path, monkeypatch, robot):
  monkeypatch.delenv("WBC_DATA_ROOT", raising=False)
  monkeypatch.setenv("WORLD_SIZE", "1")
  names = list(joint_order(robot))
  wrong = names.copy()
  wrong[4], wrong[5] = wrong[5], wrong[4]
  path = tmp_path / "rank0.json"
  path.write_text(
    json.dumps(dict(rank=0, fps=50, body_names=["pelvis"], joint_names=wrong))
  )
  with pytest.raises(ValueError, match="joint order"):
    load_ranked_motion(
      str(path),
      [],
      target_fps=50,
      num_envs=1,
      body_names=["pelvis"],
      joint_names=names,
      robot=robot,
    )


def test_screen_quarantines_whole_clips_preserving_source_ids():
  source = MotionSource(
    ["pelvis"],
    ["joint"],
    torch.arange(2, 13, 2),
    dict(
      body_pos_w=torch.zeros(12, 1, 3),
      body_lin_vel_w=torch.zeros(12, 1, 3),
      body_quat_w=torch.zeros(12, 1, 4),
      body_ang_vel_w=torch.zeros(12, 1, 3),
      joint_pos=torch.zeros(12, 1),
      joint_vel=torch.zeros(12, 1),
    ),
  )
  source.fields["joint_vel"][0] = 51
  source.fields["joint_pos"][3] = torch.nan
  source.fields["body_ang_vel_w"][6] = 30
  source.fields["body_pos_w"][9, 0, 0] = 0.51
  # A large COM velocity alone does not imply a fast pelvis origin.
  source.fields["body_lin_vel_w"][4] = 20
  source.fields["body_pos_w"][11, 0, 2] = -0.1
  ds = HostRankedDataset(
    motion_cfgs=[MotionSourceCfg(k, "", 1) for k in ("a", "b")],
    datasets=[source, source],
    num_envs=128,
  )
  ds.screen("pelvis")
  ids = torch.arange(ds.num_envs)
  sample = ds.sample_motion(
    ids, terminated_t=ids, rewind_mask=ids < 0, rewind_steps=ids
  )
  assert set(sample.motion_id.tolist()) == {2, 8}
  assert set(sample.start_t.tolist()) == {0, 1}
  assert ds.ends.tolist() == list(range(2, 25, 2))
  ds.frames[4, 0] = torch.inf
  with pytest.raises(ValueError, match="No safe motions in a"):
    ds.screen("pelvis")


def test_screen_before_rounding_and_across_cache_blocks(tmp_path):
  # 25.001 m/s rounds to a 0.5 m displacement in a half-precision cache.
  for name, speed in (("a", 25.001), ("b", 24.999)):
    q = np.zeros((2, 36))
    q[:, 2:4] = [0.8, 1]
    q[1, 0] = speed / 50
    np.savez(tmp_path / f"{name}.npz", qpos=q, joint_names=joint_order("g1"))
  cfg = [MotionSourceCfg("clips", str(tmp_path), 1.0)]
  ds = load_motion_dataset_collection(cfg, **PARAMS)
  ds.screen("pelvis")
  assert ds.sample_ends.tolist() == [0, 2]

  # A continuous clip spans a block, then a new clip starts far away.
  n = 65539
  fields = {
    k: torch.zeros(n, 1, w)
    for k, w in (
      ("body_pos_w", 3),
      ("body_lin_vel_w", 3),
      ("body_ang_vel_w", 3),
      ("body_quat_w", 4),
    )
  }
  fields.update(joint_pos=torch.zeros(n, 1), joint_vel=torch.zeros(n, 1))
  fields["body_pos_w"][65536:, 0, 0] = torch.tensor([0.6, 30, 30.5])
  # A 39.999 rad/s rotation can round above 40 in FP16.
  v = torch.tensor([36.0, 17.43, 0.0])
  v *= 39.999 / v.norm()
  fields["body_ang_vel_w"][-1, 0] = v
  assert v.half().float().norm() > 40
  source = MotionSource(["pelvis"], ["joint"], torch.tensor([65537, n]), fields)
  ds = HostRankedDataset(motion_cfgs=cfg, datasets=[source], num_envs=2)
  ds.screen("pelvis")
  assert ds.sample_ends.tolist() == [0, 2]
