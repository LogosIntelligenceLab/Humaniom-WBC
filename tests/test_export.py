"""Exercise both deployment backends without training or private weights."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
import torch
import yaml
from tensordict import TensorDict

from scripts.wbc.eval_sim2real import __main__ as evaluation
from scripts.wbc.eval_sim2real.__main__ import motiondecode_summary
from scripts.wbc.eval_sim2real.datasets import clips, load_reference
from scripts.wbc.eval_sim2real.gpu_ref import kinematics, reference_poses
from scripts.wbc.eval_sim2real.observations import Observations, _matrix
from scripts.wbc.eval_sim2real.reference import dense_reference, gravity, relative_quat
from scripts.wbc.eval_sim2real.sim import (
  Deployment,
  Rollout,
  contact_groups,
  make_plant,
  pelvis_failed,
  resolve,
)
from scripts.wbc.export import export_and_verify
from src.tasks.wbc.config.env_cfgs import wbc_env_cfg
from src.tasks.wbc.config.rl_cfg import wbc_ppo_runner_cfg
from src.tasks.wbc.motion.dataset import joint_order, load_qpos
from src.tasks.wbc.rl.export import deployment_config, load_checkpoint_actor
from src.tasks.wbc.rl.models.mlp_model import LayerNormMLP
from src.tasks.wbc.rl.modules.normalization import VecNorm


def test_g1_sim2real_effort_limits():
  _, joints, limits = make_plant("g1")
  by_name = dict(zip(joints, limits, strict=True))
  for side in ("left", "right"):
    assert by_name[f"{side}_hip_pitch_joint"] == 88
    assert by_name[f"{side}_hip_roll_joint"] == 88
    assert by_name[f"{side}_knee_joint"] == 139
    assert by_name[f"{side}_wrist_roll_joint"] == 25
    assert by_name[f"{side}_wrist_pitch_joint"] == 5
    assert by_name[f"{side}_wrist_yaw_joint"] == 5


def test_rp1_partymimic_control_parameters():
  model, names, limits = make_plant("rp1")
  cfg = wbc_env_cfg(robot="rp1")
  robot = cfg.scene.entities["robot"]
  assert model.nq == 35 and names == robot.joint_names_simulation
  # Group indices in the native PartyMimic leg, waist, arm order.
  groups = [0, 0, 1, 0, 2, 2] * 2 + [0, 0] + [1, 3, 3, 3, 3, 3, 3] * 2
  kp, kd, effort, armature = np.array(
    [
      [120, 7.5, 140, 0.0290856],
      [35, 2.5, 55, 0.00884],
      [25, 1.5, 64, 0.006266268],
      [12.5, 0.75, 32, 0.00313313],
    ]
  )[groups].T
  training = robot.build().compile()
  order = np.argsort(training.actuator_trnid[:, 0])
  np.testing.assert_array_equal(training.actuator_trnid[order, 0], np.arange(1, 29))
  np.testing.assert_allclose(training.actuator_gainprm[order, 0], kp)
  np.testing.assert_allclose(training.actuator_biasprm[order, 2], -kd)
  np.testing.assert_allclose(training.actuator_forcerange[order, 1], effort)
  np.testing.assert_allclose(training.dof_armature, model.dof_armature)
  np.testing.assert_allclose(training.dof_frictionloss, model.dof_frictionloss)
  np.testing.assert_allclose(limits, effort)
  np.testing.assert_allclose(model.dof_armature[6:], armature)
  np.testing.assert_allclose(model.dof_frictionloss[6:], 0.1)
  np.testing.assert_allclose(
    resolve(cfg.actions["action"].scale, names), 0.25 * effort / kp
  )


def test_g1_reference_rounds_world_poses_after_fk(tmp_path):
  model, joints, _ = make_plant("g1")
  q = np.tile(model.qpos0, (13, 1)).astype(np.float32)
  q[:, 0] = np.linspace(0, 1, len(q))
  q[:, 7] = 0.51234
  path = tmp_path / "test.npz"
  np.savez(path, qpos=q, joint_names=joints)
  samples = load_reference(path, 120, "g1")
  np.testing.assert_allclose(samples[:, 0], np.arange(6) / 5, atol=1e-7)
  ref, pos, rot, _ = reference_poses(model, torch.from_numpy(samples), "g1")
  np.testing.assert_array_equal(ref, samples.astype(np.float16))
  data = mujoco.MjData(model)
  data.qpos[:] = samples[1]
  mujoco.mj_kinematics(model, data)
  np.testing.assert_array_equal(pos[1], data.xpos.astype(np.float32).astype(np.float16))
  quat = data.xquat.astype(np.float32).astype(np.float16)
  # The deployment feedback computes the rotation in the cached dtype.
  np.testing.assert_array_equal(rot[1], _matrix(quat))


def test_g1_compiled_inertia_includes_motor_armature():
  model, _, _ = make_plant("g1")
  fields = ("dof_M0", "dof_invweight0", "body_invweight0")
  compiled = {name: getattr(model, name).copy() for name in fields}
  assert np.all(model.dof_armature[6:] > 0)
  mujoco.mj_setConst(model, mujoco.MjData(model))
  for name in fields:
    np.testing.assert_array_equal(compiled[name], getattr(model, name))


def test_g1_dense_reference_precision():
  # Sim2Real 0ea97bb, including a near-vertical pelvis and both window bounds.
  q = np.array(
    [[0.592, -0.179, 0.645, 0.143], [0.71, 0, 0.71, 0.006]], dtype=np.float32
  )
  q = (
    (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float16).astype(np.float32)
  )
  pos = np.array([[0.7, -0.25, 0.9], [1.15, 0.05, 0.35]], dtype=np.float32)
  local, offset = dense_reference(np.column_stack((pos, q)), [-1, 1], [0, 2])
  np.testing.assert_array_equal(local[[0, 1], [0, 1], :2], 0)
  np.testing.assert_array_equal(
    local[[0, 1], [1, 0], :2],
    [[0.5390625, 0.04345703125], [-0.45263671875, -0.296142578125]],
  )
  np.testing.assert_allclose(offset[0, [0, 3]], [0.99978733, 4.76837158e-6], atol=1e-7)
  # Golden values from the two reset headings in Sim2Real 0ea97bb.
  _, offsets = dense_reference(np.column_stack((pos, q)), [0], [0, 1, 2])
  target = q[::-1, None].astype(np.float16)
  expected = [
    [0.96736300, 0.24727505, -0.04257712, 0.03196347],
    [0.96759748, -0.24741778, 0.04260927, -0.03187263],
  ]
  np.testing.assert_allclose(
    relative_quat(offsets, q, target)[:, 0], expected, atol=1e-7
  )
  np.testing.assert_allclose(gravity(q)[2], [0.093889117, 0.00014225009], atol=1e-8)


def test_motiondecode_failure_thresholds():
  assert not pelvis_failed(0.30, -0.8)
  assert pelvis_failed(-0.301, 0)
  assert pelvis_failed(0, 0.801)


def test_motiondecode_split_weights():
  groups = {
    f"eval/{name}": dict(motions=n, completed=n, body_mm=n, wrist_mm=n)
    for name, n in (
      ("ground", 60),
      ("locomotion", 80),
      ("manipulation", 48),
      ("dance", 40),
      ("extra", 10),
    )
  }
  assert motiondecode_summary(groups) == {
    "motions": 228,
    "completed": 228,
    "body_mm": 57,
    "wrist_mm": 64,
  }
  groups["eval/ground"]["motions"] = 1
  assert motiondecode_summary(groups) is None


@pytest.mark.parametrize("robot", ["g1", "r1", "h2", "rp1"])
def test_take102_examples_have_no_self_collisions(robot):
  model, joints, _ = make_plant(robot)
  data = mujoco.MjData(model)
  folder = Path(__file__).resolve().parents[1] / "examples" / robot
  for path, fps in clips(folder, joints):
    qpos = load_qpos(path, source_fps=fps, robot=robot)
    assert qpos.shape == (1457, model.nq)
    assert np.all(qpos[:, 7:] >= model.jnt_range[1:, 0])
    assert np.all(qpos[:, 7:] <= model.jnt_range[1:, 1])
    for frame, pose in enumerate(qpos):
      data.qpos[:] = pose
      mujoco.mj_fwdPosition(model, data)
      for contact in data.contact:
        assert 0 in model.geom_bodyid[contact.geom], (path, frame)


def make_checkpoint(path, sparse, robot_name="g1"):
  runner = wbc_ppo_runner_cfg(sparse=sparse, robot=robot_name)
  cfg = wbc_env_cfg(sparse=sparse, robot=robot_name)
  command = cfg.commands["motion"]
  names = cfg.scene.entities["robot"].joint_names_simulation
  robot = SimpleNamespace(
    cfg=cfg.scene.entities["robot"],
    joint_names=names,
    data=SimpleNamespace(default_joint_pos=torch.zeros(1, len(names))),
    actuators=[
      SimpleNamespace(cfg=a) for a in cfg.scene.entities["robot"].articulation.actuators
    ],
  )
  motion = SimpleNamespace(
    cfg=command,
    tracking_body_names=list(command.tracking_body_names),
    tracking_joint_names=names,
    root_body_name=command.root_body_name,
    anchor_body_name=command.anchor_body_name,
    future_steps=torch.tensor(command.future_steps),
  )
  action = SimpleNamespace(joint_names=names, action_scaling=torch.ones(len(names)))
  env = SimpleNamespace(
    cfg=cfg,
    scene={"robot": robot},
    action_manager=SimpleNamespace(get_term=lambda _: action),
    command_manager=SimpleNamespace(get_term=lambda _: motion),
  )
  shapes = {
    "policy": [42 + 17 * len(names)],
    "command": [8 * (9 + len(names))],
    "feedback": [288],
  }
  if sparse:
    shapes["sparse_command"] = [360]
  sample = TensorDict({k: torch.zeros(1, *v) for k, v in shapes.items()}, [1])
  actor_cfg = dict(
    hidden_dims=(16, 16),
    activation="mish",
    distribution_cfg=runner.actor.distribution_cfg,
  )
  actor = LayerNormMLP(sample, runner.obs_groups, "actor", len(names), **actor_cfg)
  actor.normalizers = torch.nn.ModuleDict({k: VecNorm(v) for k, v in shapes.items()})
  for norm in actor.normalizers.values():
    norm.ssq.fill_(1.0)
    norm.count.fill_(1.0)
  deploy = deployment_config(SimpleNamespace(unwrapped=env), actor)
  deploy["motion"]["motion_path"] = "/old/training/data"
  if sparse:
    with torch.no_grad():
      actor.mlp[-1].bias.fill_(2.0)
  actor_cfg["class_name"] = "src.tasks.wbc_supermimic.rl.models.mlp_model.LayerNormMLP"
  torch.save(
    {
      "actor_state_dict": actor.state_dict(),
      "infos": {
        "runner_cfg": {
          "actor": actor_cfg,
          "obs_groups": runner.obs_groups,
          "clip_actions": 0.25 if sparse else None,
        },
        "deployment": deploy,
        "obs_shapes": shapes,
      },
    },
    path,
  )


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("robot", ["g1", "r1", "h2", "rp1"])
def test_export_and_closed_loop(tmp_path, sparse, robot):
  path = tmp_path / "checkpoint.pt"
  make_checkpoint(path, sparse, robot)
  with pytest.raises(ValueError, match="EMA"):
    load_checkpoint_actor(path, ema=True)
  with patch("torch.load", wraps=torch.load) as load:
    config, result = export_and_verify(path, tmp_path)
    assert load.call_count == 1
  motion = yaml.safe_load(config.read_text())["motion"]
  assert "motion_path" not in motion
  assert motion.get("heading") == ("twist" if robot != "g1" and not sparse else None)
  assert result["max_abs_delta"] < 1e-5
  expected = {"r1": (1002, 1098), "rp1": (1102, 1166)}.get(robot, (1127, 1183))
  assert sum(v[0] for v in result["inputs"].values()) == expected[sparse]
  rollout = Rollout(config, delay_ms=15)
  if sparse:
    zeros = {k: np.zeros(v, dtype=np.float32) for k, v in result["inputs"].items()}
    action = rollout.session.run(["action"], zeros)[0]
    np.testing.assert_allclose(action, 0.25)
  assert rollout.robot == robot
  training = wbc_env_cfg(robot=robot).rewards["tracking/body_pos"].params
  assert (
    tuple(rollout.model.body(i).name for i in rollout.bodies)
    == training["asset_cfg"].body_names
  )
  groups = contact_groups(rollout.model, rollout.feet)
  for side, foot in enumerate(rollout.feet):
    ids = np.where(rollout.model.geom_bodyid == foot)[0]
    assert len(ids) and np.all(groups[ids] == side)
  sample = load_qpos(
    Path(__file__).resolve().parents[1] / "examples" / robot / "take102.npz",
    robot=robot,
  )
  report = rollout.run(sample[:3])
  assert report["frames"] == 2 and np.isfinite(report["wrist_mm"])

  trace = tmp_path / "trace.npz"
  assert rollout.run(sample[:3], trace=trace) == report
  with np.load(trace) as saved:
    assert saved["contact_force"].shape == (2, 7)
    assert saved["robot"].item() == robot
    assert tuple(saved["joint_names"]) == joint_order(robot)
  assert load_qpos(trace, robot=robot).shape == sample[:2].shape
  with pytest.raises(FileExistsError):
    rollout.run(sample[:3], trace=trace)

  # A 27 cm discrepancy is valid for evaluation. Exclude the next, failed frame.
  shifted = np.repeat(sample[:1], 3, axis=0)
  shifted[1:, 2] += [0.27, 0.50]
  failed = rollout.run(shifted)
  assert not failed["completed"]
  assert (failed["frames"], failed["valid_frames"]) == (2, 1)
  # G1 rounds each world position independently to the FP16 cache grid.
  height = shifted[:2, 2]
  if robot == "g1":
    height = height.astype(np.float16).astype(float)
  assert failed["pelvis_z_cm"] == pytest.approx(100 * (height[1] - height[0]))
  # One FP16 spacing near 1 m is 0.977 mm. Reset and target round separately.
  for key in ("body_mm", "wrist_mm", "feet_mm"):
    assert failed[key] == pytest.approx(270.0, abs=1.0 if robot == "g1" else 1e-3)
  assert rollout.run(shifted[::2])["valid_frames"] == 1

  # Coincident robot/reference poses give zero FK translation error and identity
  # rotation residuals at every look-ahead step, including clipped endpoints.
  fixed = np.repeat(sample[:1], 2, axis=0)
  data = mujoco.MjData(rollout.model)
  data.qpos[:] = fixed[0]
  mujoco.mj_kinematics(rollout.model, data)
  reference = Observations(rollout.model, rollout.cfg, fixed)
  obs = reference.compute(data, 1)
  expected = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0], 8 * 4)
  np.testing.assert_allclose(
    obs["feedback"], expected, atol=1e-3 if robot == "g1" else 1e-6
  )
  if sparse:
    np.testing.assert_allclose(obs["sparse_command"][:3], 0)
  else:
    assert obs["command"][2] == pytest.approx(reference.qpos[0, 2])


def test_clip_and_directory_use_same_manifest(tmp_path):
  base = tmp_path / "set"
  folder = base / "motions"
  folder.mkdir(parents=True)
  path = folder / "clip.npz"
  np.savez(path, qpos=np.ones((13, 36)))
  manifest = base / "manifest.json"
  manifest.write_text(
    json.dumps({"timestep": 1 / 120, "qpos_names": ["root"] * 7 + ["j"]})
  )
  index = base / "motion-list.txt"
  index.write_text("motions/clip.npz")
  hashes = {
    f.relative_to(base).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
    for f in (manifest, index, path)
  }
  (base / "checksums.json").write_text(json.dumps(hashes))
  for root in (tmp_path, base, folder, path):
    assert list(clips(root, ["j"])) == [(path, 120.0)]
  with pytest.raises(ValueError, match="joint order"):
    list(clips(path, ["other"]))
  path.write_bytes(b"modified")
  with pytest.raises(ValueError, match="Checksum"):
    list(clips(path, ["j"]))


def test_benchmark_cli(tmp_path, monkeypatch, capsys):
  monkeypatch.chdir(tmp_path)
  args = ["eval_sim2real", "--policy", "policy.yaml", "--output-dir", "out"]
  monkeypatch.setattr(sys, "argv", args)
  with pytest.raises(SystemExit) as exc:
    evaluation.main()
  assert exc.value.code == 2
  assert "docs/evaluation.md" in capsys.readouterr().err

  base = Path("data/eval/motiondecode")
  for name in evaluation.MOTIONDECODE:
    root = base / name
    root.mkdir(parents=True)
    (root / "manifest.json").write_text("{}")
    (root / "motion-list.txt").write_text("a.npz\nb.npz\n")
    for clip in ("a.npz", "b.npz"):
      np.savez(root / clip, qpos=np.ones((2, 36)), joint_names=joint_order("g1"))
    hashes = {
      p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()
    }
    raw = json.dumps(hashes).encode()
    (root / "checksums.json").write_bytes(raw)
    monkeypatch.setitem(
      evaluation.MOTIONDECODE,
      name,
      evaluation.MOTIONDECODE[name]._replace(
        count=2, digest=hashlib.sha256(raw).hexdigest()
      ),
    )

  with patch("torch.cuda.is_available", return_value=False), pytest.raises(SystemExit):
    evaluation.main()
  assert "--device cpu" in capsys.readouterr().err
  with (
    patch("torch.cuda.is_available", return_value=True),
    patch("scripts.wbc.eval_sim2real.gpu.GpuRollout") as gpu,
  ):
    gpu.return_value.robot = "g1"
    gpu.return_value.run_many.return_value = [
      dict(completed=1, body_mm=2, wrist_mm=3)
    ] * 8
    evaluation.main()
    report = json.loads(Path("out/summary.json").read_text())
    assert report["device"] == "gpu" and report["motiondecode"]["motions"] == 8
    assert report["physics"] == "mujoco_warp" and report["onnxruntime"]
    assert report["g1_sim2real_revision"] == "0ea97bb"
    jobs, count = gpu.return_value.run_many.call_args.args
    assert len(jobs) == 8 and count == 96

  args += ["--device", "cpu"]
  with patch.object(evaluation, "Rollout") as simulator:
    simulator.return_value.robot = "g1"
    simulator.return_value.run.return_value = dict(completed=1, body_mm=2, wrist_mm=3)

    def run(*options):
      monkeypatch.setattr(sys, "argv", args + list(options))
      evaluation.main()
      return json.loads(Path("out/summary.json").read_text())

    report = run()
    assert report["device"] == "cpu"
    simulator.return_value.robot = "h2"
    with pytest.raises(SystemExit):
      run()
    assert "G1-only" in capsys.readouterr().err
    simulator.return_value.robot = "g1"
    assert report["motiondecode"]["motions"] == 8
    assert len(report["groups"]) == 4
    partial = run("--limit", "1")
    assert partial["all"]["motions"] == 4 and "motiondecode" not in partial
    (base / "dance/checksums.json").write_text("{}")
    with pytest.raises(SystemExit):
      run()
    assert "Unexpected MotionDecode revision" in capsys.readouterr().err
    custom = run("--motions", str(base / "ground"))
    assert custom["all"]["motions"] == 2 and "motiondecode" not in custom


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("robot", ["g1", "r1", "h2", "rp1"])
def test_batched_observations_match_cpu(tmp_path, sparse, robot):
  from scripts.wbc.eval_sim2real.gpu_obs import Observations as Batched

  path = tmp_path / "checkpoint.pt"
  make_checkpoint(path, sparse, robot)
  cfg = load_checkpoint_actor(path)[1]["deployment"]
  model, _, _ = make_plant(robot)
  folder = Path(__file__).resolve().parents[1] / "examples" / robot
  sample = load_qpos(folder / "take102.npz", robot=robot)
  clips = [sample[20:28], sample[50:58]]
  clips[1][:, :2] += [2.1, -1.3]
  refs = torch.tensor(np.concatenate(clips), dtype=torch.float32)
  pos, rot = kinematics(model, refs)
  ref, ref_pos, ref_rot, _ = reference_poses(model, refs, robot)
  batch = Batched(model, cfg, ref, [0, 8, 16])
  cpu = [Observations(model, cfg, clip) for clip in clips]
  data = [mujoco.MjData(model) for _ in clips]
  first = torch.tensor([0, 8])
  for t in range(1, 8):
    expected = []
    for i, (plant, obs) in enumerate(zip(data, cpu, strict=True)):
      plant.qpos[:] = clips[i][t - 1]
      plant.qvel[:] = i + 0.1 * t
      mujoco.mj_kinematics(model, plant)
      expected.append(obs.compute(plant, t))
      obs.action.fill(i + t)
    cur = first + t
    actual = batch.compute(
      refs[cur - 1],
      torch.tensor(np.stack([d.qvel for d in data]), dtype=torch.float32),
      pos[cur - 1],
      rot[cur - 1],
      ref,
      ref_pos,
      ref_rot,
      cur,
      first,
      first + 7,
    )
    for i, item in enumerate(expected):
      for key, x in item.items():
        np.testing.assert_allclose(actual[key][i].numpy(), x, atol=2e-6)
      batch.action[i].fill_(i + t)


@pytest.mark.skipif(
  os.environ.get("WBC_TEST_TRAINING") != "1",
  reason="Requires CUDA and ONNX Runtime GPU",
)
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("robot", ["g1", "rp1"])
def test_parallel_rollout(tmp_path, sparse, robot):
  from scripts.wbc.eval_sim2real.gpu import GpuRollout

  path = tmp_path / "checkpoint.pt"
  make_checkpoint(path, sparse, robot)
  cfg, _ = export_and_verify(path, tmp_path)
  sample = load_qpos(
    Path(__file__).resolve().parents[1] / "examples" / robot / "take102.npz",
    robot=robot,
  )
  shifted = np.repeat(sample[:1], 4, axis=0)
  shifted[1:, 2] += [0.27, 0.50, 0.51]
  motions = [shifted, sample[:7], shifted[::2]]
  jobs = []
  for i, qpos in enumerate(motions):
    np.savez(tmp_path / f"{i}.npz", qpos=qpos, joint_names=joint_order(robot))
    jobs.append((tmp_path / f"{i}.npz", 50, tmp_path / f"trace{i}.npz"))
  delay = 25 if sparse else 0
  cpu = Rollout(cfg, delay)
  results = GpuRollout(cfg, delay).run_many(jobs, 2)
  native = GpuRollout(None, delay, checkpoint=path).run_many(
    [(p, f, None) for p, f, _ in jobs], 2
  )
  for i, ((path, fps, trace), result) in enumerate(zip(jobs, results, strict=True)):
    reference = tmp_path / f"cpu{i}.npz"
    baseline = cpu.run(load_qpos(path, source_fps=fps, robot=robot), reference)
    for key in ("completed", "frames", "total_frames", "valid_frames"):
      assert result[key] == baseline[key] == native[i][key]
    with np.load(reference) as a, np.load(trace) as b:
      assert set(a.files) == set(b.files)
      for key in a.files:
        assert a[key].shape == b[key].shape
        if key in ("joint_names", "robot"):
          np.testing.assert_array_equal(a[key], b[key])
        else:
          assert np.isfinite(b[key]).all()
      np.testing.assert_array_equal(a["reference"], b["reference"])
      np.testing.assert_allclose(a["target"][0], b["target"][0], atol=2e-5)
    assert result["body_mm"] == pytest.approx(native[i]["body_mm"], abs=0.1)
  assert results[0]["valid_frames"] == 1 and results[0]["frames"] == 2
  assert results[2]["valid_frames"] == 1 and results[2]["frames"] == 1
  assert results[0]["body_mm"] == pytest.approx(270.0, abs=1.0)


def test_deployment_rejects_wrong_base_and_intermediate_ankle(tmp_path):
  path = tmp_path / "checkpoint.pt"
  make_checkpoint(path, True, "h2")
  cfg = load_checkpoint_actor(path)[1]["deployment"]
  cfg["motion"]["anchor_body_name"] = "torso_link"
  with pytest.raises(ValueError, match="free base"):
    Deployment(cfg, 0)
  cfg["motion"]["anchor_body_name"] = "pelvis"
  for group in ("sparse_command", "feedback"):
    (term,) = cfg["observation"][group].values()
    actual = term["body_names"]
    term["body_names"] = (*actual[:-1], "right_ankle_roll_link")
    with pytest.raises(ValueError, match=group):
      Deployment(cfg, 0)
    term["body_names"] = actual
