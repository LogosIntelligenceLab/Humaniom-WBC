"""Check reset and four-point kinematics against the independent rollout FK."""

from types import SimpleNamespace

import pytest
import torch

from src.assets.robots import ROBOTS
from src.tasks.wbc.mdp.commands import RobotTracking
from src.tasks.wbc.mdp.sparse import PelvisForwardKinematics
from src.tasks.wbc.utils.math import normalize, quat_rotate
from src.tasks.wbc_supermimic.rl.models.forward_kinematics import ForwardKinematics


@pytest.fixture(scope="module", params=ROBOTS)
def robot(request):
  asset = ROBOTS[request.param]()
  model = asset.config.spec_fn().compile()
  bodies = [model.body(i).name for i in range(1, model.nbody)]
  joints = [model.joint(i).name for i in reversed(range(1, model.njnt))]
  reference = ForwardKinematics(
    model,
    torch.arange(1, model.nbody),
    torch.tensor([model.joint(name).qposadr[0] for name in joints]),
    torch.arange(len(bodies)),
  )
  return model, bodies, joints, reference, asset.frames.effectors


def test_four_point_fk_and_gradient(robot):
  model, bodies, names, reference, effectors = robot
  fk = PelvisForwardKinematics(model, bodies[0], effectors, names, "cpu")
  generator = torch.Generator().manual_seed(15)
  q = torch.randn(8, len(names), generator=generator, requires_grad=True)
  zero = torch.zeros(8, 3)
  root = torch.tensor([1.0, 0, 0, 0]).expand(8, -1)
  target = reference(zero, root, q, zero, zero, torch.zeros_like(q))
  rows = [bodies.index(name) for name in effectors]
  expected = torch.cat([x[:, rows] for x in target[:2]], dim=-1)
  actual = torch.cat(fk(q), dim=-1)
  weights = torch.randn(actual.shape, generator=generator)
  torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
  torch.testing.assert_close(
    torch.autograd.grad(actual, q, weights)[0],
    torch.autograd.grad(expected, q, weights)[0],
    atol=5e-6,
    rtol=1e-5,
  )


def test_reset_recovers_root_link_twist_from_subtree_cvel(robot):
  model, bodies, names, reference, _ = robot
  cmd = SimpleNamespace(
    _reset_fk=PelvisForwardKinematics(model, bodies[0], bodies, names, "cpu"),
    _mass_fraction=torch.tensor(
      model.body_mass[1:, None] / model.body_mass.sum(), dtype=torch.float32
    ),
    _body_ipos=torch.tensor(model.body_ipos[1:], dtype=torch.float32),
  )
  generator = torch.Generator().manual_seed(17)
  q = torch.randn(8, len(names), generator=generator)
  root = normalize(torch.randn(8, 4, generator=generator))
  linear, omega = torch.randn(2, 8, 3, generator=generator)
  omega[0] = 0
  p, r, _, _ = reference(
    torch.zeros_like(linear), root, q, linear, omega, torch.zeros_like(q)
  )
  centers = p + quat_rotate(r, cmd._body_ipos.expand_as(p))
  com = (centers * cmd._mass_fraction).sum(1)
  cvel = linear + torch.cross(omega, com, dim=-1)
  actual = RobotTracking._root_link_velocity(cmd, q, root, cvel, omega)
  torch.testing.assert_close(
    actual, torch.cat((linear, omega), dim=-1), atol=2e-6, rtol=1e-5
  )
