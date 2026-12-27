from types import SimpleNamespace

import torch

from src.tasks.wbc_supermimic.mdp import events
from src.tasks.wbc_supermimic.rl.algorithms.physics_context import PhysicsContext


def test_physics_context_reads_effective_values_after_randomization():
  default = dict(
    geom_friction=torch.ones(2, 3),
    geom_solref=torch.tensor([[0.02, 1.0], [0.02, 1.0]]),
    body_mass=torch.tensor([2.0, 3.0]),
    body_ipos=torch.zeros(2, 3),
    dof_armature=torch.tensor([0.01, 0.02]),
    dof_frictionloss=torch.tensor([0.1, 0.1]),
    actuator_gainprm=torch.tensor([[100.0], [100.0]]),
    actuator_biasprm=torch.tensor([[0.0, 0.0, -4.0], [0.0, 0.0, -4.0]]),
  )
  model = SimpleNamespace(
    **{key: value.expand(2, *value.shape).clone() for key, value in default.items()}
  )
  asset_cfg = SimpleNamespace(name="robot", geom_ids=[0], body_ids=[0], joint_ids=[0])
  term_cfg = SimpleNamespace(
    params={"asset_cfg": asset_cfg},
    func=SimpleNamespace(kp_ids=torch.tensor([1]), kd_ids=torch.tensor([1])),
  )
  names = (
    "contact_friction",
    "contact_solref",
    "perturb_body_mass",
    "perturb_body_com",
    "actuator_armature",
    "joint_friction",
    "pd_gains",
  )
  env = SimpleNamespace(
    num_envs=2,
    cfg=SimpleNamespace(events=dict.fromkeys(names, term_cfg)),
    event_manager=SimpleNamespace(get_term_cfg=lambda _: term_cfg),
    scene={
      "robot": SimpleNamespace(
        indexing=SimpleNamespace(
          geom_ids=torch.tensor([1, 0]),
          body_ids=torch.tensor([1, 0]),
          joint_v_adr=torch.tensor([1, 0]),
        )
      )
    },
    sim=SimpleNamespace(model=model, get_default_field=default.__getitem__),
  )
  context = PhysicsContext(env)
  assert context.dim == 11
  torch.testing.assert_close(context(), torch.zeros(2, 11))

  model.geom_friction[1, 1, 0] = 1.1
  model.geom_solref[1, 1] = torch.tensor([0.03, 1.5])
  model.body_mass[1, 1] = 3.3
  model.body_ipos[1, 1] = torch.tensor([0.015, 0.0, -0.015])
  model.dof_armature[1, 1] = 0.024
  model.dof_frictionloss[1, 1] = 0.15
  model.actuator_gainprm[1, 1, 0] = 120.0
  model.actuator_biasprm[1, 1, 2] = -6.0
  expected = torch.tensor([0.1, 0.5, 0.5, 0.1, 0.5, 0.0, -0.5, 0.2, 0.2, 0.2, 0.5])
  torch.testing.assert_close(context()[1], expected)


def test_push_event_marks_only_the_affected_envs(monkeypatch):
  applied = []
  monkeypatch.setattr(
    events, "push_by_setting_velocity", lambda _, ids, *_args: applied.append(ids)
  )
  env = SimpleNamespace(num_envs=4, extras={"pushed": torch.zeros(4, dtype=torch.bool)})
  ids = torch.tensor([1, 3])
  events.push_with_step_flag(env, ids, {"x": (-0.2, 0.2)})
  torch.testing.assert_close(applied[0], ids)
  torch.testing.assert_close(
    env.extras["pushed"], torch.tensor([False, True, False, True])
  )
