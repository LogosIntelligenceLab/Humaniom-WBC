from src.tasks.wbc.mdp.motion_quality import reference_clearance_cost, support_height


def imagined_quality(inputs, term):
  foot = term.clearance
  reference = support_height(
    inputs.ref_body_pos[:, foot.ref_ids],
    inputs.ref_body_quat[:, foot.ref_ids],
    foot.points,
    foot.radii,
  )
  actual = (
    support_height(
      inputs.body.position[:, term.rows],
      inputs.body.orientation[:, term.rows],
      foot.points,
      foot.radii,
    )
    - inputs.origin[:, 2:3]
  )
  return term.score(
    inputs.start["ankle_qacc"].square().sum(-1),
    reference_clearance_cost(reference, actual),
  )
