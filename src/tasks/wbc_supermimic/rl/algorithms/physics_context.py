"""Physics randomization parameters as deviations from the nominal WBC model."""

import torch


class PhysicsContext:
  def __init__(self, env):
    self.env = env
    self.fields = []
    events = env.cfg.events

    # One density scale conditions both body mass and inertia, which are
    # randomized together. Read the actual model fields, not sampled ranges.
    for event, field, element, index_name, axes, floor in (
      ("contact_friction", "geom_friction", "geom", "geom_ids", [0], 1.0),
      ("contact_solref", "geom_solref", "geom", "geom_ids", [0, 1], 0.01),
      ("perturb_body_mass", "body_mass", "body", "body_ids", None, 1e-6),
      ("perturb_body_com", "body_ipos", "body", "body_ids", [0, 1, 2], 0.03),
      ("actuator_armature", "dof_armature", "joint", "joint_v_adr", None, 1e-6),
      ("joint_friction", "dof_frictionloss", "joint", "joint_v_adr", None, 0.25),
    ):
      if events.get(event) is None:
        continue
      params = env.event_manager.get_term_cfg(event).params
      asset_cfg = params.get("asset_cfg")
      asset = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
      selected = getattr(asset_cfg, f"{element}_ids", slice(None))
      ids = getattr(asset.indexing, index_name)[selected]
      if axes is not None:
        axes = params.get("axes") or axes
        channels = torch.as_tensor(axes, device=ids.device)
        index = (ids[:, None], channels)
      else:
        index = (ids,)
      self._add(field, index, floor)

    if events.get("pd_gains") is not None:
      term = env.event_manager.get_term_cfg("pd_gains").func
      self._add("actuator_gainprm", (term.kp_ids, 0), 1e-6)
      self._add("actuator_biasprm", (term.kd_ids, 2), 1e-6, sign=-1)
    self.dim = sum(center.numel() for _, _, center, _ in self.fields)

  def _add(self, field, index, floor, sign=1):
    center = self.env.sim.get_default_field(field)[index]
    scale = sign * center.abs().clamp_min(floor)
    self.fields.append((field, index, center, scale))

  def __call__(self):
    if not self.fields:
      return torch.empty(self.env.num_envs, 0, device=self.env.device)
    model = self.env.sim.model
    return torch.cat(
      [
        ((getattr(model, field)[(slice(None), *index)] - center) / scale).flatten(1)
        for field, index, center, scale in self.fields
      ],
      dim=-1,
    )

  def model_field(self, name, context):
    """Reconstruct a model field for replay rows, including nominal entries."""
    default = self.env.sim.get_default_field(name)
    batch = default.expand(len(context), *default.shape)
    offset = 0
    for field, index, center, scale in self.fields:
      width = center.numel()
      if field == name:
        batch = batch.clone()
        batch[(slice(None), *index)] = (
          context[:, offset : offset + width].reshape(len(context), *center.shape)
          * scale
          + center
        )
        break
      offset += width
    return batch
