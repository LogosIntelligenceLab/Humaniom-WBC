"""WBC randomization terms that require task-specific behavior."""

import math

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import sample_log_uniform, sample_uniform
from mjlab.utils.lab_api.string import resolve_matching_names_values


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
class randomize_pd_gains(ManagerTermBase):
  """Scale gains per MuJoCo actuator, rather than by mjlab actuator group."""

  def __init__(self, cfg, env):
    super().__init__(env)
    self.asset = env.scene["robot"]
    self.kp_ids, self.kp_low, self.kp_high = self._resolve(
      cfg.params["stiffness_range"]
    )
    self.kd_ids, self.kd_low, self.kd_high = self._resolve(cfg.params["damping_range"])
    gain = env.sim.get_default_field("actuator_gainprm")
    bias = env.sim.get_default_field("actuator_biasprm")
    self.kp_gain = gain[self.kp_ids, 0]
    self.kp_bias = bias[self.kp_ids, 1]
    self.kd_bias = bias[self.kd_ids, 2]

  def _resolve(self, ranges):
    ids, _, bounds = resolve_matching_names_values(ranges, self.asset.actuator_names)
    ctrl_ids = self.asset.indexing.ctrl_ids[torch.tensor(ids, device=self.device)]
    low, high = torch.tensor(bounds, device=self.device).unbind(1)
    if torch.any((low <= 0) | (high < low)):
      raise ValueError("PD gain scales must satisfy 0 < low <= high.")
    return ctrl_ids, low, high

  def __call__(self, env, env_ids, **kwargs):
    model = env.sim.model
    kp = sample_log_uniform(
      self.kp_low, self.kp_high, (len(env_ids), len(self.kp_ids)), self.device
    )
    kd = sample_log_uniform(
      self.kd_low, self.kd_high, (len(env_ids), len(self.kd_ids)), self.device
    )
    model.actuator_gainprm[env_ids[:, None], self.kp_ids, 0] = self.kp_gain * kp
    model.actuator_biasprm[env_ids[:, None], self.kp_ids, 1] = self.kp_bias * kp
    model.actuator_biasprm[env_ids[:, None], self.kd_ids, 2] = self.kd_bias * kd


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def perturb_body_mass(env, env_ids, asset_cfg: SceneEntityCfg, scale_range):
  """Apply the same uniformly sampled density multiplier to mass and inertia."""
  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene[asset_cfg.name]
  body_ids = asset.indexing.body_ids[asset_cfg.body_ids]
  scale = sample_uniform(*scale_range, (len(env_ids), len(body_ids)), env.device)
  model = env.sim.model
  mass = env.sim.get_default_field("body_mass")[body_ids]
  inertia = env.sim.get_default_field("body_inertia")[body_ids]
  model.body_mass[env_ids[:, None], body_ids] = mass * scale
  model.body_inertia[env_ids[:, None], body_ids] = inertia * scale[..., None]


@requires_model_fields("geom_solref", recompute=RecomputeLevel.set_const)
def randomize_geom_solref(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
  time_constant_range: tuple[float, float],
  damping_ratio_range: tuple[float, float],
) -> None:
  """Randomize contact solref time constant and damping ratio per environment."""
  env_ids = resolve_env_ids(env, env_ids).to(device=env.device, dtype=torch.long)
  asset = env.scene[asset_cfg.name]
  geom_ids = torch.as_tensor(
    asset.indexing.geom_ids[asset_cfg.geom_ids],
    dtype=torch.long,
    device=env.device,
  )
  env_grid, geom_grid = torch.meshgrid(env_ids, geom_ids, indexing="ij")
  time_constant = torch.empty(len(env_ids), device=env.device).uniform_(
    *time_constant_range
  )
  damping_ratio = (
    torch.empty(len(env_ids), device=env.device)
    .uniform_(math.log(damping_ratio_range[0]), math.log(damping_ratio_range[1]))
    .exp_()
  )
  env.sim.model.geom_solref[env_grid, geom_grid, 0] = time_constant[:, None]
  env.sim.model.geom_solref[env_grid, geom_grid, 1] = damping_ratio[:, None]


class random_joint_offset(ManagerTermBase):
  """Randomize the target offset of the WBC action, not the joint state."""

  def __init__(self, cfg, env):
    super().__init__(env)
    asset = env.scene["robot"]
    joint_ids, _, bounds = resolve_matching_names_values(cfg.params, asset.joint_names)
    self.joint_ids = torch.tensor(joint_ids, device=self.device)
    self.low, self.high = torch.tensor(bounds, device=self.device).unbind(1)

  def __call__(self, env, env_ids, **kwargs):
    offsets = sample_uniform(
      self.low, self.high, (len(env_ids), len(self.joint_ids)), self.device
    )
    action = env.action_manager.get_term("action")
    action.offset[env_ids[:, None], self.joint_ids] = offsets
