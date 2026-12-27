from dataclasses import dataclass, field

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from src.tasks.wbc.motion.config import MotionMixtureCfg
from src.tasks.wbc.motion.multi_dataset import load_motion_dataset_collection
from src.tasks.wbc.motion.ranked import load_ranked_motion
from src.tasks.wbc.utils.math import normalize, quat_mul, quat_rotate

from .sparse import PelvisForwardKinematics, relocated_targets
from .transforms import (
  _body_pose_in_anchor_frame,
  _compiled_current_tracking_state,
  _compiled_motion_local_obs,
  _compiled_root_diff_obs,
  _compiled_tracking_errors,
  quat_from_euler_xyz,
  sample_uniform,
)
from .utils import find_bodies, find_joints


class RobotTracking(CommandTerm):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.asset = env.scene["robot"]
    self.device_index_cache = {}
    motion_cfgs = list(cfg.motion.sources.values())
    future_steps = sorted(cfg.future_steps)
    diff_future_steps = sorted(cfg.diff_future_steps)
    if not {0, 1}.issubset(future_steps):
      raise ValueError(
        "Motion windows must include the observation and reward frames (0, 1)"
      )
    if not set(diff_future_steps).issubset(future_steps):
      raise ValueError("Velocity offsets must be present in the motion window")
    self.obs_current_step_index = future_steps.index(0)
    self.reward_current_step_index = future_steps.index(1)
    self.use_twist = env.cfg.robot_name != "g1"
    self.anchor_body_name = cfg.anchor_body_name
    self.root_body_name = cfg.root_body_name
    # Reset writes the free joint directly and Sparse relocates about point zero.
    base = self.asset.body_names[0]
    if (
      self.root_body_name != base
      or self.anchor_body_name != base
      or cfg.sparse_body_names[:1] != (base,)
    ):
      raise ValueError(
        f"Root, anchor and first Sparse target must be the free base {base}"
      )
    keys = ("x", "y", "z", "roll", "pitch", "yaw")
    self.pose_range = torch.tensor(
      [cfg.pose_range.get(key, (0.0, 0.0)) for key in keys], device=self.device
    )
    self.velocity_range = torch.tensor(
      [cfg.velocity_range.get(key, (0.0, 0.0)) for key in keys], device=self.device
    )
    self.init_joint_pos_noise = cfg.init_joint_pos_noise
    self.init_joint_vel_noise = cfg.init_joint_vel_noise
    self.start_at_motion_beginning = cfg.start_at_motion_beginning
    self.rewind_prob = cfg.rewind_prob
    self.rewind_steps_range = cfg.rewind_steps_range
    if not (
      0 <= self.rewind_prob <= 1
      and 0 <= self.rewind_steps_range[0] < self.rewind_steps_range[1]
    ):
      raise ValueError("Expected a rewind probability in [0, 1] and a nonempty range")
    self.first_sample_motion = True
    tracking_body_indices_asset, self.tracking_body_names = find_bodies(
      self.asset, cfg.tracking_body_names
    )
    _, self.obs_body_names = find_bodies(
      self.asset, cfg.obs_body_names or self.tracking_body_names
    )
    tracking_joint_indices_asset, self.tracking_joint_names = find_joints(
      self.asset, cfg.tracking_joint_names
    )
    sparse_sources = cfg.sparse_body_names
    feet = env.cfg.rewards["loco/motion_quality"].params["body_names"]
    motion_body_names = list(
      dict.fromkeys((*self.tracking_body_names, *sparse_sources, *feet))
    )
    terms = env.cfg.observations["command"].terms
    self._sparse_noise = (
      terms["ref_root_pos_future_local"].params["noise_std"],
      terms["ref_root_ori_future_b"].params["noise_std"],
    )
    dataset_kwargs = dict(
      target_fps=int(1 / self._env.step_dt),
      num_envs=self.num_envs,
      body_names=motion_body_names,
      joint_names=list(self.asset.joint_names),
      robot=env.cfg.robot_name,
    )
    if cfg.rank_manifest:
      dataset = load_ranked_motion(cfg.rank_manifest, motion_cfgs, **dataset_kwargs)
    else:
      dataset = load_motion_dataset_collection(motion_cfgs, **dataset_kwargs)
    dataset.screen(self.root_body_name, dataset_kwargs["target_fps"])
    self.dataset = dataset.to(self.device)
    self.tracking_body_indices_motion = [
      self.dataset.body_names.index(name) for name in self.tracking_body_names
    ]
    self.tracking_body_indices_asset = list(tracking_body_indices_asset)
    self.obs_body_indices_tracking = torch.tensor(
      [self.tracking_body_names.index(name) for name in self.obs_body_names],
      dtype=torch.long,
      device=self.device,
    )
    self.tracking_joint_indices_motion = [
      self.dataset.joint_names.index(name) for name in self.tracking_joint_names
    ]
    self.tracking_joint_indices_asset = list(tracking_joint_indices_asset)
    self.anchor_body_idx_motion = self.dataset.body_names.index(self.anchor_body_name)
    self.anchor_body_idx_asset = self.asset.body_names.index(self.anchor_body_name)
    self.root_body_idx_motion = self.dataset.body_names.index(self.root_body_name)
    self.sparse_body_indices = torch.tensor(
      [self.dataset.body_names.index(name) for name in sparse_sources],
      dtype=torch.long,
      device=self.device,
    )
    self.asset_joint_idx_motion = [
      self.dataset.joint_names.index(joint_name)
      for joint_name in self.asset.joint_names
    ]
    self._cache_motion_indices()
    indexing = self.asset.data.indexing
    # The reference cache uses nominal inertias, before domain randomization.
    self._reset_fk = PelvisForwardKinematics(
      env.sim.mj_model,
      self.root_body_name,
      self.asset.body_names,
      self.asset.joint_names,
      self.device,
      prefix="robot/",
    )
    mass = env.sim.get_default_field("body_mass")[indexing.body_ids]
    self._mass_fraction = (mass / mass.sum())[:, None]
    self._body_ipos = env.sim.get_default_field("body_ipos")[indexing.body_ids]
    body_indices = torch.as_tensor(
      self.tracking_body_indices_asset,
      dtype=torch.long,
      device=indexing.body_ids.device,
    )
    joint_indices = torch.as_tensor(
      self.tracking_joint_indices_asset,
      dtype=torch.long,
      device=indexing.joint_q_adr.device,
    )
    self._mjlab_tracking_body_ids = torch.index_select(
      indexing.body_ids, 0, body_indices
    )
    self._mjlab_tracking_joint_q_adr = torch.index_select(
      indexing.joint_q_adr, 0, joint_indices
    )
    self._mjlab_tracking_joint_v_adr = torch.index_select(
      indexing.joint_v_adr, 0, joint_indices
    )
    self._mjlab_root_body_id = indexing.root_body_id
    self._mjlab_anchor_body_id = int(
      indexing.body_ids[self.anchor_body_idx_asset].item()
    )
    with torch.device(self.device):
      self._sparse_sequence_start = torch.ones(self.num_envs, dtype=torch.bool)
      self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long)
      self.motion_len = torch.zeros(self.num_envs, dtype=torch.long)
      self.t = torch.zeros(self.num_envs, dtype=torch.long)
      self.future_steps = torch.tensor(future_steps)
      self.diff_future_step_indices = torch.tensor(
        [future_steps.index(step) for step in diff_future_steps],
        dtype=torch.long,
      )
    self._tracking_step = -1
    self._refresh_future_buffers()

  def relocated_observation(self, pelvis, origin, positions, quats):
    return relocated_targets(pelvis, origin, positions, quats, *self._sparse_noise)

  def _cache_motion_indices(self) -> None:
    """Avoid rebuilding CPU list indices during each GPU rollout step."""
    self._tracking_body_indices_motion_device = torch.as_tensor(
      self.tracking_body_indices_motion, dtype=torch.long, device=self.device
    )
    self._tracking_joint_indices_motion_device = torch.as_tensor(
      self.tracking_joint_indices_motion, dtype=torch.long, device=self.device
    )
    self._asset_joint_idx_motion_device = torch.as_tensor(
      self.asset_joint_idx_motion, dtype=torch.long, device=self.device
    )

  def _sample_motions(
    self, env_ids: torch.Tensor, *, terminated: torch.Tensor | None = None
  ) -> None:
    terminated_t = self.t[env_ids]
    rewind_mask = torch.rand(len(env_ids), device=self.device) < self.rewind_prob
    if terminated is None:
      terminated_mask = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
    else:
      terminated_mask = terminated.to(device=self.device, dtype=torch.bool).reshape(-1)
    rewind_mask &= terminated_mask
    if self.start_at_motion_beginning:
      rewind_mask &= self.dataset.motion_ids[env_ids] >= 0
    finish_mask = terminated_t >= self.motion_len[env_ids] - 50
    rewind_mask &= ~finish_mask
    if self.first_sample_motion:
      rewind_mask.fill_(False)
    rewind_steps = torch.randint(
      *self.rewind_steps_range, (len(env_ids),), device=self.device
    )
    sampled_motion = self.dataset.sample_motion(
      env_ids,
      terminated_t=terminated_t,
      rewind_mask=rewind_mask,
      rewind_steps=rewind_steps,
    )
    self.motion_ids[env_ids] = sampled_motion.motion_id
    self.motion_len[env_ids] = sampled_motion.motion_len
    start_t = sampled_motion.start_t
    if self.start_at_motion_beginning:
      start_t = start_t.masked_fill(~rewind_mask, 0)
    self.t[env_ids] = start_t
    self.first_sample_motion = False

  def sample_init(
    self, env_ids: torch.Tensor, terminated: torch.Tensor | None = None
  ) -> None:
    self._sample_motions(env_ids, terminated=terminated)

    # +1 scores the sampled frame. The first actor-visible window starts at t.
    window = self._reference(self.t[env_ids] - 1, env_ids)
    motion_reset = window[:, self.reward_current_step_index]
    init_root_pos = motion_reset.body_pos_w[:, self.root_body_idx_motion]
    init_root_quat = normalize(motion_reset.body_quat_w[:, self.root_body_idx_motion])
    init_root_lin_vel = motion_reset.body_lin_vel_w[:, self.root_body_idx_motion]
    init_root_ang_vel = motion_reset.body_ang_vel_w[:, self.root_body_idx_motion]
    pose_rand_samples = sample_uniform(
      self.pose_range[:, 0],
      self.pose_range[:, 1],
      (len(env_ids), 6),
      device=self.device,
    )
    if not getattr(self._env, "training", True):
      pose_rand_samples.fill_(0.0)
    positions = (
      init_root_pos
      + self._env.scene.env_origins.to(self.device)[env_ids]
      + pose_rand_samples[:, 0:3]
    )
    orientations_delta = quat_from_euler_xyz(
      pose_rand_samples[:, 3], pose_rand_samples[:, 4], pose_rand_samples[:, 5]
    )
    orientations = quat_mul(init_root_quat, orientations_delta)
    vel_rand_samples = sample_uniform(
      self.velocity_range[:, 0],
      self.velocity_range[:, 1],
      (len(env_ids), 6),
      device=self.device,
    )
    if not getattr(self._env, "training", True):
      vel_rand_samples.fill_(0.0)
    init_joint_pos = motion_reset.joint_pos[:, self._asset_joint_idx_motion_device]
    velocities = self._root_link_velocity(
      init_joint_pos, init_root_quat, init_root_lin_vel, init_root_ang_vel
    )
    self.asset.write_root_link_pose_to_sim(
      torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )
    self.asset.write_root_link_velocity_to_sim(
      velocities + vel_rand_samples, env_ids=env_ids
    )
    init_joint_vel = motion_reset.joint_vel[:, self._asset_joint_idx_motion_device]
    joint_pos_noise = sample_uniform(-1, 1, init_joint_pos.shape, device=self.device)
    joint_vel_noise = sample_uniform(-1, 1, init_joint_vel.shape, device=self.device)
    init_joint_pos += joint_pos_noise * self.init_joint_pos_noise
    init_joint_vel += joint_vel_noise * self.init_joint_vel_noise
    self.asset.write_joint_state_to_sim(init_joint_pos, init_joint_vel, env_ids=env_ids)

  def _root_link_velocity(self, joints, root_quat, linear, angular):
    """Shift MuJoCo cvel from the whole subtree COM to the pelvis origin."""
    pos, quat = self._reset_fk(joints)
    centers = pos + quat_rotate(quat, self._body_ipos.expand_as(pos))
    offset = quat_rotate(root_quat, (centers * self._mass_fraction).sum(1))
    return torch.cat((linear - torch.cross(angular, offset, dim=-1), angular), dim=-1)

  def _read_current_robot_state(self):
    asset_data = self.asset.data
    sim_data = asset_data.data
    body_ids = self._mjlab_tracking_body_ids
    anchor_body_id = self._mjlab_anchor_body_id
    body_cvel = sim_data.cvel[:, body_ids]
    self.robot_body_link_pos_w = sim_data.xpos[:, body_ids]
    self.robot_body_lin_vel_w = body_cvel[..., 3:6]
    self.robot_body_link_quat_w = sim_data.xquat[:, body_ids]
    self.robot_body_ang_vel_w = body_cvel[..., 0:3]
    self.robot_joint_pos = sim_data.qpos[:, self._mjlab_tracking_joint_q_adr]
    self.robot_joint_vel = sim_data.qvel[:, self._mjlab_tracking_joint_v_adr]
    self.robot_anchor_pos_w = sim_data.xpos[:, anchor_body_id]
    self.robot_anchor_quat_w = sim_data.xquat[:, anchor_body_id]

  def _reference(self, center, env_ids=None):
    """Share the reference window between reset, rewards and observations."""
    rows = slice(None) if env_ids is None else env_ids
    ids = self.motion_ids[rows]
    motion = self.dataset.get_slice(
      ids, center, self.future_steps, cache=env_ids is None
    )
    origins = self._env.scene.env_origins[rows, None, :]
    bodies = self._tracking_body_indices_motion_device
    joints = self._tracking_joint_indices_motion_device
    fields = dict(
      obs_motion_t=center.clone(),
      future_ref_motion=motion,
      ref_body_pos_future_w=motion.body_pos_w[:, :, bodies] + origins[:, None],
      ref_body_quat_future_w=motion.body_quat_w[:, :, bodies],
      ref_joint_pos_future_=motion.joint_pos[:, :, joints],
      ref_anchor_pos_future_w=motion.body_pos_w[:, :, self.anchor_body_idx_motion]
      + origins,
      ref_anchor_quat_future_w=motion.body_quat_w[:, :, self.anchor_body_idx_motion],
    )
    for name, value in fields.items():
      if env_ids is None:
        setattr(self, name, value)
      else:
        getattr(self, name)[env_ids] = value
    return motion

  def _refresh_future_buffers(self):
    motion = self._reference(self.t)
    env_origins = self._env.scene.env_origins[:, None, :]
    body_indices = self._tracking_body_indices_motion_device
    steps = self.diff_future_step_indices
    sim = self.asset.data.data
    robot_pos = sim.xpos[:, self._mjlab_tracking_body_ids]
    robot_quat = sim.xquat[:, self._mjlab_tracking_body_ids]
    robot_cvel = sim.cvel[:, self._mjlab_tracking_body_ids]
    robot_pos_local, robot_quat_local = _body_pose_in_anchor_frame(
      sim.xpos[:, self._mjlab_anchor_body_id][:, None],
      sim.xquat[:, self._mjlab_anchor_body_id][:, None],
      robot_pos,
      robot_quat,
    )
    self.ref_root_pos_future_b, self.ref_root_ori_future_b_matrix = (
      _compiled_root_diff_obs(
        sim.xpos[:, self._mjlab_root_body_id],
        sim.xquat[:, self._mjlab_root_body_id],
        self.ref_anchor_pos_future_w,
        self.ref_anchor_quat_future_w,
      )
    )
    self.ref_body_pos_future_local = _compiled_motion_local_obs(
      self.ref_anchor_pos_future_w[:, self.obs_current_step_index],
      self.ref_anchor_quat_future_w[:, self.obs_current_step_index],
      self.ref_body_pos_future_w[:, :, self.obs_body_indices_tracking],
      self.use_twist,
    )
    self.robot_body_pos_local = robot_pos_local
    self.robot_body_quat_local = robot_quat_local
    self.diff_body_lin_vel_future = (
      motion.body_lin_vel_w[:, steps][:, :, body_indices] - robot_cvel[:, None, :, 3:6]
    )
    self.diff_body_ang_vel_future = (
      motion.body_ang_vel_w[:, steps][:, :, body_indices] - robot_cvel[:, None, :, :3]
    )

    # The window omits -1. The previous unperturbed root supplies that
    # frame, except at the beginning of an episode.
    pelvis = sim.xquat[:, self._mjlab_root_body_id]
    positions = motion.body_pos_w[:, :, self.sparse_body_indices]
    quats = motion.body_quat_w[:, :, self.sparse_body_indices]
    current = positions[:, self.obs_current_step_index, 0] + env_origins[:, 0]
    previous = getattr(self, "_previous_sparse_root", current)
    self.sparse_origin = torch.where(
      self._sparse_sequence_start[:, None], current, previous
    )
    self._previous_sparse_root = current
    self._sparse_sequence_start.fill_(False)
    self.sparse_target_pos, self.sparse_target_quat = self.relocated_observation(
      pelvis, self.sparse_origin, positions + env_origins[:, None], quats
    )

  def prepare_tracking_state(self):
    step = self._env.common_step_counter
    if self._tracking_step != step:
      self.refresh_tracking_state()
      self._tracking_step = step

  def refresh_tracking_state(self):
    """Prepare the next-reference-frame errors shared by rewards and terminations."""
    self._read_current_robot_state()
    time_index = self.reward_current_step_index
    self.ref_body_pos_w = self.ref_body_pos_future_w[:, time_index]
    motion = self.future_ref_motion
    bodies = self._tracking_body_indices_motion_device
    self.ref_body_lin_vel_w = motion.body_lin_vel_w[:, time_index, bodies]
    self.ref_body_quat_w = self.ref_body_quat_future_w[:, time_index]
    self.ref_body_ang_vel_w = motion.body_ang_vel_w[:, time_index, bodies]
    self.ref_joint_pos = self.ref_joint_pos_future_[:, time_index]
    self.ref_joint_pos_asset = motion.joint_pos[
      :, time_index, self._asset_joint_idx_motion_device
    ]
    self.ref_joint_vel = motion.joint_vel[
      :, time_index, self._tracking_joint_indices_motion_device
    ]
    self.ref_anchor_pos_w = self.ref_anchor_pos_future_w[:, time_index]
    self.ref_anchor_quat_w = self.ref_anchor_quat_future_w[:, time_index]
    (
      self.ref_body_pos_local,
      self.ref_body_quat_local,
      robot_body_pos_local,
      robot_body_quat_local,
    ) = _compiled_current_tracking_state(
      self.ref_anchor_pos_w,
      self.ref_anchor_quat_w,
      self.robot_anchor_pos_w,
      self.robot_anchor_quat_w,
      self.ref_body_pos_w,
      self.ref_body_quat_w,
      self.robot_body_link_pos_w,
      self.robot_body_link_quat_w,
    )
    (
      self.body_pos_error_local,
      self.body_ori_error,
      self.body_ori_error_local,
      self.body_lin_vel_error,
      self.body_ang_vel_error,
      self.joint_pos_error,
      self.joint_vel_error,
    ) = _compiled_tracking_errors(
      self.ref_body_quat_w,
      self.ref_body_lin_vel_w,
      self.ref_body_ang_vel_w,
      self.ref_body_pos_local,
      self.ref_body_quat_local,
      self.robot_body_link_quat_w,
      self.robot_body_lin_vel_w,
      self.robot_body_ang_vel_w,
      robot_body_pos_local,
      robot_body_quat_local,
      self.ref_joint_pos,
      self.ref_joint_vel,
      self.robot_joint_pos,
      self.robot_joint_vel,
    )

  @property
  def command(self):
    return self.ref_joint_pos_future_

  def reset(self, env_ids):
    if len(env_ids):
      # mjlab retains termination flags until the next step. Only use flags
      # for environments that are still waiting for their post-step reset.
      ended = self._env._manual_reset_pending[env_ids]
      terminated = ended & self._env.termination_manager.terminated[env_ids]
      self.sample_init(env_ids, terminated=terminated)
      self._tracking_step = -1
    return {}

  def compute(self, dt, env_ids=None):
    self._update_command(env_ids)

  def _resample_command(self, env_ids):
    self.sample_init(env_ids)

  def _update_metrics(self):
    pass

  def _update_command(self, env_ids):
    from .observations import update_policy_history

    if env_ids is None:
      return
    update_policy_history(self._env, env_ids)
    self._sparse_sequence_start[env_ids] = True
    self.sparse_origin[env_ids] = self.ref_anchor_pos_future_w[
      env_ids, self.obs_current_step_index
    ]


def advance_reference(env, env_ids):
  """Read the last mj_step kinematics before the native post-step forward()."""
  from .observations import update_policy_history

  command = env.command_manager.get_term("motion")
  update_policy_history(env, env_ids)
  command._refresh_future_buffers()
  command.t += 1


@dataclass(kw_only=True)
class WbcMotionCommandCfg(CommandTermCfg):
  resampling_time_range: tuple[float, float] = (1000000000.0, 1000000000.0)
  motion: MotionMixtureCfg = field(default_factory=MotionMixtureCfg)
  rank_manifest: str | None = None
  tracking_body_names: tuple[str, ...] = ()
  sparse_body_names: tuple[str, ...] = ()
  tracking_joint_names: tuple[str, ...] = ()
  obs_body_names: tuple[str, ...] = ()
  root_body_name: str = ""
  anchor_body_name: str = ""
  future_steps: tuple[int, ...] = (-8, -4, -2, 0, 1, 2, 3, 4)
  diff_future_steps: tuple[int, ...] = (0, 1)
  pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  init_joint_pos_noise: float = 0.1
  init_joint_vel_noise: float = 0.1
  start_at_motion_beginning: bool = False
  rewind_prob: float = 0.8
  rewind_steps_range: tuple[int, int] = (25, 125)

  def build(self, env):
    return RobotTracking(self, env)
