from copy import deepcopy
from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, push_by_setting_velocity
from mjlab.managers import (
  EventTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from src.tasks.wbc.mdp import events, observations, rewards, terminations
from src.tasks.wbc.mdp.actions import WbcJointPositionActionCfg
from src.tasks.wbc.mdp.commands import WbcMotionCommandCfg, advance_reference
from src.tasks.wbc.mdp.motion_quality import FadingAirTime, MotionQuality
from src.tasks.wbc.mdp.pelvis_xy import PelvisXYTimeout
from src.tasks.wbc.mdp.rewards import WbcRewardManager
from src.tasks.wbc.utils.rollout_compile import compile_rollout_function


@dataclass(kw_only=True)
class WbcEnvCfg(ManagerBasedRlEnvCfg):
  """Native manager config with WBC's grouped critic and rollout settings."""

  reward_groups: tuple[str, ...] = ("tracking", "loco")
  nan_guard: str = "sanitize"
  rollout_compile: tuple[str, ...] = ("nan_guard",)
  name: str = ""
  robot_name: str = ""
  total_iters: int = 4_000
  quality_rollout_steps: int = 32

  def __post_init__(self):
    if self.quality_rollout_steps < 1:
      raise ValueError("quality_rollout_steps must be positive.")
    if type(self.decimation) is not int or self.decimation <= 0:
      raise ValueError("decimation must be a positive integer.")


def make_wbc_env(
  cfg: WbcEnvCfg, device: str, render_mode: str | None = None
) -> ManagerBasedRlEnv:
  """Use native stepping/reset, leaving nonfinite rewards visible to the wrapper."""
  cfg.__post_init__()
  if cfg.auto_reset:
    raise ValueError("WBC requires manual resets (auto_reset=False).")
  cfg = deepcopy(cfg)
  env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)
  env.reward_manager = WbcRewardManager(env.cfg.rewards, env, scale_by_dt=False)
  env.setup_manager_visualizers()
  if torch.device(env.device).type == "cuda":
    if "observations" in cfg.rollout_compile:
      compute_group = env.observation_manager.compute_group
      # A separate graph cache per group keeps sparse and dense terms from
      # exhausting the same specialization budget on rollout and reset.
      compiled = {
        name: compile_rollout_function(compute_group)
        for name in cfg.observations
        # Inductor can reorder independent command noise draws, even with
        # fallback_random. Compile the rotation after sampling instead.
        if name != "command"
      }

      def dispatch(group_name, update_history=False, env_ids=None):
        return compiled.get(group_name, compute_group)(
          group_name, update_history, env_ids
        )

      env.observation_manager.compute_group = dispatch
    if "rewards" in cfg.rollout_compile:
      env.reward_manager.compute_terms = compile_rollout_function(
        env.reward_manager.compute_terms
      )
  return env


def make_wbc_env_cfg() -> WbcEnvCfg:
  """Create independent base terms; robot configuration supplies selectors."""
  observations_cfg = {
    "priv": ObservationGroupCfg(
      terms={
        "ref_root_pos_future_b": ObservationTermCfg(
          func=observations.ref_root_pos_future_b, params={}
        ),
        "ref_root_ori_future_b": ObservationTermCfg(
          func=observations.ref_root_ori_future_b, params={}
        ),
        "body_spatial_error_local": ObservationTermCfg(
          func=observations.body_spatial_error_local,
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[]),
            "future_steps": [0, 1],
          },
        ),
        "diff_body_lin_vel_future": ObservationTermCfg(
          func=observations.diff_body_lin_vel_future,
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[]),
            "future_steps": [0, 1],
          },
        ),
        "diff_body_ang_vel_future": ObservationTermCfg(
          func=observations.diff_body_ang_vel_future,
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[]),
            "future_steps": [0, 1],
          },
        ),
        "applied_action": ObservationTermCfg(
          func=observations.applied_action, params={}
        ),
        "applied_torque": ObservationTermCfg(
          func=observations.applied_torque, params={}
        ),
      }
    ),
    "command": ObservationGroupCfg(
      terms={
        "ref_root_pos_future_local": ObservationTermCfg(
          func=observations.ref_body_pos_future_local,
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=""),
            "future_steps": [-8, -4, -2, 0, 1, 2, 3, 4],
            "noise_std": 0.005,
          },
        ),
        "ref_root_ori_future_b": ObservationTermCfg(
          func=observations.ref_root_ori_future_b,
          params={"future_steps": [-8, -4, -2, 0, 1, 2, 3, 4], "noise_std": 0.05},
        ),
        "ref_joint_pos_future": ObservationTermCfg(
          func=observations.ref_joint_pos_future,
          params={"future_steps": [-8, -4, -2, 0, 1, 2, 3, 4], "noise_std": 0.0},
        ),
      }
    ),
    "policy": ObservationGroupCfg(
      terms={
        "root_ang_vel_history": ObservationTermCfg(
          func=observations.root_ang_vel_history,
          params={"history_steps": [0, 1, 2, 3, 4, 8, 16], "noise_std": 0.2},
        ),
        "projected_gravity_history": ObservationTermCfg(
          func=observations.projected_gravity_history,
          params={
            "history_steps": [0, 1, 2, 3, 4, 8, 16],
            "noise_std": 0.01,
          },
        ),
        "joint_pos_history": ObservationTermCfg(
          func=observations.joint_pos_history,
          params={"history_steps": [0, 1, 2, 3, 4, 8, 16], "noise_std": 0.02},
        ),
        "joint_vel_history": ObservationTermCfg(
          func=observations.joint_vel_history,
          params={"history_steps": [0, 1, 2, 3, 4, 8, 16], "noise_std": 0.5},
        ),
        "prev_actions": ObservationTermCfg(
          func=observations.prev_actions, params={"steps": 3}
        ),
      }
    ),
  }
  rewards_cfg = {
    "tracking/root_pos": RewardTermCfg(
      func=rewards.windowed_root_displacement_exp,
      weight=0.5,
      params={"body_names": [], "history_steps": [200], "sigma": 0.3},
    ),
    "tracking/root_ori": RewardTermCfg(
      func=rewards.body_ori_exp,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 0.4},
    ),
    "tracking/root_linvel": RewardTermCfg(
      func=rewards.body_lin_vel_exp,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 1.0},
    ),
    "tracking/root_angvel": RewardTermCfg(
      func=rewards.body_ang_vel_exp,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 2.5},
    ),
    "tracking/body_pos": RewardTermCfg(
      func=rewards.body_pos_local_exp,
      weight=1.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 0.3},
    ),
    "tracking/body_ori": RewardTermCfg(
      func=rewards.body_ori_local_exp,
      weight=1.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 0.4},
    ),
    "tracking/body_linvel": RewardTermCfg(
      func=rewards.body_lin_vel_exp,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 1.0},
    ),
    "tracking/body_angvel": RewardTermCfg(
      func=rewards.body_ang_vel_exp,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 2.5},
    ),
    "tracking/joint_pos": RewardTermCfg(
      func=rewards.joint_pos_tracking_product,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=[]), "sigma": 0.25},
    ),
    "tracking/joint_vel": RewardTermCfg(
      func=rewards.joint_vel_tracking_product,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=[]), "sigma": 2.5},
    ),
    "loco/action_rate_l2": RewardTermCfg(
      # 0.5 rad^-2 preserves the former 0.1 cost near the G1 scale of 0.44.
      func=rewards.action_rate_l2,
      weight=0.5,
      params={},
    ),
    "loco/action_accel_l2": RewardTermCfg(
      func=rewards.action_accel_l2, weight=0.1, params={}
    ),
    "loco/joint_vel_l2": RewardTermCfg(
      func=rewards.joint_vel_l2,
      weight=0.0001,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "loco/joint_pos_limits": RewardTermCfg(
      func=rewards.joint_pos_limits,
      weight=10.0,
      params={
        "soft_factor": 0.9,
        "max_soft_factor": 0.98,
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "loco/self_collisions": RewardTermCfg(
      func=rewards.self_collisions,
      weight=-1.0,
      params={"sensor_name": "self_collision", "force_threshold": 1.0},
    ),
    "loco/motion_quality": RewardTermCfg(
      func=MotionQuality,
      weight=1.0,
      params={
        "ankle_acc_weight": 1e-6,
        "clearance_weight": 3.0,
        "clearance_cap": 0.02,
        "clearance_scale": 0.05,
        "body_names": (),
        "joint_names": (),
      },
    ),
    "loco/feet_air_time": RewardTermCfg(
      func=FadingAirTime,
      weight=4.0,
      params={
        "body_names": [],
        "body2_names": [],
        "thres": 0.8,
        "height_range": [0.05, 0.15],
        "time_factor_range": [0.2, 1.0],
      },
    ),
    "loco/survival": RewardTermCfg(func=rewards.survival, weight=4.0, params={}),
    "tracking/arm_keypoint_pos": RewardTermCfg(
      func=rewards.body_pos_local_exp,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 0.05},
    ),
    "tracking/arm_keypoint_ori": RewardTermCfg(
      func=rewards.body_ori_local_exp,
      weight=0.5,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=[]), "sigma": 0.1},
    ),
  }
  terminations_cfg = {
    "motion_timeout": TerminationTermCfg(
      func=terminations.motion_timeout, time_out=True
    ),
    "pelvis_failure": TerminationTermCfg(func=terminations.pelvis_failure),
    "pelvis_xy_timeout": TerminationTermCfg(func=PelvisXYTimeout, time_out=True),
  }
  events_cfg = {
    "random_joint_offset": EventTermCfg(
      func=events.random_joint_offset, params={".*": [-0.01, 0.01]}, mode="reset"
    ),
    "perturb_root_vel": EventTermCfg(
      func=push_by_setting_velocity,
      mode="interval",
      interval_range_s=(4.0, 6.0),
      params={
        "velocity_range": {
          "x": (-0.2, 0.2),
          "y": (-0.2, 0.2),
          "z": (-0.1, 0.1),
          "roll": (-0.2, 0.2),
          "pitch": (-0.2, 0.2),
          "yaw": (-0.4, 0.4),
        },
      },
    ),
    "contact_friction": EventTermCfg(
      func=dr.geom_friction,
      params={"ranges": (0.3, 1.6), "shared_random": True},
      mode="startup",
    ),
    "contact_solref": EventTermCfg(
      func=events.randomize_geom_solref,
      params={
        "time_constant_range": (0.015, 0.03),
        "damping_ratio_range": (0.5, 2.0),
      },
      mode="startup",
    ),
    "perturb_body_mass": EventTermCfg(
      func=events.perturb_body_mass, params={}, mode="startup"
    ),
    "perturb_body_com": EventTermCfg(
      func=dr.body_com_offset, params={}, mode="startup"
    ),
    "pd_gains": EventTermCfg(
      func=events.randomize_pd_gains,
      params={},
      mode="reset",
    ),
    "joint_friction": EventTermCfg(
      func=dr.joint_friction,
      params={"ranges": (0.05, 0.25), "operation": "abs"},
      mode="reset",
    ),
    "actuator_armature": EventTermCfg(
      func=dr.joint_armature,
      params={
        "ranges": (0.75, 1.25),
        "distribution": "log_uniform",
        "operation": "scale",
      },
      mode="startup",
    ),
    "advance_reference": EventTermCfg(func=advance_reference, mode="step"),
  }
  return WbcEnvCfg(
    scene=SceneCfg(
      num_envs=4096, env_spacing=2.5, terrain=TerrainEntityCfg(terrain_type="plane")
    ),
    sim=SimulationCfg(
      nconmax=200,
      njmax=500,
      contact_sensor_maxmatch=80,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    commands={
      "motion": WbcMotionCommandCfg(
        pose_range={
          "x": (-0.05, 0.05),
          "y": (-0.05, 0.05),
          "z": (-0.01, 0.01),
          "roll": (-0.1, 0.1),
          "pitch": (-0.1, 0.1),
          "yaw": (-0.1, 0.1),
        },
        velocity_range={
          "x": (-0.2, 0.2),
          "y": (-0.2, 0.2),
          "z": (-0.2, 0.2),
          "roll": (-0.5, 0.5),
          "pitch": (-0.5, 0.5),
          "yaw": (-0.5, 0.5),
        },
      )
    },
    actions={"action": WbcJointPositionActionCfg()},
    observations=observations_cfg,
    rewards=rewards_cfg,
    terminations=terminations_cfg,
    events=events_cfg,
    decimation=4,
    episode_length_s=20.0,
    auto_reset=False,
    scale_rewards_by_dt=True,
  )
