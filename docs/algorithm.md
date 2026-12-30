# Algorithms and environments

**English** · [简体中文](zh-CN/algorithm.md) · [Training tasks](../README.md#training-tasks)

## Robot configurations

| Robot | PPO | SuperMimic |
| --- | --- | --- |
| G1 | [wbc/config/g1](../src/tasks/wbc/config/g1/) | [wbc_supermimic/config/g1](../src/tasks/wbc_supermimic/config/g1/) |
| R1 | [wbc/config/r1](../src/tasks/wbc/config/r1/) | [wbc_supermimic/config/r1](../src/tasks/wbc_supermimic/config/r1/) |
| H2 | [wbc/config/h2](../src/tasks/wbc/config/h2/) | [wbc_supermimic/config/h2](../src/tasks/wbc_supermimic/config/h2/) |
| RP1 | [wbc/config/rp1](../src/tasks/wbc/config/rp1/) | [wbc_supermimic/config/rp1](../src/tasks/wbc_supermimic/config/rp1/) |

Each robot has an `env_cfgs.py` for environment settings and an `rl_cfg.py` for runner settings. The robot's WBC configuration starts from the [shared environment](../src/tasks/wbc/config/common.py). SuperMimic uses the same robot configuration and [adds world model targets](../src/tasks/wbc_supermimic/config/common.py). Both Dense and Sparse use these files.

For example, edit [H2's WBC environment](../src/tasks/wbc/config/h2/env_cfgs.py) to change H2 rewards for both algorithms. Apply SuperMimic-only overrides in [its H2 environment](../src/tasks/wbc_supermimic/config/h2/env_cfgs.py) after `with_supermimic`.

On a fresh run, both algorithms use [H2's exploration scale](../src/tasks/wbc/config/h2/rl_cfg.py) to halve the initial action standard deviation for hip and knee joints. Set `--agent.hip-knee-std-scale 1.0` to use the same initial value for all joints. Resuming restores the checkpoint's learned standard deviations.

For RP1, PPO and SuperMimic share an [initial action standard deviation of 0.5](../src/tasks/wbc/config/rp1/rl_cfg.py) across all 28 joints in dense and sparse tasks. Each joint then learns its own standard deviation. This reduces early target oscillations at the ankles and arms while preserving PartyMimic's PD gains and action scales. Resuming a run restores its learned values.

In a single-seed SuperMimic dense run on Take102 with 4,096 environments, the EMA policy first completed the clip at iteration 1,000 with this setting and 2,750 with an initial standard deviation of 1.0. We evaluated every 250 iterations through iteration 4,000. The comparison covers this clip and training recipe only.

## Policy inputs

Every 20 ms the actor outputs one target angle offset per controlled joint. Reference frames use offsets `[-8, -4, -2, 0, 1, 2, 3, 4]` from the current frame. Out-of-range indices repeat the closest endpoint.

| Robot | Proprioceptive history | Dense reference | Sparse reference | Wrist and ankle feedback | Actor input Dense / Sparse |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 535 | 304 | 360 | 288 | 1127 / 1183 |
| R1 | 450 | 264 | 360 | 288 | 1002 / 1098 |
| H2 | 535 | 304 | 360 | 288 | 1127 / 1183 |
| RP1 | 518 | 296 | 360 | 288 | 1102 / 1166 |

Dense references contain the pelvis pose and all joint angles. Sparse references contain the poses of the pelvis, wrists, and ankles. Both critics receive the full reference motion. For critic torque observations, check joint order with MuJoCo's `actuator_trnid`. The deployed actor needs no torque input.

## Rewards and termination

The reference frame and termination checks use the pelvis. The `tracking/root_*` rewards track the torso. These links are `pelvis` and `torso_link` on Unitree models and `base_link` and `waist_yaw_link` on RP1.

The [environment](../src/tasks/wbc/wbc_env_cfg.py) computes separate tracking and motion quality rewards. Early in training, penalties for ankle acceleration and foot clearance increase as the foot air-time reward decreases.

The anti-scuff penalty uses the lowest point of each foot’s collision geometry. It penalizes only the shortfall below the reference clearance, capped at 2 cm. The default weight is 3.0 on the mean squared shortfall normalized by 5 cm.

An episode fails if pelvis height error exceeds 0.25 m or the error in the Z component of the pelvis up axis exceeds 0.8. An episode times out when the clip ends or horizontal pelvis error stays at or above 0.37 m for 27 consecutive steps. Training can start mid-clip. Use [closed-loop evaluation](evaluation.md) to measure full-clip completion.

## Policy updates

- [PPO](../src/tasks/wbc/rl/algorithms/ppo.py) collects 32 steps per iteration and computes generalized advantage estimates by reward group. At each epoch boundary it stops the current update early if the 90th percentile of minibatch KL divergences exceeds twice the target.
- [SuperMimic](../src/tasks/wbc_supermimic/rl/algorithms/supermimic.py) collects one step per iteration. The world model learns to predict motion, contacts, and ankle accelerations from replay windows. After warmup, the actor rolls out 32 imagined steps from replay states and learns through [tracking rewards](../src/tasks/wbc_supermimic/mdp/imagined_rewards.py) computed with differentiable forward kinematics.
