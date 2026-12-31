# Configuration and Policy

## 1. Configuration File

Both programs read `config/g1_23dof_p01.yaml` and stop at start-up on an unknown, missing or inconsistent entry. The file is generated from an export of the training environment: make a copy instead of editing it, and pass the copy to **both** programs with `--config`. If only the policy file differs, the controller alone is enough.

| Entry | Meaning |
|---|---|
| `policy.onnx` | policy file; a relative path starts at the folder of the configuration file |
| `policy.input`, `policy.output`, `policy.obs`, `policy.act` | tensor names and sizes |
| `policy.order` | joint names in the order of the network, per agent |
| `policy.history`, `policy.phase_period_s`, `policy.action_scale` | 5 previous frames, 1 s, 0.5 |
| `policy.command` | allowed velocity ranges: vx 0…1.5 m/s, vy 0, wz −1…1 rad/s |
| `joints[].slot` | motor slot in `LowCmd` / `LowState` |
| `joints[].q_default` | default pose: FixStand target and zero of observation and action |
| `joints[].kp`, `kd` | gains in FixStand and RL |
| `joints[].effort`, `armature` | torque limit and rotor inertia; must equal the MJCF model |
| `timing` | `physics_dt` and `ctrl_dt` 0.002 s, `decimation` 5, `policy_dt` 0.01 s, `state_timeout` 0.02 s |
| `fsm` | Passive damping `kd` 3, FixStand duration 3 s, exit damping 2 s |

`g1_ctrl` checks tensor names and sizes against the ONNX file. `g1_sim` checks the model's time step and, by joint name, its joints, motors, sensors, torque limits and armature. Gains, default pose, joint order and observation content cannot be checked this way: they must come from the training of the policy.

## 2. Joint Table


Values of `config/g1_23dof_p01.yaml`, rounded here; the file holds the unrounded training values. *Slot* is the index in `LowState` / `LowCmd`, *policy* the position in the network's arm or leg part (the output holds the 11 arm values, then the 12 leg values).

| Joint | Slot | Policy | Default [rad] | Kp | Kd | Torque limit [N·m] | Armature [kg·m²] |
|---|---|---|---|---|---|---|---|
| `left_hip_pitch_joint` | 0 | leg 0 | -0.0873 | 99.10 | 6.309 | 139 | 0.02510 |
| `left_hip_roll_joint` | 1 | leg 2 | 0.0000 | 99.10 | 6.309 | 139 | 0.02510 |
| `left_hip_yaw_joint` | 2 | leg 4 | 0.0000 | 40.18 | 2.558 | 88 | 0.01018 |
| `left_knee_joint` | 3 | leg 6 | 0.3491 | 99.10 | 6.309 | 139 | 0.02510 |
| `left_ankle_pitch_joint` | 4 | leg 8 | -0.2618 | 28.50 | 1.814 | 35 | 0.00722 |
| `left_ankle_roll_joint` | 5 | leg 10 | 0.0000 | 28.50 | 1.814 | 35 | 0.00722 |
| `right_hip_pitch_joint` | 6 | leg 1 | -0.0873 | 99.10 | 6.309 | 139 | 0.02510 |
| `right_hip_roll_joint` | 7 | leg 3 | 0.0000 | 99.10 | 6.309 | 139 | 0.02510 |
| `right_hip_yaw_joint` | 8 | leg 5 | 0.0000 | 40.18 | 2.558 | 88 | 0.01018 |
| `right_knee_joint` | 9 | leg 7 | 0.3491 | 99.10 | 6.309 | 139 | 0.02510 |
| `right_ankle_pitch_joint` | 10 | leg 9 | -0.2618 | 28.50 | 1.814 | 35 | 0.00722 |
| `right_ankle_roll_joint` | 11 | leg 11 | 0.0000 | 28.50 | 1.814 | 35 | 0.00722 |
| `waist_yaw_joint` | 12 | arm 0 | 0.0000 | 40.18 | 2.558 | 88 | 0.01018 |
| `left_shoulder_pitch_joint` | 15 | arm 1 | 0.0000 | 14.25 | 0.907 | 25 | 0.00361 |
| `left_shoulder_roll_joint` | 16 | arm 3 | 0.2182 | 14.25 | 0.907 | 25 | 0.00361 |
| `left_shoulder_yaw_joint` | 17 | arm 5 | 0.0000 | 14.25 | 0.907 | 25 | 0.00361 |
| `left_elbow_joint` | 18 | arm 7 | 1.3090 | 14.25 | 0.907 | 25 | 0.00361 |
| `left_wrist_roll_joint` | 19 | arm 9 | 0.0000 | 14.25 | 0.907 | 25 | 0.00361 |
| `right_shoulder_pitch_joint` | 22 | arm 2 | 0.0000 | 14.25 | 0.907 | 25 | 0.00361 |
| `right_shoulder_roll_joint` | 23 | arm 4 | -0.2182 | 14.25 | 0.907 | 25 | 0.00361 |
| `right_shoulder_yaw_joint` | 24 | arm 6 | 0.0000 | 14.25 | 0.907 | 25 | 0.00361 |
| `right_elbow_joint` | 25 | arm 8 | 1.3090 | 14.25 | 0.907 | 25 | 0.00361 |
| `right_wrist_roll_joint` | 26 | arm 10 | 0.0000 | 14.25 | 0.907 | 25 | 0.00361 |

Slots 13, 14, 20, 21, 27 and 28 (waist roll and pitch, wrist pitch and yaw) have no motor on this robot; they are sent with mode 0 and zeros. The joint ↔ slot assignment follows the motor order of `g1_23dof.xml` in unitree_mujoco.

## 3. Policy File

| Tensor | Name | Shape | Type |
|---|---|---|---|
| Input | `observations` | `[1, 546]` (batch 1 or dynamic) | float32 |
| Output | `actions` | `[1, 23]` | float32 |

`g1_ctrl` refuses to start unless the file has exactly this one input and one output, with the names and sizes of the configuration. It then runs the network once. The file itself is not compared with the training: which policy is loaded is the user's responsibility.

## 4. Observation and Action

The network contains two agents with one shared actor: *arm* (11 joints: waist yaw and arms) and *leg* (12 joints). Per agent, one frame is

1. base angular velocity (3)
2. projected gravity (3)
3. velocity command vx, vy, wz (3)
4. gait phase: sin 2πφ, cos 2πφ (2); both 0 with a stop command (vx = vy = wz = 0)
5. joint position offset `q − q_default`
6. joint velocity
7. previous raw action

| | Joints | Frame | Frames | Input |
|---|---|---|---|---|
| arm | 11 | 44 | 6 | 264 |
| leg | 12 | 47 | 6 | 282 |

- The input of an agent is the current frame followed by the 5 previous frames, oldest first. The arm part comes before the leg part.
- The phase φ has a period of 1 s and counts policy steps. It is held at 0 during a stop command, so the first step with a command again is at φ = 0.
- History, phase and previous action are zero at every entry to RL.
- The output holds the 11 arm values, then the 12 leg values, in the joint order of `policy.order`.

```text
q_target = q_default + action_scale * action
```

There is no action clipping and no target clamp, as in training; joint and torque limits act in the model. The code is in `ctrl/policy/obs_builder.cpp` and `action_to_target` in `ctrl/controller.cpp`.

## 5. Use Another Policy

### A. Same training environment, new checkpoint

For a policy trained with the same observation, action, joint order, gains and default pose. Equal tensor sizes alone are not enough. Only the file changes:

```bash
cp config/g1_23dof_p01.yaml config/my_policy.yaml
# in config/my_policy.yaml: set policy.onnx
./build/g1_ctrl --config config/my_policy.yaml
```

### B. Same observation structure, different values

Gains, default pose, limits, joint order, action scale, history length, phase period or command ranges. Do not type them by hand:

1. Export the values from the training environment in the layout of `config/source/o2_E008_spec.json` and store the file in `config/source/`.
2. In `tools/config/gen_config.py` point `SPEC` to it and `OUT` to a new YAML file in `config/`, and run it. It writes `policy.onnx` as `../policies/<file name>`; put the policy into `policies/`.
3. Only if default pose, effort, armature or a hinge range changed: in `tools/mjcf/gen_mjcf.py` point `SPEC` to the same export and `OUT_ROBOT`, `OUT_SCENE` to a new directory next to `sim/model/`, keeping the file names, and run it. Hinge ranges come from the URDF: for a changed range also point `URDF` to the updated file.
4. Start both programs with `--config <new yaml>`, and `g1_sim` also with `--scene <new scene>` if step 3 was needed.
5. Extend `tests/python/test_dep002.py`, which compares the model with the export.

Without new paths the generators overwrite the current files. Velocity limits and soft joint limits are recorded in the YAML but not enforced.

### C. Another policy structure

| Change | Edit |
|---|---|
| observation terms, their order, agents | `ctrl/policy/obs_builder.{h,cpp}`; size formula `frame()` and the `arm` / `leg` sections in `common/config.cpp`, `PolicySpec` in `common/config.h` |
| action meaning (e.g. residual, clipping) | `action_to_target` in `ctrl/controller.cpp` |
| several inputs or outputs, recurrent state | `ctrl/policy/ort_runner.cpp`, `ctrl/policy/onnx_policy.h` |
| further command inputs | `ctrl/command.h`, `VelocityCommand` in `ctrl/policy/policy.h` |
| rates | fixed values in `common/config.cpp`; loop and log intervals in `sim/main.cpp`, `ctrl/controller.cpp` |
| another robot | joint table in `common/config.cpp`, MJCF, `kJoints` and `kUnusedSlots` in `common/types.h`, message fields in `common/state_io.cpp`, model checks in `sim/physics.cpp` |

For B and C, also adapt the observation checks in `tests/cpp/test_policy.cpp` and `tools/replay_log.py`, then run the [Sim2Sim validation](validation.md#3-sim2sim-validation): a policy that merely walks does not prove a correct observation.

## 6. Robot Version and Policy

The values are those of Unitree's model `g1_23dof_mode_10` (newer hip-pitch motors), and `g1_sim` reports `mode_machine` 10. The policy `walk_policy.onnx` with sha256 `208d2c8c…` (the one the onboard controller OKsusu1411/G1 deploys) belongs to them. It replaces `agent_92000.onnx` (sha256 `753b334b…`, same values), which was trained without the stop-command phase mask of the current controller and falls with it in the Sim2Sim validation.

The tag `v0.1.0-sim2sim` holds the values of the previous hip-pitch motors (hip pitch Kp 40.18 instead of 99.10, torque limit 88 instead of 139 N·m) together with their own policy, which has the same file name (sha256 `bacdafe4…`). Use each policy only with its own version of the repository.
