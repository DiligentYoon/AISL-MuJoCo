# Configuration and policy replacement

- [Configuration file](#configuration-file) · [Joint table](#joint-table) · [Robot version and policy](#robot-version-and-policy) · [How the policy file is checked](#how-the-policy-file-is-checked)
- [Use another policy](#use-another-policy): [A new checkpoint](#a-same-environment-new-checkpoint) · [B other values](#b-same-observation-structure-different-values) · [C another structure](#c-another-policy-structure)

*P01* is the project's name for the training task: nominal velocity tracking. Which policy file belongs to which robot version: [below](#robot-version-and-policy).

## Configuration file

Everything is in `config/g1_23dof_p01.yaml`; unknown, missing or inconsistent entries stop both programs at start-up. The file is generated from an export of the training environment, so make a copy instead of editing it. `g1_ctrl` checks hash, tensor names and sizes against the ONNX file. `g1_sim` checks the model's time step and, by joint name, its joints, motors, sensors, torque limits and armature. These checks do not prove that a configuration fits a policy: gains, default pose, joint order of the policy and observation content cannot be checked this way. Pass the copy to **both** programs with `--config`; if only the policy file differs, the controller alone is enough.

| Entry | Meaning | Also compiled in? |
|---|---|---|
| `policy.onnx`, `policy.sha256` | policy file and its hash; a different file is refused | |
| `policy.input`, `policy.output`, `policy.obs`, `policy.act` | tensor names and sizes (float32, `[batch, n]`) | |
| `policy.order` | joint names in the order of the network, per agent | |
| `policy.history`, `policy.phase_period_s`, `policy.action_scale` | 5 frames, 1 s, 0.5 | frame layout: `obs_builder.cpp` |
| `policy.command` | allowed velocity ranges | |
| `joints[].slot` | motor slot in `LowCmd`/`LowState` | yes, name ↔ slot table in `config.cpp` |
| `joints[].q_default` | default pose: FixStand target and zero of observation and action | also in the MJCF keyframe |
| `joints[].kp, kd` | gains in FixStand and RL | |
| `joints[].effort, armature` | torque limit and rotor inertia | must equal the MJCF, checked |
| `timing` | `physics_dt` and `ctrl_dt` 0.002 s, `decimation` 5, `policy_dt` 0.01 s, timeouts | rates yes |
| `fsm` | Passive damping, FixStand duration, tilt limit, exit damping | |

## Joint table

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

Slots 13, 14, 20, 21, 27 and 28 (waist roll and pitch, wrist pitch and yaw) have no motor on this robot; they are sent with mode 0 and zeros. The joint ↔ slot assignment follows the motor order of `g1_23dof.xml` in unitree_mujoco. It is confirmed in simulation only.

## Robot version and policy

| | `v0.1.0-sim2sim` | now |
|---|---|---|
| Training environment | AISL-RL `19f6cf2` | AISL-RL `e0d07e1` |
| Export in `config/source/` | `o2_E006_spec.json` | `o2_E008_spec.json` |
| `mode_machine` in the messages | 4 | 10 |
| Hip pitch, left and right: Kp, Kd | 40.18, 2.558 | 99.10, 6.309 |
| … torque limit [N·m], armature [kg·m²] | 88, 0.01018 | 139, 0.02510 |
| … velocity limit [rad/s], recorded only | 32 | 20 |
| Policy trained with these values | `agent_92000.onnx`, sha256 `bacdafe4…` | `agent_92000.onnx`, sha256 `753b334b…` |

Everything else is identical: the URDF, the other 21 joints, bodies, default pose, joint order, observation, action scale and rates. **Both policies have the same file name** (it is the number of training steps); only the hash tells them apart, and each version of the configuration accepts only its own. To use the earlier policy, check out the tag `v0.1.0-sim2sim`: with the current robot values it would load after a change of the hash, but such a run validates neither the robot model nor the policy.

The new values are those of Unitree's model `g1_23dof_mode_10`. In Unitree's model table such a robot reports `mode_machine` 10, and `mode_machine` 4 stands for the previous hip-pitch motor. Both programs here send 10 and reject every other value. The number identifies the robot; neither the physics nor the policy uses it.

## How the policy file is checked

`g1_ctrl` refuses to start unless

- the sha256 of the file equals `policy.sha256`,
- there is one input and one output, both `float32` with a batch size of 1 or dynamic, and their names and sizes match `policy.input`, `policy.output`, `policy.obs` and `policy.act`.

`checkpoint_sha256` and `robot.name` are only information.

A relative `policy.onnx` starts at the folder of the **configuration file**, not at the working directory. An absolute path is used as it is.

## Use another policy

### A. Same environment, new checkpoint

For a policy trained with the same observation, action meaning, joint order, gains and default pose. Equal tensor sizes alone are not enough. Only the file changes:

```bash
cp config/g1_23dof_p01.yaml config/my_policy.yaml
sha256sum /path/to/new_policy.onnx
# edit in config/my_policy.yaml: policy.onnx, policy.sha256 (and checkpoint_sha256, informative)
./build/g1_ctrl --mode sim --entry rl --config config/my_policy.yaml
```

### B. Same observation structure, different values

That is: gains, default pose, limits, joint order, action scale, history length, phase period, command ranges. Do not type them by hand:

1. Export the values from the training environment in the layout of `config/source/o2_E008_spec.json` and store the file in `config/source/`. The export script runs inside that environment (Isaac Lab, GPU) and is not published.
2. In `tools/config/gen_config.py` point `SPEC` to it and `OUT` to a new YAML file in `config/`, and run it. It writes `policy.onnx` as `../policies/<file name>`, so put the new policy into `policies/`.
3. Only if default pose, effort, armature or a hinge range changed: in `tools/mjcf/gen_mjcf.py` point `SPEC` to the same export and `OUT_ROBOT`, `OUT_SCENE` to a new, existing directory next to `sim/model/`, keeping the file names (the scene includes `g1_23dof.xml` by name, the mesh path is relative), and run it. Hinge ranges come from the URDF, not from the export: for a changed range also point `URDF` to the updated file.
4. Start both programs with `--config <new yaml>`, and, if step 3 was needed, `g1_sim` also with `--scene <new scene>`; otherwise the default scene stays valid.
5. `tests/python/test_dep002.py` compares with the P01 export; extend it for the new one.

Without new paths the generators overwrite the P01 files. Velocity limits and soft joint limits are recorded in the YAML but not enforced by the controller.

### C. Another policy structure

These places encode the P01 structure:

| Change | Edit |
|---|---|
| observation terms, their order, agents | `ctrl/policy/obs_builder.{h,cpp}`; size formula `frame()` and the `arm`/`leg` sections in `common/config.cpp`, `PolicySpec` in `common/config.h` |
| action meaning (e.g. residual, clipping) | `action_to_target` in `ctrl/controller.cpp` |
| several inputs or outputs, recurrent state | `ctrl/policy/ort_runner.cpp`, `ctrl/policy/onnx_policy.h` |
| further command inputs | `ctrl/command.h`, `VelocityCommand` in `ctrl/policy/policy.h` |
| rates | fixed values in `common/config.cpp`; loop and log intervals in `sim/main.cpp`, `ctrl/controller.cpp` |
| another robot | joint table in `common/config.cpp`, MJCF, `kJoints` and `kUnusedSlots` in `common/types.h`, message fields in `common/state_io.cpp`, model checks in `sim/physics.cpp` |

For B and C, repeat the numeric comparison with training data recorded for the new policy (`tests/cpp/test_policy.cpp`; the P01 samples do not fit) and adapt `tools/replay_log.py`: a policy that merely walks does not prove a correct observation.
