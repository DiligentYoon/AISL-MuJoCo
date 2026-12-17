# Architecture

- [Two programs](#two-programs) · [Rates and threads](#rates-and-threads) · [DDS](#dds-messages-and-network) · [Simulator](#simulator)
- [State machine](#state-machine) · [Faults](#faults) · [Policy interface](#policy-interface) · [Source map](#source-map) · [Hardware mode (untested)](#hardware-mode-untested)

## Two programs

```
                 config/g1_23dof_p01.yaml (joints, gains, policy, timing; read by both programs)

 ┌──────────────────────────────────────────────────────────────────────────────────────────┐
 │ g1_sim      LowCmd → PD + torque limit → MuJoCo → encoders, IMU                          │
 └──────────────▲─────────────────────────────────┬─────────────────────────────────────────┘
   rt/lowcmd    │    500 Hz         rt/lowstate   │    500 Hz           DDS domain 1, interface lo
 ┌──────────────┴─────────────────────────────────▼─────────────────────────────────────────┐
 │ g1_ctrl                                                                                  │
 │  DDS callback ─→ latest valid LowState ─┬─→ control thread, 500 Hz                       │
 │  (CRC, finite values, mode checks)      │     FSM: IDLE → Passive → FixStand → RL        │
 │                                         │     joint targets + gains ─→ CRC ─→ rt/lowcmd  │
 │                                         │                  ▲ newest joint target         │
 │                                         └─→ policy thread, 100 Hz                        │
 │                                               observation + history → ONNX → q_target    │
 │  keys, --command, --command-schedule ─→ requests and velocity command                    │
 └──────────────────────────────────────────────────────────────────────────────────────────┘
```

`g1_sim` takes the place of the robot, `g1_ctrl` is the controller. They are asynchronous: there is no lockstep, both run at wall-clock pace and exchange only the messages the real robot uses. Delays and jitter are therefore part of every run, and two runs are not bit-identical.

## Rates and threads

| What | Rate | Where |
|---|---|---|
| Physics, simulated PD, `LowState` | 500 Hz (dt 0.002 s) | one physics thread in `g1_sim`; PD from the latest valid `LowCmd` in every step |
| `LowCmd` | 500 Hz | control thread in `g1_ctrl`, the only writer of `rt/lowcmd` |
| Policy | 100 Hz (decimation 5), only in the state RL | policy thread in `g1_ctrl`, on the newest valid state |

- The control thread never waits for an inference. It uses the newest joint target; a slow inference shows up as a late or stale target, a failed one is reported as a policy error. Both are [faults](#faults).
- The loops of `g1_ctrl` do not make up for a late cycle by a burst of catch-up cycles. `g1_sim` catches up, unless it is more than 100 ms late. At exit `g1_ctrl` prints mean, p50, p99, p99.9 and maximum of the control period, policy period, policy step, state age and target age.
- The ONNX network is run once at start-up, before any DDS traffic. ONNX Runtime uses one thread.

## DDS messages and network

- Messages `unitree_hg` `LowState_` and `LowCmd_` on the topics `rt/lowstate` and `rt/lowcmd`, through Unitree SDK2 and its CycloneDDS.
- **Simulation uses DDS domain 1 on the interface `lo`.** These are compiled constants (`common/sim_network.h`); no option, file or environment variable changes them.
- A received message is used only if its CRC matches, `mode_machine` is 10 (G1 23-DoF, model `g1_23dof_mode_10`), `mode_pr` is 0 (ankle pitch/roll), every float is finite, also in unused motor slots, and, for `LowState`, the norm of the IMU quaternion is between 0.9 and 1.1. Rejected messages are counted by reason.
- The CRC is the SDK's. Padding bytes, whose value C++ leaves undefined, count as zero on both sides. Whether the robot's firmware does the same is unknown.
- Both programs take quaternions as (w, x, y, z), world from body. For the real robot this is an assumption.
- The six motor slots that the 23-DoF robot does not have (13, 14, 20, 21, 27, 28) are always sent with mode 0 and zeros.

## Simulator

- **PD law** (`sim/physics.cpp`): `tau = tau_ff + kp (q* − q) + kd (dq* − dq)`, clamped to the effort limit of each joint. Mode 0 means zero torque, and so does the time before the first command.
- After a loss of commands the simulator keeps applying the **last valid command** and logs gaps above 20 ms. What the real firmware does is unknown.
- All fields of one `LowState` describe the same physics step: joint and IMU readings before the integration, torque and acceleration under the command of that step.
- The virtual band is a spring-damper between a fixed point and the robot, as in unitree_mujoco.
- A simulation that diverges stops with an error; MuJoCo's automatic reset is off.

**Differences to the training engine**, accepted and not compensated: explicit PD here, implicit PD in PhysX; no joint velocity limit in MuJoCo; MuJoCo's default contact parameters; no passive joint damping or friction.

## State machine

`ctrl/fsm.cpp`, evaluated at the start of every control cycle.

| State | Sent to the joints | Leaves to |
|---|---|---|
| IDLE | nothing is published | Passive on `a` (or RL with `--entry rl`, simulation only) |
| Passive | damping only (`kp 0`, `kd 3`); does **not** hold the robot up | FixStand on `f` |
| FixStand | 3 s interpolation from the measured to the default pose, then hold, training gains; no balance control | RL on `r` after 3 s; Passive on stop |
| RL | `q_default + 0.5 · action`, training gains; the default pose until the first target arrives | Passive on stop or fault |
| SILENT | publishing ends for good, process exits with code 3 | – |

- Arming (`a`) needs a valid state and no `LowCmd` of another publisher during the last 0.5 s; in hardware mode also the confirmed release of the motion service. Otherwise it is refused and the controller stays in IDLE.
- FixStand and RL, also RL entered directly by `a`, are refused when the base is tilted by more than 1.0 rad. Arming into Passive is not.
- A stop cancels arm, FixStand and RL requests of the same control cycle, not an exit.
- Exit from an armed state first sends 2 s of damping. It is requested by `q` or by the signals `SIGINT` (`Ctrl-C`), `SIGTERM` and `SIGHUP`, which a terminal normally sends when it is closed. When authority is lost, publishing ends at once, without damping.
- **Losing only the keyboard does not stop the controller.** If its input or output closes without a signal, for example because a remote connection silently fails, this does not request a stop: the controller keeps running, a fixed velocity command stays as it was, and a schedule runs on.

## Faults

| Condition | In | Leads to |
|---|---|---|
| `LowState` older than 20 ms, or 3 rejected in a row | FixStand, RL | Passive |
| base tilt above 1.0 rad | FixStand, RL | Passive |
| first policy target missing or late: not available within 20 ms of RL entry | RL | Passive |
| policy target computed from a state older than 30 ms, target not finite, or inference error | RL | Passive |
| authority lost: a `LowCmd` of another publisher after arming (hardware mode also: motion service not confirmed released) | every armed state | SILENT |

If several apply in one control cycle, the order is: authority loss, exit, the other faults, user stop.

Foreign commands are recognised by the CRC of their content, so a single one, or one identical to our own, can be missed. A publisher that sends nothing is not detected.

There is no fall prevention, no recovery and no further safety controller. **Passive lets an unsupported robot sink to the floor.**

## Policy interface

`ctrl/policy/obs_builder.cpp`. The network has one input `observations` `[batch, 546]` and one output `actions` `[batch, 23]`, both `float32`. It contains two agents with one shared actor: *arm* (11 joints: waist yaw and arms) and *leg* (12 joints).

Per agent, one frame is

`[gyro 3, projected gravity 3, command 3, sin 2πφ, cos 2πφ, q − q_default, dq, previous action]`

| | Joints | Frame | Frames | Input |
|---|---|---|---|---|
| arm | 11 | 44 | 6 | 264 |
| leg | 12 | 47 | 6 | 282 |

- The input of an agent is the current frame followed by the 5 previous frames, oldest first. The arm part comes before the leg part.
- The command is (vx, vy, wz). The phase φ has a period of 1 s and is computed from the number of policy steps.
- History, phase and previous action are zero at every entry to RL.
- Action: `q_target = q_default + 0.5 · action`. There is **no action clipping and no target clamp**, as in training; joint and torque limits act in the model.

The joint order of both agents is in the [joint table](configuration.md#joint-table).

## Source map

| Looking for | File |
|---|---|
| Simulation loop, command line, log | `sim/main.cpp` |
| MuJoCo stepping, **PD law**, sensor read-out, contact forces | `sim/physics.cpp` (`Physics::step`) |
| Elastic band and its keys | `sim/elastic_band.h`, `sim/band_keys.h` |
| Virtual gamepad (`--gamepad`) | `sim/virtual_gamepad.h` |
| Viewer (optional) | `sim/viewer.cpp` |
| Robot model (MJCF), scene | `sim/model/g1_23dof.xml`, `sim/model/scene.xml` (generated by `tools/mjcf/gen_mjcf.py`) |
| DDS messages, CRC, admission checks | `common/state_io.cpp` |
| State machine and joint commands per state | `ctrl/fsm.cpp` |
| Control and policy threads, action → target | `ctrl/controller.cpp` |
| Observation and history | `ctrl/policy/obs_builder.cpp` |
| ONNX inference and file checks | `ctrl/policy/ort_runner.cpp` |
| Velocity commands, keys | `ctrl/command.cpp`, `ctrl/input.cpp` |
| Motion-service check (hardware mode) | `ctrl/hw_authority.cpp` |
| **All robot and policy parameters** | `config/g1_23dof_p01.yaml` (checked by `common/config.cpp`) |
| Tests | `tests/cpp/`, `tests/python/`, `tests/mutants.py` (seeded defects) |
| Validation protocol, runner, evaluation | `config/validation/`, `tools/validation/` |
| Robot meshes and URDF, their origin | `assets/g1_23dof/`, `THIRD_PARTY.md` |

Comments that cite `IMPL.md`, `DEP-…`, `D…` or `O…` refer to the design record of the project, which is not published.

## Hardware mode (untested)

`g1_ctrl` also contains a hardware mode. It compiles but **has never been run on a robot, and this repository is not where it will be developed**: operation on the robot belongs to a separate repository. Do not use this mode. The facts below only describe the code.

| | Simulation | Hardware |
|---|---|---|
| Selection | `--mode sim` | hardware mode; the operator names the network interface explicitly |
| DDS | domain 1, `lo`, compiled in | domain 0, interface must be named; `lo` is refused |
| State entered by `a` | Passive, or RL with `--entry rl` | Passive only |
| Authority | – | arming needs the motion service to be confirmed released; polled every 0.5 s; when armed, an unconfirmed release or an answer older than 1 s → SILENT |
| Stop | space, `q` | the code also maps L2 + B of the wireless remote to a stop |
| Support | elastic band | gantry, operated by people |

- `mode_machine` must be 10, the type that the hip-pitch values belong to, see [Robot version and policy](configuration.md#robot-version-and-policy); any other value, also 4, makes every `LowState` invalid and arming impossible. The check compares one number: it confirms neither the gains nor the policy, and passing it is **not** a clearance to run on a robot.
- The program never releases the motion service itself; a person has to do that.
- Observation, policy, state machine and the transitions Passive → FixStand → RL are the same code as in simulation.

Not known, and to be settled on the robot before any motion:

- whether its messages pass the checks: CRC, `mode_machine`, `mode_pr`;
- motor slot order, joint signs and zeros; IMU frame and quaternion order;
- behaviour of the firmware when commands stop, and for torque requests above the limit (only the simulator limits torque; the controller sends targets and gains without any limit of its own);
- rate of the PD loop inside the motor drivers;
- that only one controller is on the network: a single stray `LowCmd` of another program can go unnoticed;
- support before every stop, because Passive does not hold the robot up;
- an independent emergency stop.
