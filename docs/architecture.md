# Architecture

- [Two programs](#two-programs) · [Rates and threads](#rates-and-threads) · [DDS](#dds-messages-and-network) · [Simulator](#simulator)
- [State machine](#state-machine) · [Faults](#faults) · [Policy interface](#policy-interface) · [Source map](#source-map) · [Simulation and robot](#simulation-and-robot)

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
 │  (CRC, finite values, quaternion norm)  │     FSM: FixStand ⇄ RL, Passive, Terminated    │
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

- Each joint target of the policy is sent in the `LowCmd` of about five consecutive control cycles, until the next one arrives. The simulated PD law uses it in every physics step.
- The control thread never waits for an inference: it sends the newest joint target. A failed inference is a [fault](#faults).
- The loops of `g1_ctrl` do not make up for a late cycle by a burst of catch-up cycles. `g1_sim` catches up, unless it is more than 100 ms late. At exit `g1_ctrl` prints mean, p50, p99, p99.9 and maximum of the control period, policy period, policy step, state age and target age.
- The ONNX network is run once at start-up, before any DDS traffic. ONNX Runtime uses one thread.

## DDS messages and network

- Messages `unitree_hg` `LowState_` and `LowCmd_` on the topics `rt/lowstate` and `rt/lowcmd`, through Unitree SDK2 and its CycloneDDS.
- **Simulation uses DDS domain 1 on the interface `lo`.** These are compiled constants (`common/sim_network.h`); no option, file or environment variable changes them.
- `g1_ctrl` uses a `LowState` only if its CRC matches, every float is finite, also in unused motor slots, and the norm of the IMU quaternion is between 0.9 and 1.1. It does not check `mode_machine` and `mode_pr`; every `LowCmd` sends back the `mode_machine` of the newest `LowState`.
- `g1_sim` sends `mode_machine` 10 (G1 23-DoF, model `g1_23dof_mode_10`) and `mode_pr` 0 (ankle pitch/roll), and uses a `LowCmd` only if its CRC matches, both values are these and every float is finite.
- Rejected messages are counted by reason.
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
| FixStand | 3 s interpolation from the measured to the default pose, then hold, training gains; no balance control | RL on `r`, also during the interpolation |
| RL | `q_default + 0.5 · action`, training gains; the default pose until the first target of the episode arrives | Passive on a fault |
| Passive | damping only (`kp 0`, `kd 3`); does **not** hold the robot up | FixStand on `f`, again from the measured pose |
| Terminated | nothing; publishing has ended and the process exits | – |

- **Start.** `g1_ctrl` listens for 2 s without sending anything. It starts only if `LowState` arrives without a gap of more than 20 ms, no `LowCmd` of another publisher was seen during the last 0.5 s and no exit was requested; otherwise it ends with code 1 and has sent nothing. Keys pressed during these 2 s are ignored, except `q`. Then it enters FixStand by itself.
- `r` is refused outside FixStand. There is no stop key; ending the controller is the exit.
- **Exit** from any state: 2 s of damping (Passive), then Terminated. It is requested by `q` or by the signals `SIGINT` (`Ctrl-C`), `SIGTERM` and `SIGHUP`, which a terminal normally sends when it is closed. When authority is lost, publishing ends at once, without damping.
- **Losing only the keyboard does not stop the controller.** If its input or output closes without a signal, for example because a remote connection silently fails, this does not request an exit: the controller keeps running, a fixed velocity command stays as it was, and a schedule runs on.

## Faults

| Condition | In | Leads to |
|---|---|---|
| no valid `LowState` for more than 20 ms | FixStand, RL | Passive |
| inference error | RL | Passive |
| authority lost: a `LowCmd` of another publisher after the start | every state, also during the exit | Terminated, exit code 3 |

If several apply in one control cycle, the order is: authority loss, exit, missing `LowState`. The policy target itself is not checked.

Foreign commands are recognised by the CRC of their content, so a single one, or one identical to our own, can be missed. A publisher that sends nothing is not detected.

There is no tilt or fall detection, no recovery and no further safety controller. **Passive lets an unsupported robot sink to the floor.**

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
- History, phase and previous action are zero at every entry to RL (every episode).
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
| State machine, start checks, faults | `ctrl/fsm.cpp` |
| Control and policy threads, joint commands, action → target | `ctrl/controller.cpp` |
| Observation and history | `ctrl/policy/obs_builder.cpp` |
| ONNX inference and tensor checks | `ctrl/policy/ort_runner.cpp` |
| Velocity commands, keys | `ctrl/command.cpp`, `ctrl/input.cpp` |
| **All robot and policy parameters** | `config/g1_23dof_p01.yaml` (checked by `common/config.cpp`) |
| Tests | `tests/cpp/`, `tests/python/`, `tests/mutants.py` (seeded defects) |
| Validation protocol, runner, evaluation | `config/validation/`, `tools/validation/` |
| Robot meshes and URDF, their origin | `assets/g1_23dof/`, `THIRD_PARTY.md` |

Comments that cite `IMPL.md`, `DEP-…`, `D…` or `O…` refer to the design record of the project, which is not published.

## Simulation and robot

`g1_ctrl` runs in simulation only. Its state machine, observation, action and joint commands follow the onboard controller of the robot, which is developed in a separate repository. What differs:

| | `g1_ctrl` (simulation) | Onboard controller (robot) |
|---|---|---|
| Rates | 500 Hz control, 100 Hz policy in its own thread | 100 Hz, policy and command in one loop; PD in the motor drivers |
| Network | DDS domain 1, `lo`, compiled in | the robot's network |
| Input | keys, `--command`, `--command-schedule` | wireless remote of the robot |
| Control authority | – | taken from and given back to the robot's motion service |
| Emergency stop | – | the robot's own (L2 + F1 + B) |
| Support | elastic band | gantry, operated by people |
