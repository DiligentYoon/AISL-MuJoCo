# Architecture

## 1. Overview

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

`g1_sim` takes the place of the robot, `g1_ctrl` is the controller. There is no lockstep: both run at wall-clock pace and exchange only the messages the real robot uses, so delays and jitter are part of every run, and two runs are not bit-identical.

## 2. Rates and Threads

| What | Rate | Where |
|---|---|---|
| Physics, simulated PD, `LowState` | 500 Hz (dt 0.002 s) | physics thread of `g1_sim`; PD from the latest valid `LowCmd` in every step |
| `LowCmd` | 500 Hz | control thread of `g1_ctrl`, the only writer of `rt/lowcmd` |
| Policy | 100 Hz (decimation 5), in RL only | policy thread of `g1_ctrl`, on the newest valid state |

- Each joint target of the policy is sent in the `LowCmd` of about five consecutive control cycles, until the next one arrives.
- The control thread never waits for an inference: it sends the newest joint target of the current RL episode.
- The loops of `g1_ctrl` do not catch up a late cycle. `g1_sim` catches up, unless it is more than 100 ms late.
- The ONNX network is run once at start-up, before any DDS traffic. ONNX Runtime uses one thread.
- At exit `g1_ctrl` prints mean, p50, p99, p99.9 and maximum of the control period, policy period, policy step, state age and target age.

## 3. DDS Messages

- `unitree_hg` `LowState_` and `LowCmd_` on `rt/lowstate` and `rt/lowcmd`, through Unitree SDK2 and its CycloneDDS.
- DDS domain 1 on the interface `lo`, compiled in (`common/sim_network.h`); no option, file or environment variable changes them.
- `g1_ctrl` uses a `LowState` only if its CRC matches, every float is finite and the IMU quaternion norm is between 0.9 and 1.1. Every `LowCmd` sends back the `mode_machine` of the newest `LowState`.
- `g1_sim` sends `mode_machine` 10 and `mode_pr` 0, and uses a `LowCmd` only if its CRC matches, both values are these and every float is finite.
- Both programs count rejected messages by reason. Quaternions are (w, x, y, z), world from body.
- The six motor slots that the 23-DoF robot does not have (13, 14, 20, 21, 27, 28) are sent with mode 0 and zeros.

## 4. Simulator

- **PD law** (`sim/physics.cpp`): `tau = tau_ff + kp (q* − q) + kd (dq* − dq)`, clamped to the effort limit of each joint. Mode 0, and the time before the first command, mean zero torque.
- When commands stop, the simulator keeps applying the last valid command and logs gaps above 20 ms.
- All fields of one `LowState` describe the same physics step.
- The virtual band is a spring-damper between a fixed point and the robot.
- A simulation that diverges stops with an error.
- Differences to the training engine (PhysX), not compensated: explicit PD here, implicit PD there; no joint velocity limit; MuJoCo's default contact parameters; no passive joint damping or friction.

## 5. State Machine

`ctrl/fsm.cpp`, evaluated at the start of every control cycle.

```text
start checks (2 s) ──→ FixStand ──── r ───→ RL
                          ↑ ↖──── f ──────── │
                          ↑                  │
                          f                  │ fault
                          │                  ↓
                       Passive ←─────────────┘

any mode ── q / signal ──→ Passive for 2 s ──→ Terminated
any mode ── foreign LowCmd ──────────────────→ Terminated
```

| Mode | Sent to the joints | Leaves to |
|---|---|---|
| FixStand | 3 s interpolation from the measured to the default pose, then hold, training gains; no balance control | RL on `r`, also during the interpolation |
| RL | `q_default + 0.5 · action`, training gains; the default pose until the first target of the episode arrives | FixStand on `f`, from the measured pose (the policy episode ends); Passive on a fault |
| Passive | damping only (`kp 0`, `kd 3`); does not hold the robot up | FixStand on `f`, again from the measured pose |
| Terminated | nothing; publishing has ended and the process exits | – |

- **Start checks.** For 2 s `g1_ctrl` only listens. It starts only if `LowState` arrives without a gap of more than 20 ms, no `LowCmd` of another publisher was seen during the last 0.5 s, and no exit was requested. Otherwise it exits with code 1 and has sent nothing.
- **Exit** from any mode: 2 s of damping, then Terminated. Requested by `q` or by `SIGINT` (`Ctrl-C`), `SIGTERM` and `SIGHUP`.
- `r` outside FixStand is refused. There is no stop key; the exit ends the controller.

## 6. Faults

| Condition | In | Leads to |
|---|---|---|
| no valid `LowState` for more than 20 ms | FixStand, RL | Passive |
| inference error | RL | Passive |
| a `LowCmd` of another publisher after the start | every mode, also during the exit | Terminated at once, exit code 3 |

If several apply in one control cycle, the order is: another publisher, exit, missing `LowState`. Foreign commands are recognised by the CRC of their content, so a single one, or one identical to our own, can be missed.

There is no tilt or fall detection and no recovery. **Passive lets an unsupported robot sink to the floor.**

## 7. Simulation and Robot

The state machine, observation, action and joint commands of `g1_ctrl` follow the onboard controller of the robot, which is developed in a separate repository. What differs:

| | `g1_ctrl` (simulation) | Onboard controller (robot) |
|---|---|---|
| Rates | 500 Hz control, 100 Hz policy in its own thread | 100 Hz, policy and command in one loop; PD in the motor drivers |
| Network | DDS domain 1, `lo`, compiled in | the robot's network |
| Input | keys, `--command`, `--command-schedule` | wireless remote of the robot |
| Control authority | – | taken from and given back to the robot's motion service |
| Emergency stop | – | the robot's own (L2 + F1 + B) |
| Support | elastic band | gantry |

## 8. Source Map

| Looking for | File |
|---|---|
| Simulation loop, command line, log | `sim/main.cpp` |
| MuJoCo stepping, **PD law**, sensor read-out, contact forces | `sim/physics.cpp` (`Physics::step`) |
| Elastic band and its keys | `sim/elastic_band.h`, `sim/band_keys.h` |
| Virtual gamepad (`--gamepad`) | `sim/virtual_gamepad.h` |
| Viewer (optional) | `sim/viewer.cpp` |
| Video (`--record`) | `sim/recorder.cpp` |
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
