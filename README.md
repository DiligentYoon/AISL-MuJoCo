# AISL-MuJoCo

Runs a locomotion policy trained in Isaac Lab on the Unitree G1 (23-DoF), first in MuJoCo and later on the robot, with **one controller binary for both**.

> **Status.** Simulation (Sim2Sim) is implemented and has passed its own acceptance protocol, see [Validation](#7-validation-and-logging). The hardware path compiles but **has never been run on a robot**. Do not use it yet, see [Hardware deployment](#8-hardware-deployment).
>
> The earlier content of this repository (GOAT model, MuJoCo tutorials) is kept at the tag `legacy-mujoco`.

Contents: [1 Overview](#1-overview) · [2 Architecture](#2-system-architecture) · [3 Where to find what](#3-repository-structure) · [4 Build](#4-prerequisites-and-build) · [5 Quick start](#5-quick-start--sim2sim) · [6 New policies](#6-configuration-and-policy-replacement) · [7 Validation](#7-validation-and-logging) · [8 Hardware](#8-hardware-deployment) · [9 Troubleshooting](#9-troubleshooting)

## 1. Overview

| | |
|---|---|
| Robot | Unitree G1, 23 actuated joints, `mode_machine` 4, `unitree_hg` messages |
| Policy | P01 nominal velocity tracking, `agent_92000.onnx` (two agents *arm* 11 + *leg* 12 joints with one shared actor, exported as one network: 546 → 23) |
| Commands | vx 0…1.5 m/s, vy 0, wz −1…1 rad/s (the training ranges; `--command` and schedules outside are refused, the keys stop at the limits) |
| Physics and PD | 500 Hz (dt 0.002 s), explicit PD with the training gains, torque clamped to the training effort limits |
| `LowCmd` | 500 Hz |
| Policy | 100 Hz, in its own thread, on the newest valid state |
| Stack | C++17, MuJoCo 3.3.6, Unitree SDK2 / CycloneDDS, ONNX Runtime 1.22.0 (CPU), yaml-cpp 0.8.0 |

**Not implemented:** joystick velocity commands, push or terrain tests, sensor noise or parameter variation, automatic recovery or fall prevention, any hardware-validated feature. Simulation uses explicit PD while training used PhysX implicit PD; this engine difference is accepted and not compensated.

## 2. System architecture

```
        SIMULATION: DDS domain 1, interface lo                HARDWARE: DDS domain 0, named interface (untested)
 ┌───────────────────────────────────────────────┐           ┌──────────────────────────────┐
 │ g1_sim                                        │           │ G1 robot                     │
 │ LowCmd → PD + torque limit → MuJoCo → sensors │           │ motor drivers, IMU, encoders │
 └──────────────▲─────────────────┬──────────────┘           └──────▲────────────────┬──────┘
   rt/lowcmd    │    500 Hz       │ rt/lowstate                     │                │
 ┌──────────────┴─────────────────▼─────────────────────────────────┴────────────────▼──────┐
 │ g1_ctrl      same binary and configuration; --mode selects simulation or hardware        │
 │                                                                                          │
 │  DDS callback ─→ latest valid LowState ─┬─→ control thread, 500 Hz                       │
 │  (CRC, finite values, mode checks)      │     FSM: IDLE → Passive → FixStand → RL        │
 │                                         │     joint targets + gains ─→ CRC ─→ rt/lowcmd  │
 │                                         │                  ▲ newest joint target         │
 │                                         └─→ policy thread, 100 Hz                        │
 │                                               observation + history → ONNX → q_target    │
 │  keys, --command, --command-schedule ─→ requests and velocity command                    │
 └──────────────────────────────────────────────────────────────────────────────────────────┘
                 ▲ config/g1_23dof_p01.yaml (joints, gains, policy, timing; read by both programs)
```

The two programs are asynchronous: there is no lockstep, both run at wall-clock pace and exchange only the messages the real robot uses.

**State machine** (`ctrl/fsm.cpp`)

| State | Sent to the joints | Leaves to |
|---|---|---|
| IDLE | nothing is published | Passive on `a` (or RL with `--entry rl`, simulation only) |
| Passive | damping only (`kp 0`, `kd 3`); does **not** hold the robot up | FixStand on `f` |
| FixStand | 3 s interpolation to the default pose, then hold, training gains; no balance control | RL on `r` after 3 s; Passive on stop |
| RL | `q_default + 0.5 · action`, training gains | Passive on stop or fault |
| SILENT | publishing ends for good, process exits with code 3 | – |

Faults that lead from FixStand or RL to Passive: `LowState` older than 20 ms or rejected 3 times in a row, base tilt above 1.0 rad; in RL also a missing or late first target (20 ms), a target older than 30 ms, a non-finite target, an inference error. Once armed, a detected `LowCmd` of another publisher leads to SILENT from every state, in hardware mode also an unconfirmed motion-service release; in IDLE a foreign command within the last 0.5 s or an unconfirmed release only prevents arming. Foreign commands are recognised by their CRC, so a single one, or one identical to our own, can be missed.

**Policy interface** (`ctrl/policy/obs_builder.cpp`). Per agent, one frame is

`[gyro 3, projected gravity 3, command 3, sin 2πφ, cos 2πφ, q − q_default, dq, previous action]`

and the input is the current frame followed by the 5 previous frames, oldest first; arm (264) then leg (282). The phase φ has a period of 1 s. History, phase and previous action are zero at every entry to RL. There is no action clipping and no target clamp, as in training.

## 3. Repository structure

| Looking for | File |
|---|---|
| Simulation loop, command line, log | `sim/main.cpp` |
| MuJoCo stepping, **PD law**, sensor read-out, contact forces | `sim/physics.cpp` (`Physics::step`) |
| Elastic band and its keys | `sim/elastic_band.h`, `sim/band_keys.h` |
| Viewer (optional) | `sim/viewer.cpp` |
| Robot model (MJCF), scene | `sim/model/g1_23dof.xml`, `sim/model/scene.xml` (generated by `tools/mjcf/gen_mjcf.py`) |
| DDS messages, CRC, admission checks | `common/state_io.cpp` |
| State machine and joint commands per state | `ctrl/fsm.cpp` |
| Control and policy threads, action → target | `ctrl/controller.cpp` |
| Observation and history | `ctrl/policy/obs_builder.cpp` |
| ONNX inference and file checks | `ctrl/policy/ort_runner.cpp` |
| Velocity commands, keys | `ctrl/command.cpp`, `ctrl/input.cpp` |
| Motion-service check (hardware) | `ctrl/hw_authority.cpp` |
| **All robot and policy parameters** | `config/g1_23dof_p01.yaml` (checked by `common/config.cpp`) |
| Tests | `tests/cpp/`, `tests/python/`, `tests/mutants.py` (seeded defects) |
| Validation protocol, runner, evaluation | `config/validation/`, `tools/validation/` |
| Robot meshes and URDF, their origin | `assets/g1_23dof/`, `THIRD_PARTY.md` |

Comments that cite `IMPL.md`, `DEP-…`, `D…` or `O…` refer to the design record of the project, which is not published.

## 4. Prerequisites and build

Verified on Ubuntu 24.04, x86_64, g++ 13.3.0, CMake 3.28.3.

| Dependency | Version | Location below `~/.local/g1-deps` |
|---|---|---|
| MuJoCo | 3.3.6 | `mujoco-3.3.6` |
| Unitree SDK2 with its CycloneDDS | commit `b7fec60` (2.0.0) | `unitree_sdk2` |
| ONNX Runtime (CPU) | 1.22.0 | `onnxruntime-linux-x64-1.22.0` |
| Eigen | 3.4.0 | `eigen-3.4.0` |
| yaml-cpp | 0.8.0 | `yaml-cpp-0.8.0` |
| Python for the model tests | `mujoco==3.3.6` | `venv` |
| GLFW, only for the viewer | 3.3.10 | `glfw-3.3.10` |

The log check and the evaluation need numpy, PyYAML, onnxruntime and matplotlib in the `python3` of `PATH` (verified with 1.26.0, 6.0.2, 1.31.1, 3.10.3). Without them `test_replay_log` and `test_validation_metrics` are reported as *Skipped*. Step 2 shows how to put them into the venv instead.

**1. Get the code.**

```bash
git clone https://github.com/DiligentYoon/AISL-MuJoCo.git
cd AISL-MuJoCo
```

**2. Dependencies**, once per machine (needs g++, CMake, git, curl, `python3-venv` and network, no sudo; the archives are checked against sha256 values and the SDK against its commit, the Python packages only against versions):

```bash
tools/deps/install_deps.sh                     # into ~/.local/g1-deps
python3 -m venv ~/.local/g1-deps/venv
~/.local/g1-deps/venv/bin/pip install -r tools/deps/requirements-test.txt
# optional, for the log check and the evaluation; then configure with -DG1_REPLAY_PYTHON=$HOME/.local/g1-deps/venv/bin/python
~/.local/g1-deps/venv/bin/pip install PyYAML onnxruntime matplotlib
```

Another prefix: `install_deps.sh <prefix>`, the venv in `<prefix>/venv`, and later `cmake -DG1_DEPS=<prefix>`.

**3. Files that are not in this repository.** Ask the maintainers for them. `g1_ctrl` does not start without a policy file; everything else builds and runs.

| File | Put it at | Needed for | sha256 |
|---|---|---|---|
| trained policy | `policies/agent_92000.onnx` | `g1_ctrl`; tests `test_ort_runner`, `test_policy`, `test_ctrl_cli`, `test_replay_log` | `bacdafe483ec76994277dc3cfb0b23632d7748aac8cb60c55222648599c261fb` |
| recorded training samples | `tests/data/o2_samples.bin` | only `test_ort_runner`, `test_policy` | `9d3f9bb18d6c3d1da9abf6b995689f3cd2b6f1d4b389f74b7f3fde3d7840fe32` |

```bash
mkdir -p policies && cp /path/to/agent_92000.onnx policies/
```

`g1_ctrl` refuses a file with another hash. To use a file elsewhere, or your own policy with the same interface, copy the configuration and change `policy.onnx` and `policy.sha256` (section 6 A). A relative path starts at the folder of the configuration file.

**4. Build and test.** Tests whose files are missing are reported as *Skipped*, not as passed.

```bash
cmake -S . -B build
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

**With viewer:**

```bash
tools/deps/install_glfw.sh                     # once; unpacks two Ubuntu packages into the prefix, no sudo
cmake -S . -B build -DG1_VIEWER=ON
cmake --build build -j 8
```

It needs an X11 display with OpenGL. `g1_sim --viewer` opens MuJoCo's own `simulate` window on a **copy** of the state: closing the window ends the simulator, but pause, reset, dragging and the other controls of the window do not reach the physics. Only the band keys do. Dropping a model file on the window has no effect. A build with the viewer runs headless as before without `--viewer`.

**What was actually executed** (2026-12-16, on one Ubuntu 24.04 workstation, with this version unless noted):

| Commands | Status |
|---|---|
| Build and `ctest` from a fresh clone without the two files of step 3; dependencies, also the optional Python packages, already installed | run: 9 tests pass, 4 are skipped |
| Build and `ctest` with both files; build with the viewer | run: 13/13 tests pass; the viewer build compiles |
| Section 5 without `--viewer`, both procedures and the schedule; section 6 A with a copy of the same policy file | run in pseudo-terminals with the listed keys |
| Section 7, runner, 3 episodes of phase A and 1 of phase B; `replay_log.py` on them | run to the end; a functional check, not a validation |
| Section 6 B, generators with other output paths | run with the committed specification: output identical to the committed files |
| `install_deps.sh` and the Python environment | run once when this workstation was set up; **not** tried on a second machine |
| Optional packages in the venv | **not run**; the packages of another Python environment were used |
| `install_glfw.sh`, viewer build, sections 5.1 and 5.2 with `--viewer` | run on an X11 display before the move to this repository; source of the viewer unchanged |
| Section 7, runner and evaluation over the full protocol | run before the move to this repository; not repeated |
| Section 6 B and C with another policy | **not run** |
| Section 8, hardware | **not run** |

## 5. Quick start — Sim2Sim

Two terminals, both in the repository folder, after the build and with the policy file in place (section 4). Run only one simulator and one controller at a time: the DDS domain is fixed.

### 5.1 Policy validation: straight into RL

Terminal 1. The robot stands in the training initial pose and the physics wait for the first command:

```bash
./build/g1_sim --init training --hold-until-cmd                  # add --viewer for a window
```

Terminal 2:

```bash
./build/g1_ctrl --mode sim --entry rl --command 0.5,0,0 --log /tmp/g1_ctrl.csv
```

1. Wait for `g1_ctrl: receiving LowState`: valid states are arriving from the simulator.
2. Press `a`: `IDLE -> RL`, the robot walks.
3. Change the velocity with `w` `s` `j` `l`.
4. Press `q`: 2 s of damping, then the controller ends. The robot sinks to the floor; that is expected.
5. `Ctrl-C` in terminal 1.

A command schedule instead of a fixed command, time in seconds of policy steps (0.01 s each) since RL entry:

```bash
printf '0,0,0,0\n3,0.5,0,0\n8,1.0,0,0.5\n13,0,0,0\n' > /tmp/schedule.csv      # t,vx,vy,wz
./build/g1_ctrl --mode sim --entry rl --command-schedule /tmp/schedule.csv
```

### 5.2 Deployment validation: the procedure planned for the robot

Terminal 1. The robot hangs on a virtual elastic band:

```bash
./build/g1_sim --band on                                         # add --viewer for a window
```

Terminal 2:

```bash
./build/g1_ctrl --mode sim
```

| Step | Where | Key | Expect |
|---|---|---|---|
| 1 | controller | – | `receiving LowState` |
| 2 | controller | `a` | `IDLE -> Passive` |
| 3 | controller | `f` | `Passive -> FixStand`; wait at least 3 s |
| 4 | simulator | `8` × 12 | band length 1.2 m: the feet are on the floor, the band still carries part of the weight |
| 5 | controller | `r` | `FixStand -> RL`, the robot steps in place |
| 6 | simulator | `9` | `band released` |
| 7 | controller | `w` `s` `j` `l` | locomotion |
| 8 | controller | back to zero velocity, then space | `RL -> Passive`; without the band the robot sinks to the floor |
| 9 | controller | `q` | controller ends with code 0 |
| 10 | simulator | `Ctrl-C` | summary line |

With more than about 1.2 m of band the unsupported FixStand pose can lean forward, because FixStand does not balance. Go to RL soon after touch-down.

### 5.3 Keys

| Controller terminal | | Simulator terminal or viewer window (`--band on`) | |
|---|---|---|---|
| `a` | arm: leave IDLE | `7` | shorten the band 0.1 m (lift) |
| `f` | FixStand | `8` | lengthen the band 0.1 m (lower) |
| `r` | RL | `9` | release / attach the band |
| space | stop → Passive | `Ctrl-C` (terminal only) | end the simulator |
| `q` or `Ctrl-C` | armed: 2 s damping, then exit; in IDLE: exit at once | `↑` / `↓` (window only) | as `7` / `8` |
| `w` / `s` | vx ± 0.1 m/s | | |
| `j` / `l` | wz ± 0.1 rad/s (left / right) | | |

Keys act without Enter. Velocity keys are ignored while a schedule is active. There is no joystick support in simulation.

All options: run either program with an unknown option, e.g. `./build/g1_sim --help`.

## 6. Configuration and policy replacement

Everything is in `config/g1_23dof_p01.yaml`; unknown, missing or inconsistent entries stop both programs at start-up. The file is generated from an export of the training environment, so make a copy instead of editing it. `g1_ctrl` checks the policy entries against the ONNX file, `g1_sim` the joint entries against the model. Pass the copy to **both** programs with `--config`; if only the policy file differs, the controller alone is enough.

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

**A. Same environment, new checkpoint.** Only the file changes:

```bash
cp config/g1_23dof_p01.yaml config/my_policy.yaml
sha256sum /path/to/new_policy.onnx
# edit in config/my_policy.yaml: policy.onnx, policy.sha256 (and checkpoint_sha256, informative)
./build/g1_ctrl --mode sim --entry rl --config config/my_policy.yaml
```

**B. Same observation structure, different values** (gains, default pose, limits, joint order, action scale, history length, phase period, command ranges). Do not type them by hand:

1. Export the values from the training environment in the layout of `config/source/o2_E006_spec.json` and store the file in `config/source/`. The export script runs inside that environment (Isaac Lab, GPU) and is not published.
2. In `tools/config/gen_config.py` point `SPEC` to it and `OUT` to a new YAML file in `config/`, and run it. It writes `policy.onnx` as `../policies/<file name>`.
3. Only if default pose, effort, armature or a hinge range changed: in `tools/mjcf/gen_mjcf.py` point `SPEC` to the same export and `OUT_ROBOT`, `OUT_SCENE` to a new, existing directory next to `sim/model/`, keeping the file names (the scene includes `g1_23dof.xml` by name, the mesh path is relative), and run it. Hinge ranges come from the URDF, not from the export: for a changed range also point `URDF` to the updated file.
4. Start both programs with `--config <new yaml>`, and, if step 3 was needed, `g1_sim` also with `--scene <new scene>`; otherwise the default scene stays valid.
5. `tests/python/test_dep002.py` compares with the P01 export; extend it for the new one.

Without new paths the generators overwrite the P01 files. Velocity limits and soft joint limits are recorded in the YAML but not enforced by the controller.

**C. Another policy structure.** These places encode the P01 structure:

| Change | Edit |
|---|---|
| observation terms, their order, agents | `ctrl/policy/obs_builder.{h,cpp}`; size formula `frame()` and the `arm`/`leg` sections in `common/config.cpp`, `PolicySpec` in `common/config.h` |
| action meaning (e.g. residual, clipping) | `action_to_target` in `ctrl/controller.cpp` |
| several inputs or outputs, recurrent state | `ctrl/policy/ort_runner.cpp`, `ctrl/policy/onnx_policy.h` |
| further command inputs | `ctrl/command.h`, `VelocityCommand` in `ctrl/policy/policy.h` |
| rates | fixed values in `common/config.cpp`; loop and log intervals in `sim/main.cpp`, `ctrl/controller.cpp` |
| another robot | joint table in `common/config.cpp`, MJCF, `kJoints` and `kUnusedSlots` in `common/types.h`, message fields in `common/state_io.cpp`, model checks in `sim/physics.cpp` |

For B and C, repeat the numeric comparison with recorded training data (`tests/cpp/test_policy.cpp`) and adapt `tools/replay_log.py`: a policy that merely walks does not prove a correct observation.

## 7. Validation and logging

**Tests.** `ctest --test-dir build --output-on-failure` (about 75 s; opens DDS on domain 1 / `lo`, so stop other simulators first). Seeded defects, about 10 minutes for all groups: `python3 -I -B tests/mutants.py [fsm|ctrl|io|policy|dep009]`.

**Logs.** Both are CSV with a header line.

| | Rows | Content |
|---|---|---|
| `g1_sim --log FILE` | 100 Hz | tick, time, base pose and velocity (world; angular: body), band, contact forces, `q_ dq_ tau_` and the applied `qcmd_ kp_` of every joint |
| `g1_ctrl --log FILE` | every policy step, written at exit | command, LowState tick, IMU, `q_ dq_ target_`, raw actions, clock, state age, step duration |
| `g1_ctrl` output | | state transitions with time and tick; at exit the timing of all loops |

`tick` is the physics step counter and joins the two files. `python3 -I tools/replay_log.py LOG.csv` recomputes every observation, action and target of a controller log without the C++ code.

**Sim2Sim validation.** The protocol (`config/validation/dep009_protocol.json`) was fixed before the runs; the definitions are at the top of `tools/validation/analyze_sim2sim.py`.

```bash
R=~/g1-sim2sim-runs
python3 -I tools/validation/run_sim2sim.py --phase A --out $R/A       # 100 episodes, about 42 min
python3 -I tools/validation/run_sim2sim.py --phase B --out $R/B       # 5 episodes, about 4 min
python3 -I tools/validation/analyze_sim2sim.py $R/A $R/A_report       # REPORT.md, episodes.csv, plots
python3 -I tools/validation/analyze_sim2sim.py $R/B $R/B_report
```

The runner needs a clean commit (`--allow-dirty` marks the run as exploration); output directories must not exist yet. A short check is `--commands 4 --seeds 0` (the evaluation then reports an incomplete run).

| Criterion, every single episode | Limit |
|---|---|
| Success rate | 100 % |
| RMSE of vx, vy [m/s], wz [rad/s] | 0.20, 0.15, 0.25 |
| Maximum base tilt | 30° |
| NaN/Inf, controller faults, unexpected transitions | 0 |

Phase A tests the policy: 10 commands (vx 0–1.5 m/s, wz −1…1 rad/s) × 10 perturbed initial states, 20 s each, RMSE from 3 s on. Phase B tests the full procedure of 5.2, 5 times. Success also means no fall: base height ≤ 0.3 m and a net normal contact force > 1 N on a non-ankle body within the last 3 physics steps. Measured results are not published here.

**Known limitations**

- Nominal model, flat floor, no pushes, no sensor noise: passing the protocol shows that the deployment chain works, not robustness, and says nothing about hardware safety.
- The repetitions differ only in the initial state, so they mainly test the start.
- The protocol does not judge joint-torque saturation or contact between links of the robot. Check both in the simulator log for your policy before any hardware test (`tau_…` columns, `tools/validation/contact_bodies.py`).
- FixStand does not balance, and Passive does not hold the robot up.

## 8. Hardware deployment

**Not validated. Nothing in this section has been tried on a robot.** Commands and safety steps will be added here when they have been tried.

| | Simulation | Hardware |
|---|---|---|
| Selection | `--mode sim` | hardware mode; the operator names the network interface explicitly |
| DDS | domain 1, `lo`, compiled in | domain 0, interface must be named; `lo` is refused |
| State entered by `a` | Passive, or RL with `--entry rl` | Passive only |
| Authority | – | arming needs the motion service to be confirmed released; polled every 0.5 s, loss → SILENT |
| Stop | space, `q` | the code also maps L2 + B of the wireless remote to a stop; untested on the robot |
| Support | elastic band | gantry, operated by people |

- `mode_machine` must be 4; any other value makes every `LowState` invalid and arming impossible.
- The program never releases the motion service itself. The researcher does that and takes over control.
- The transitions Passive → FixStand → RL are the same code as in simulation.

To be settled before any motion:

- read-only capture: CRC acceptance, `mode_machine`, motor slot order, joint signs and zeros;
- IMU frame and quaternion order;
- behaviour of the firmware when commands stop, and for torque requests above the limit;
- rate of the PD loop inside the motor drivers;
- a single controller on the network: a single stray `LowCmd` of another program can go unnoticed;
- support before every stop: Passive does not hold the robot up;
- an independent emergency stop.

## 9. Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| CMake: `missing ~/.local/g1-deps/...` | run `tools/deps/install_deps.sh`, or pass `-DG1_DEPS=<prefix>` |
| CMake: `missing .../glfw-3.3.10` | run `tools/deps/install_glfw.sh`, or configure with `-DG1_VIEWER=OFF` |
| `test_replay_log` or `test_validation_metrics` *Skipped* | `python3` lacks numpy, PyYAML, onnxruntime or matplotlib; choose another with `-DG1_REPLAY_PYTHON=<python>` |
| `onnx: cannot read ...` | the policy is not in the repository, see section 4; a relative `policy.onnx` starts at the folder of the configuration file |
| `onnx: sha256 ... != configured ...` | another policy file than configured; see 6 A |
| `onnx: input shape is not [batch, 546]`, `input name mismatch` | the network does not match `policy.obs`/`input`; see 6 B and C |
| `config: ...` | the message names the entry; the programs accept no unknown or missing entries |
| `model: armature of ...`, `torque range of ...` | configuration and MJCF disagree; regenerate both from the same export |
| `--command`: `outside the training range` | see the ranges in 1 |
| No `receiving LowState` | simulator not running or stopped, controller not in `--mode sim`, or every state rejected (the exit summary of `g1_ctrl` shows `rejected`) |
| `refused: arm: another LowCmd publisher` | a foreign `LowCmd` was seen within the last 0.5 s: look for a second controller (`pgrep -a g1_ctrl`), also one that has just ended |
| `refused: arm first`, `RL: only from a finished FixStand`, `FixStand not finished` | order is `a`, `f`, 3 s, `r` |
| `RL -> Passive: invalid or stale LowState` | no state for 20 ms (simulator ended, machine stalled), or 3 rejected states in a row |
| `RL -> Passive: bad orientation` | base tilt above 1.0 rad |
| `RL -> Passive: no first policy target`, `first policy target too late`, `stale policy target`, `non-finite policy target`, `policy error` | inference too slow, stopped or failed; see the timing summary at exit |
| `SILENT: authority lost`, exit code 3 | another program published `LowCmd` (in hardware mode also: motion service not confirmed released); find it before restarting |
| `g1_sim: LowCmd gap > 20 ms` | the controller ended or stalled; the simulator keeps applying the last command |
| `--viewer: this binary was built without the viewer` | build with `-DG1_VIEWER=ON` |
| Keys do nothing | the program runs in the background or its terminal has no focus |
| DDS warning `"lo" is not multicast-capable` | harmless |

Exit codes of `g1_ctrl`: 0 normal, 1 error, 2 wrong command line, 3 SILENT.
