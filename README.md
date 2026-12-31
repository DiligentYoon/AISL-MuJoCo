# AISL-MuJoCo

MuJoCo simulation of the Unitree G1 23-DoF for testing an ONNX locomotion policy through the same SDK2 / DDS interface that the real robot uses.

<div align="center">

| Isaac Lab | MuJoCo |
|:---:|:---:|
| <img src="docs/images/isaaclab.gif" width="400" alt="Unitree G1 walking in Isaac Lab"> | <img src="docs/images/mujoco.gif" width="400" alt="Unitree G1 walking in g1_sim under the control of the ONNX policy"> |

</div>

Two programs run side by side, as robot and controller do:

- `g1_sim` takes the place of the robot: MuJoCo physics, PD control of the joints, `LowState` out, `LowCmd` in.
- `g1_ctrl` is the controller: the state machine, observation and joint commands of the onboard controller of the robot, with the policy running at 100 Hz.

## Features

- Unitree G1 23-DoF model with explicit PD control and torque limits at 500 Hz
- SDK2-compatible `LowState` / `LowCmd` (`unitree_hg`) over CycloneDDS, with CRC checks
- ONNX Runtime policy at 100 Hz with observation history; each target is held for five 500 Hz commands
- FixStand / RL / Passive modes with start checks and fault handling
- Virtual elastic band in place of a gantry, and a virtual gamepad
- Headless or with MuJoCo's viewer; video of a run as MP4
- Logs, an independent replay of every policy step, and a validation runner

## Documentation

| Document | Content |
|---|---|
| [Installation and running](docs/user-guide.md) | dependencies, build, both test procedures, keys, options |
| [Configuration and policy](docs/configuration.md) | configuration file, joint table, observation and action, policy replacement |
| [Architecture](docs/architecture.md) | programs, threads and rates, DDS, simulator, state machine, faults |
| [Validation and logging](docs/validation.md) | tests, logs, the Sim2Sim validation |
| [Troubleshooting](docs/troubleshooting.md) | messages, causes, exit codes |

For a first run:

```text
Installation and build
        ↓
Policy alone (Quick Start)
        ↓
Deployment procedure with the band
        ↓
Sim2Sim validation
```

---

## Quick Start

Tested on Ubuntu 24.04 (x86_64) with g++ 13.3 and CMake 3.28. You need g++, CMake, git, curl and `python3-venv`; nothing below uses `sudo`.

### 1. Install

```bash
git clone https://github.com/DiligentYoon/AISL-MuJoCo.git
cd AISL-MuJoCo
tools/deps/install_deps.sh                       # MuJoCo, Unitree SDK2, ONNX Runtime, yaml-cpp, Eigen into ~/.local/g1-deps
python3 -m venv ~/.local/g1-deps/venv
~/.local/g1-deps/venv/bin/pip install -r tools/deps/requirements-test.txt
```

### 2. Add a policy

Trained policies are not part of this repository. Put the policy at `policies/agent_92000.onnx`, or [use your own](docs/configuration.md#5-use-another-policy).

```bash
mkdir -p policies && cp /path/to/agent_92000.onnx policies/
```

### 3. Build

```bash
cmake -S . -B build
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

Tests that need the policy or optional Python packages are reported as *Skipped* without them.

### 4. Run

Open two terminals in the repository folder. Run only one simulator and one controller at a time.

```bash
# Terminal 1 — simulator: the robot waits in its initial pose for the first command
./build/g1_sim --init training --hold-until-cmd

# Terminal 2 — controller
./build/g1_ctrl --command 0.5,0,0
```

After 2 s of start checks the controller prints `start checks passed, FixStand: moving to the default pose`. Press `r`: the robot walks forward at 0.5 m/s. Change the speed with `w` `s` `j` `l`, and press `q` to end: 2 s of damping, then the controller exits and the robot sinks to the floor. End the simulator with `Ctrl-C`.

The full procedure, with the robot hanging on the band, standing up, walking and ending, is in [Installation and running](docs/user-guide.md#6-run-the-deployment-procedure). A window needs a build with the viewer: see [Viewer](docs/user-guide.md#4-viewer).

---

## Controls

| Controller (`g1_ctrl`) | | Simulator (`g1_sim --band on`) | |
|---|---|---|---|
| `r` | RL, from FixStand | `7` | lift the robot (shorten the band) |
| `f` | FixStand, from Passive or RL | `8` | lower the robot (lengthen the band) |
| `w` / `s` | forward speed ± 0.1 m/s | `9` | release or attach the band |
| `j` / `l` | turn left / right ± 0.1 rad/s | `Ctrl-C` | end the simulator |
| `q` or `Ctrl-C` | exit: 2 s damping, then end | | |

Keys act at once, without Enter, in the terminal that has the focus. The controller enters FixStand by itself after its start checks; FixStand moves from the current pose to the default pose in 3 s. The exit is the way to stop the controller.

For controllers operated with the wireless remote of the robot, `g1_sim --gamepad` offers a [virtual gamepad](docs/user-guide.md#9-virtual-gamepad).

---

## Configuration

Both programs read `config/g1_23dof_p01.yaml`: joints, motor slots, gains, default pose, policy interface and timing. It is generated from the training environment; do not edit it by hand. To use other values, copy it and pass the copy with `--config`.

Main entries:

```text
policy.onnx, policy.input, policy.output, policy.obs, policy.act
policy.order, policy.history, policy.phase_period_s, policy.action_scale, policy.command
joints[].slot, q_default, kp, kd, effort, armature
timing.physics_dt, ctrl_dt, decimation, policy_dt, state_timeout
fsm.passive.kd, fsm.fixstand.duration_s, fsm.exit_damping_s
```

Details: [Configuration and policy](docs/configuration.md).

---

## Simulation Only

This repository does not run on a robot. `g1_ctrl` uses DDS domain 1 on the loopback interface, compiled in, so it cannot reach a robot. The onboard controller of the robot is developed in a separate repository; how the two differ is listed in [Architecture](docs/architecture.md#7-simulation-and-robot).

FixStand does not balance the robot, and Passive does not hold it up. There is no tilt or fall detection.

---

## Repository Structure

```text
sim/          g1_sim: physics, PD law, band, viewer, video, MuJoCo model
ctrl/         g1_ctrl: state machine, control and policy threads, observation, ONNX
common/       configuration loader, DDS messages and CRC, shared types
config/       configuration, training exports, validation protocol
assets/       robot meshes and URDF
tools/        dependency install, generators, log replay, validation
tests/        C++ and Python tests, seeded defects
docs/         documentation
```

## References and License

- Unitree Robotics: [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2), [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), [unitree_ros](https://github.com/unitreerobotics/unitree_ros), [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [ONNX Runtime](https://github.com/microsoft/onnxruntime)

Code and robot assets taken or adapted from other projects keep their licenses: see [THIRD_PARTY.md](THIRD_PARTY.md) and [`licenses/`](licenses/). No license has been chosen for the rest of this repository yet.

The earlier content of this repository (GOAT model, MuJoCo tutorials) is kept under the tag `legacy-mujoco`.
