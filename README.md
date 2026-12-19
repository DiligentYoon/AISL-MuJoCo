# AISL-MuJoCo

**Test a reinforcement-learning locomotion policy for the Unitree G1 in MuJoCo, through the same SDK2 / DDS interface that the real robot uses.**

<p align="center">
  <img src="docs/images/g1_walking.png" width="560" alt="Unitree G1 walking in the MuJoCo viewer under the control of an ONNX policy">
  <br><em>An ONNX policy walking the G1 in <code>g1_sim --viewer</code> (cropped screenshot of a real run).</em>
</p>

[Overview](#1-overview) · [Features](#2-key-features) · [How it works](#3-architecture) · [Install and run](#4-installation-and-quick-start) · [Controls](#5-controls) · [Your own policy](#6-using-your-own-policy) · [Documentation](#7-documentation) · [References and license](#8-references-and-license)

## 1. Overview

AISL-MuJoCo is a **simulation and pre-deployment verification platform** for the Unitree G1 (23 degrees of freedom). You train a policy elsewhere, for example in Isaac Lab, export it to ONNX, and check here that it still works

- in another physics engine (Sim2Sim), and
- behind the messages, rates and start-up procedure of a real deployment.

It is more than a MuJoCo scene: the simulator behaves like a robot on the network. The controller is a separate program that only sees `LowState` messages and only answers with `LowCmd` messages.

| | Status |
|---|---|
| Sim2Sim with the project's walking policy | passed its own [validation protocol](docs/validation.md#sim2sim-validation) at `v0.1.0-sim2sim` |
| Current robot model | newer hip-pitch motors, with a policy trained for them; only a [reduced version](docs/validation.md#what-has-been-run) of the protocol was run. [Details](docs/configuration.md#robot-version-and-policy) |
| Commands of both policies | forward 0–1.5 m/s, turning ±1 rad/s |
| Real robot | **not supported here.** `g1_ctrl` runs in simulation only; it follows the onboard controller of the robot, which is developed in a separate repository. [Differences](docs/architecture.md#simulation-and-robot) |

## 2. Key Features

- **Unitree G1, 23-DoF** model with explicit PD control and torque limits at 500 Hz
- **SDK2-compatible communication**: `LowState` / `LowCmd` (`unitree_hg`) over CycloneDDS, with CRC and validity checks
- **ONNX policies** at 100 Hz, with observation history, on the CPU; each target is sent in five consecutive 500 Hz commands
- **One configuration file** for joints, gains, policy interface and timing
- **State machine** of the onboard controller: start checks, FixStand, RL on request, damping on a fault and at the exit
- **Headless or interactive**: runs without a display, or with MuJoCo's own viewer
- **Two kinds of tests**: the policy alone, or the complete procedure with the robot hanging on a virtual band
- **Logs and evaluation tools**, including an independent recomputation of every policy step

Not included: joystick input, pushes, uneven terrain, sensor noise, parameter variation, fall recovery.

## 3. Architecture

Two programs run side by side and exchange the messages of the real robot:

```mermaid
flowchart LR
  KEY["Keyboard or<br/>velocity command"] --> OBS
  subgraph CTRL["g1_ctrl (controller)"]
    OBS["Observation<br/>and history"] --> NET["ONNX policy<br/>100 Hz"]
    NET --> CMD["State machine,<br/>joint targets and gains<br/>500 Hz"]
  end
  subgraph SIM["g1_sim (simulated robot)"]
    PD["PD control<br/>with torque limits"] --> PHY["MuJoCo physics<br/>500 Hz"]
    PHY --> SEN["Joint encoders<br/>and IMU"]
  end
  CMD -->|"LowCmd (DDS)"| PD
  SEN -->|"LowState (DDS)"| OBS
```

On the robot, motor drivers and sensors take the place of `g1_sim`; topics and message types stay the same. There is no lockstep: both programs run in real time, so communication delay and timing are part of the test. The simulator uses DDS domain 1 on the loopback interface only, so it cannot reach a robot.

Threads, state machine, fault conditions and the exact observation are in [docs/architecture.md](docs/architecture.md).

## 4. Installation and Quick Start

Tested on Ubuntu 24.04 (x86_64) with g++ 13.3 and CMake 3.28. You need g++, CMake, git, curl and `python3-venv`; nothing below uses `sudo`.

**1. Clone**

```bash
git clone https://github.com/DiligentYoon/AISL-MuJoCo.git
cd AISL-MuJoCo
```

**2. Install the dependencies** into `~/.local/g1-deps` (MuJoCo, Unitree SDK2, ONNX Runtime, yaml-cpp, Eigen at fixed versions)

```bash
tools/deps/install_deps.sh
python3 -m venv ~/.local/g1-deps/venv
~/.local/g1-deps/venv/bin/pip install -r tools/deps/requirements-test.txt
```

**3. Add a policy.** Trained policies are **not part of this repository**, and `g1_ctrl` does not start without one. Ask the maintainers for `agent_92000.onnx` (two versions have this name; the [sha256](docs/user-guide.md#files-that-are-not-in-this-repository) tells which one fits; the controller does not check it), or [use your own](#6-using-your-own-policy).

```bash
mkdir -p policies && cp /path/to/agent_92000.onnx policies/
```

**4. Build**

```bash
cmake -S . -B build
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

Tests that need files you do not have are reported as *Skipped*.

Open two terminals in the repository folder for the next steps. Run only one simulator and one controller at a time.

**5. Start the simulator** (terminal 1). The robot waits in its initial pose for the first command.

```bash
./build/g1_sim --init training --hold-until-cmd
```

**6. Start the controller** (terminal 2)

```bash
./build/g1_ctrl --command 0.5,0,0
```

After about 2 s of start checks the controller prints `start checks passed, FixStand` and holds the robot in the standing pose. Press `r`: the robot walks forward; the commanded speed is 0.5 m/s. With your own policy, add `--config config/my_policy.yaml`.

**7. Drive and exit.** Change the speed with `w` `s` `j` `l`. Press `q` to exit: the controller switches to damping and ends after 2 s. The robot sinks to the floor, which is expected. End the simulator with `Ctrl-C`.

**With a window** (needs X11 and OpenGL):

```bash
tools/deps/install_glfw.sh
cmake -S . -B build -DG1_VIEWER=ON
cmake --build build -j 8
./build/g1_sim --viewer --init training --hold-until-cmd
```

**The full deployment procedure**, with the robot hanging on a band, standing up, walking and stopping, is described step by step in the [user guide](docs/user-guide.md#rehearse-the-deployment-procedure).

## 5. Controls

Keys act at once, without Enter, in the terminal that has the focus.

| Controller (`g1_ctrl`) | | Simulator (`g1_sim --band on`) | |
|---|---|---|---|
| `r` | RL: start the policy (from FixStand) | `7` | lift the robot (shorten the band) |
| `f` | FixStand: back to the standing pose (from damping) | `8` | lower the robot (lengthen the band) |
| `w` / `s` | forward speed ± 0.1 m/s | `9` | release or attach the band |
| `j` / `l` | turn left / right, ± 0.1 rad/s | `Ctrl-C` | end the simulator |
| `q` | exit: damping for 2 s, then end | | |

The controller enters FixStand by itself after its start checks. There is no stop key: the exit is the way to stop.

`7`, `8` and `9` also work in the viewer window. For controllers that are operated with the wireless remote of the robot, `g1_sim --gamepad` offers a [virtual gamepad](docs/user-guide.md#virtual-gamepad).

## 6. Using Your Own Policy

If your policy was trained with the same [observation and action](docs/architecture.md#policy-interface), joint order, gains and default pose as ours, only the file changes. Equal tensor sizes (546 in, 23 out) alone are not enough.

```bash
cp config/g1_23dof_p01.yaml config/my_policy.yaml
# edit in config/my_policy.yaml: policy.onnx
./build/g1_ctrl --config config/my_policy.yaml
```

Other gains, default pose or joint order, or a different observation: see [Configuration and policy replacement](docs/configuration.md).

## 7. Documentation

| Document | Content |
|---|---|
| [User guide](docs/user-guide.md) | dependencies and versions, files you need, viewer, both test procedures, all options |
| [Architecture](docs/architecture.md) | programs, threads, rates, DDS, state machine, observation and action, source map, differences to the robot |
| [Configuration and policy replacement](docs/configuration.md) | configuration file, joint table, policy check, new policies, model generation |
| [Validation and logging](docs/validation.md) | tests, log files, validation protocol, known limitations, what has and has not been run |
| [Troubleshooting](docs/troubleshooting.md) | messages, causes, exit codes |

## 8. References and License

- Unitree Robotics: [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2), [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), [unitree_ros](https://github.com/unitreerobotics/unitree_ros), [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [ONNX Runtime](https://github.com/microsoft/onnxruntime)

Code and robot assets taken or adapted from other projects keep their licenses: see [THIRD_PARTY.md](THIRD_PARTY.md) and [`licenses/`](licenses/). No license has been chosen for the rest of this repository yet.

The earlier content of this repository (GOAT model, MuJoCo tutorials) is in the history up to commit `1dc6a99`, tag `legacy-mujoco`.
