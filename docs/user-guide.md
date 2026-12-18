# User guide

Installation details, the files you need, and the two ways to run a test. For a first run, the [README](../README.md#4-installation-and-quick-start) is enough.

- [Dependencies](#dependencies) · [Files that are not in this repository](#files-that-are-not-in-this-repository) · [Viewer](#viewer)
- [Test the policy alone](#test-the-policy-alone) · [Rehearse the deployment procedure](#rehearse-the-deployment-procedure) · [Keys](#keys) · [Command-line options](#command-line-options)

## Dependencies

Verified on Ubuntu 24.04, x86_64, g++ 13.3.0, CMake 3.28.3 (CMake 3.22 or newer is required). ARM computers are not supported by the install script.

| Dependency | Version | Location below `~/.local/g1-deps` | Used by |
|---|---|---|---|
| MuJoCo | 3.3.6 | `mujoco-3.3.6` | `g1_sim` |
| Unitree SDK2 with its CycloneDDS | commit `b7fec60` (2.0.0) | `unitree_sdk2` | both programs |
| ONNX Runtime (CPU) | 1.22.0 | `onnxruntime-linux-x64-1.22.0` | `g1_ctrl` |
| yaml-cpp | 0.8.0 | `yaml-cpp-0.8.0` | both programs |
| Eigen | 3.4.0 | `eigen-3.4.0` | version test only |
| Python environment | `mujoco==3.3.6`, numpy | `venv` | model tests |
| GLFW | 3.3.10 | `glfw-3.3.10` | viewer only |

`tools/deps/install_deps.sh` needs network but no `sudo`. It checks the archives against sha256 values and the SDK against its commit; the Python packages are checked only against versions. CMake never downloads anything.

**Another location:** `tools/deps/install_deps.sh <prefix>`, the venv in `<prefix>/venv`, and later `cmake -DG1_DEPS=<prefix>`.

**Python packages for logs and evaluation.** `tools/replay_log.py` and the evaluation need numpy, PyYAML, onnxruntime and matplotlib (verified with 1.26.0, 6.0.2, 1.31.1, 3.10.3). By default the `python3` in `PATH` is used. Without the packages, `test_replay_log` and `test_validation_metrics` are reported as *Skipped*. To put them into the venv instead:

```bash
~/.local/g1-deps/venv/bin/pip install PyYAML onnxruntime matplotlib
cmake -S . -B build -DG1_REPLAY_PYTHON=$HOME/.local/g1-deps/venv/bin/python
```

## Files that are not in this repository

Trained policies and recorded training data are not published. Ask the maintainers for them.

| File | Put it at | Needed for | sha256 |
|---|---|---|---|
| trained policy | `policies/agent_92000.onnx` | `g1_ctrl`; tests `test_ort_runner`, `test_policy`, `test_ctrl_cli`, `test_replay_log` | `753b334b4b7640c3f8900e15a70d65bd9e369bbdddbccec369fd7b128e910067` |
| recorded training samples | `tests/data/o2_samples.bin` | only `test_ort_runner`, `test_policy` | `6287eba55ebbd5f3c7cbb8f2c278d0560e0042d517e6cf47075d02a064f14e47` |

Both belong to the current [robot values](configuration.md#robot-version-and-policy); the tag `v0.1.0-sim2sim` needs its own pair, with the same file names. `g1_ctrl` does not start without a policy file, and it refuses a file whose hash differs from the configuration. Everything else builds and runs without these files; tests that need them are reported as *Skipped*, not as passed. Both folders are ignored by git.

## Viewer

```bash
tools/deps/install_glfw.sh                     # once; unpacks two Ubuntu 24.04 packages into the prefix, no sudo
cmake -S . -B build -DG1_VIEWER=ON
cmake --build build -j 8
```

The viewer needs an X11 display with OpenGL. `g1_sim --viewer` opens MuJoCo's own `simulate` window on a **copy** of the state:

- Closing the window ends the simulator.
- Pause, reset, dragging and the other controls of the window do **not** reach the physics. Only the band keys do.
- Dropping a model file on the window has no effect.
- The same build still runs headless without `--viewer`.

## Before you start a run

Open two terminals in the repository folder, after the build and with the policy file in place. Run only **one simulator and one controller at a time**: the DDS domain is fixed.

## Test the policy alone

The robot stands in the training initial pose and the physics wait for the first command. The controller goes straight to the policy.

```bash
./build/g1_sim --init training --hold-until-cmd                  # terminal 1; add --viewer for a window
./build/g1_ctrl --mode sim --entry rl --command 0.5,0,0 --log /tmp/g1_ctrl.csv      # terminal 2
```

1. Wait for `g1_ctrl: receiving LowState`: valid states are arriving from the simulator.
2. Press `a`: `IDLE -> RL`, the robot walks.
3. Change the velocity with `w` `s` `j` `l`.
4. Press `q`: 2 s of damping, then the controller ends. The robot sinks to the floor; that is expected.
5. `Ctrl-C` in terminal 1.

**A command schedule** instead of a fixed command. The time is in seconds of policy steps (0.01 s each) since RL entry; it starts at 0 and increases:

```bash
printf '0,0,0,0\n3,0.5,0,0\n8,1.0,0,0.5\n13,0,0,0\n' > /tmp/schedule.csv      # t,vx,vy,wz
./build/g1_ctrl --mode sim --entry rl --command-schedule /tmp/schedule.csv
```

## Rehearse the deployment procedure

This is the order of events planned for a real robot: hanging, damping, standing pose, policy, release, stop. In the simulator a virtual elastic band takes the place of the gantry.

```bash
./build/g1_sim --band on                                         # terminal 1; add --viewer for a window
./build/g1_ctrl --mode sim                                       # terminal 2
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

## Keys

| Controller terminal | | Simulator terminal or viewer window (`--band on`) | |
|---|---|---|---|
| `a` | arm: leave IDLE | `7` | shorten the band 0.1 m (lift) |
| `f` | FixStand | `8` | lengthen the band 0.1 m (lower) |
| `r` | RL | `9` | release / attach the band |
| space | stop → Passive | `Ctrl-C` (terminal only) | end the simulator |
| `q` or `Ctrl-C` | armed: 2 s damping, then exit; in IDLE: exit at once | `↑` / `↓` (window only) | as `7` / `8` |
| `w` / `s` | vx ± 0.1 m/s | | |
| `j` / `l` | wz ± 0.1 rad/s (left / right) | | |

Keys act without Enter. Velocity keys stop at the limits of the training range and are ignored while a schedule is active.

### Virtual gamepad

For a controller that is operated with the wireless remote of the robot. `g1_sim --gamepad` turns keys of the simulator terminal (not of the viewer window) into the 40-byte remote packet in `LowState.wireless_remote`, as the robot sends it. Without the option these bytes are zero. The `g1_ctrl` of this repository does not use them in simulation.

| Key | Remote | | Key | Remote |
|---|---|---|---|---|
| `f` | L2 + Up for 0.1 s | | `w` / `s` | left stick 1/15 forward / back |
| `r` | R1 + X for 0.1 s | | `a` / `d` | right stick 1/10 left / right |
| space | emergency stop button (L2 + F1 + B) for 0.1 s | | `c` | both sticks to the centre |
| `q` | Select for 0.1 s | | | |

Buttons typed in quick succession are pressed one after the other; space and `q` go first and cancel waiting `f` and `r`. The sticks stay where they were put. With a controller that maps the full stick to the training range of the P01 policy, one key is 0.1 m/s or 0.1 rad/s.

## Command-line options

Either program prints its options when it meets an unknown one, e.g. `./build/g1_sim --help`.

| `g1_sim` | |
|---|---|
| `--viewer` | MuJoCo window, only in a build with `-DG1_VIEWER=ON` |
| `--init training` | training initial pose (default) |
| `--init-state FILE` | one line `qpos,qvel` (59 numbers, MuJoCo order) |
| `--hold-until-cmd` | physics frozen, `LowState` published, until the first valid `LowCmd` |
| `--band on\|off` | virtual elastic band |
| `--gamepad` | keys of the terminal operate a [virtual gamepad](#virtual-gamepad) |
| `--band-schedule FILE` | lines `t,length` or `t,release` (simulation time in s, length in m); implies `--band on` |
| `--duration SECONDS` | end after this wall-clock time |
| `--log FILE`, `--config FILE`, `--scene FILE` | log, configuration, MuJoCo scene |

| `g1_ctrl` | |
|---|---|
| `--mode sim` | simulation; DDS domain 1 on `lo`, fixed. The other mode, `hw`, is [untested](architecture.md#hardware-mode-untested) |
| `--entry passive\|rl` | state entered by `a`; `rl` only in simulation |
| `--command VX,VY,WZ` | initial velocity command (default 0,0,0); values outside the training range are refused |
| `--command-schedule FILE` | lines `t,vx,vy,wz`, first `t` 0, then increasing; not together with `--command` |
| `--config FILE`, `--log FILE` | configuration, log of every policy step (written at exit) |

Exit codes are listed in [Troubleshooting](troubleshooting.md#exit-codes-of-g1_ctrl).
