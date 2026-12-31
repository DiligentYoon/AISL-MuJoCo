# Installation and Running

How to install, build and run the simulator and the controller. For a first run the [Quick Start](../README.md#quick-start) is enough.

## 1. Dependencies

Tested on Ubuntu 24.04, x86_64, g++ 13.3.0, CMake 3.28.3 (CMake 3.22 or newer is required). The install script does not support ARM computers.

```bash
tools/deps/install_deps.sh                       # needs network, no sudo
python3 -m venv ~/.local/g1-deps/venv
~/.local/g1-deps/venv/bin/pip install -r tools/deps/requirements-test.txt
```

| Dependency | Version | Location below `~/.local/g1-deps` | Used by |
|---|---|---|---|
| MuJoCo | 3.3.6 | `mujoco-3.3.6` | `g1_sim` |
| Unitree SDK2 with its CycloneDDS | commit `b7fec60` (2.0.0) | `unitree_sdk2` | both programs |
| ONNX Runtime (CPU) | 1.22.0 | `onnxruntime-linux-x64-1.22.0` | `g1_ctrl` |
| yaml-cpp | 0.8.0 | `yaml-cpp-0.8.0` | both programs |
| Eigen | 3.4.0 | `eigen-3.4.0` | version test only |
| Python environment | `mujoco==3.3.6`, numpy | `venv` | model tests |
| GLFW | 3.3.10 | `glfw-3.3.10` | viewer only |

The script checks the archives against sha256 values and the SDK against its commit. CMake never downloads anything. For another location, run `tools/deps/install_deps.sh <prefix>`, create the venv in `<prefix>/venv`, and configure with `cmake -DG1_DEPS=<prefix>`.

**Python packages for logs and validation.** `tools/replay_log.py` and the validation tools need numpy, PyYAML, onnxruntime and matplotlib (tested with 1.26.0, 6.0.2, 1.31.1, 3.10.3). By default the `python3` in `PATH` is used. To use the venv:

```bash
~/.local/g1-deps/venv/bin/pip install PyYAML onnxruntime matplotlib
cmake -S . -B build -DG1_REPLAY_PYTHON=$HOME/.local/g1-deps/venv/bin/python
```

## 2. Policy File

Trained policies are not published; ask the maintainers for one.

| File | Put it at | sha256 |
|---|---|---|
| trained policy | `policies/agent_92000.onnx` | `753b334b4b7640c3f8900e15a70d65bd9e369bbdddbccec369fd7b128e910067` |

Two policies share this file name; the sha256 tells which one fits the current [robot values](configuration.md#6-robot-version-and-policy). `g1_ctrl` does not start without a policy file. The folder `policies/` is ignored by git.

## 3. Build and Test

```bash
cmake -S . -B build
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

Our code builds without warnings. Without the policy file, `test_ort_runner`, `test_policy`, `test_ctrl_cli` and `test_replay_log` are reported as *Skipped*; without the Python packages, `test_replay_log` and `test_validation_metrics` are. The tests are described in [Validation and logging](validation.md#1-tests).

## 4. Viewer

```bash
tools/deps/install_glfw.sh                       # once; unpacks two Ubuntu 24.04 packages into the prefix, no sudo
cmake -S . -B build -DG1_VIEWER=ON
cmake --build build -j 8
./build/g1_sim --viewer ...                      # any of the runs below
```

The viewer needs an X11 display with OpenGL. It shows a **copy** of the simulation:

- Closing the window ends the simulator.
- Pause, reset and dragging in the window do not reach the physics; only the band keys do.
- The same build still runs headless without `--viewer`.

### Video

`--record FILE.mp4` saves a video of the run: 1280×720, 30 frames per simulated second, H.264. It opens no window and needs no display. `g1_sim` has the option when `libEGL.so.1` was found at build time; the recording needs an EGL driver with the surfaceless platform (NVIDIA and Mesa have it) and `ffmpeg` with the `libx264` encoder at run time. The camera follows the pelvis from the front left.

```bash
./build/g1_sim --init training --hold-until-cmd --record /tmp/g1_walk.mp4      # terminal 1
./build/g1_ctrl --command 0.5,0,0                                              # terminal 2
```

| Step | Where | Key | Expected |
|---|---|---|---|
| 1 | controller | – | `start checks passed, FixStand: moving to the default pose` |
| 2 | controller | `r` at once | `FixStand -> RL: user`; the robot walks. FixStand does not balance a robot without the band |
| 3 | controller | `w` `s` `j` `l` | the robot walks and turns |
| 4 | simulator | `Ctrl-C`, once | summary line, `rendering N video frames`, then `video /tmp/g1_walk.mp4: N frames, … s at 30 fps` |
| 5 | controller | `q` | the controller ends |

Ending the simulator before the controller keeps the robot's fall out of the video. During the run the simulator only copies the pose of each frame; the frames are rendered after the run, which takes a while, about 0.1 s per frame without a GPU. A second `Ctrl-C` while rendering ends `g1_sim` and ffmpeg at once, without a usable video. Without a GPU, Mesa's software renderer can draw dark streaks on the floor. A GIF: `ffmpeg -i /tmp/g1_walk.mp4 -vf "fps=15,scale=640:-1" /tmp/g1_walk.gif`.

## 5. Run the Policy Alone

The robot stands in the training initial pose, and the physics wait for the first command of the controller.

```bash
./build/g1_sim --init training --hold-until-cmd                     # terminal 1
./build/g1_ctrl --command 0.5,0,0 --log /tmp/g1_ctrl.csv            # terminal 2
```

| Step | Key | Expected output of `g1_ctrl` |
|---|---|---|
| 1 | – | after about 2 s: `start checks passed, FixStand: moving to the default pose` |
| 2 | `r` | `FixStand -> RL: user`; the robot walks |
| 3 | `w` `s` `j` `l` | `command vx … vy … wz …` |
| 4 | `q` | `exit requested: damping, then stop`, `RL -> Passive: exit`, after 2 s `exit sequence complete; publishing stopped`; the robot sinks to the floor |
| 5 | `Ctrl-C` in terminal 1 | the simulator prints its summary |

**A command schedule** replaces the fixed command. Lines `t,vx,vy,wz`; `t` is the time in seconds since RL entry, starting at 0 and increasing:

```bash
printf '0,0,0,0\n3,0.5,0,0\n8,1.0,0,0.5\n13,0,0,0\n' > /tmp/schedule.csv
./build/g1_ctrl --command-schedule /tmp/schedule.csv
```

## 6. Run the Deployment Procedure

The order of events of a deployment on the robot: hanging, standing pose, policy, release, exit. A virtual elastic band takes the place of the gantry.

```bash
./build/g1_sim --band on                         # terminal 1
./build/g1_ctrl                                  # terminal 2
```

| Step | Where | Key | Expected |
|---|---|---|---|
| 1 | controller | – | after about 2 s `start checks passed, FixStand: moving to the default pose`; wait at least 3 s |
| 2 | simulator | `8` × 12 | band length 1.2 m: the feet touch the floor, the band still carries part of the weight |
| 3 | controller | `r` | `FixStand -> RL: user`; the robot steps in place |
| 4 | simulator | `9` | `band released` |
| 5 | controller | `w` `s` `j` `l` | the robot walks |
| 6 | controller | back to zero velocity, then `q` | `RL -> Passive: exit`; after 2 s of damping the controller ends with code 0; the robot sinks to the floor |
| 7 | simulator | `Ctrl-C` | summary line |

With a band longer than about 1.2 m the unsupported FixStand pose can lean forward, because FixStand does not balance. Go to RL soon after touch-down.

## 7. Controller Keys

| Key | Action |
|---|---|
| `r` | RL, from FixStand (also during its 3 s interpolation) |
| `f` | FixStand, from Passive or RL (from the current pose; FixStand does not balance) |
| `w` / `s` | vx ± 0.1 m/s |
| `j` / `l` | wz ± 0.1 rad/s (left / right) |
| `q` or `Ctrl-C` | exit: 2 s of damping, then end |

Keys act without Enter. Keys pressed during the 2 s of start checks are ignored, except `q`. Velocity keys stop at the limits of the training range and are ignored while a schedule is active. If the terminal closes without a signal, the controller keeps running with its last command; end it with `q`, `Ctrl-C` or a signal.

## 8. Simulator Keys

With `--band on`, in the simulator terminal or the viewer window:

| Key | Action |
|---|---|
| `7` | shorten the band 0.1 m (lift) |
| `8` | lengthen the band 0.1 m (lower) |
| `9` | release or attach the band |
| `↑` / `↓` | as `7` / `8`, viewer window only |
| `Ctrl-C` | end the simulator, terminal only |

## 9. Virtual Gamepad

For controllers operated with the wireless remote of the robot. `g1_sim --gamepad` turns keys of the simulator terminal (not of the viewer window) into the 40-byte remote packet in `LowState.wireless_remote`, as the robot sends it. Without the option these bytes are zero. `g1_ctrl` of this repository does not use them.

| Key | Remote | | Key | Remote |
|---|---|---|---|---|
| `f` | L2 + Up for 0.1 s | | `w` / `s` | left stick 1/15 forward / back |
| `r` | R1 + X for 0.1 s | | `a` / `d` | right stick 1/10 left / right |
| space | L2 + F1 + B for 0.1 s | | `c` | both sticks to the centre |
| `q` | Select for 0.1 s | | | |

Buttons typed in quick succession are pressed one after the other; space and `q` go first and cancel waiting `f` and `r`. The sticks stay where they were put. The simulator only sends the packet; it does not emulate the robot's own emergency stop.

## 10. Command-Line Options

Either program prints its options for an unknown one, e.g. `./build/g1_sim --help`.

| `g1_sim` | |
|---|---|
| `--viewer` | MuJoCo window, only in a build with `-DG1_VIEWER=ON` |
| `--record FILE.mp4` | [video](#video) of the run; not together with `--viewer` |
| `--init training` | training initial pose (default) |
| `--init-state FILE` | one line `qpos,qvel` (59 numbers, MuJoCo order) |
| `--hold-until-cmd` | physics frozen, `LowState` published, until the first valid `LowCmd` |
| `--band on\|off` | virtual elastic band |
| `--band-schedule FILE` | lines `t,length` or `t,release` (simulation time in s, length in m); implies `--band on` |
| `--gamepad` | keys of the terminal operate the [virtual gamepad](#9-virtual-gamepad) |
| `--duration SECONDS` | end after this wall-clock time |
| `--log FILE`, `--config FILE`, `--scene FILE` | log, configuration, MuJoCo scene |

| `g1_ctrl` | |
|---|---|
| `--command VX,VY,WZ` | initial velocity command (default 0,0,0); values outside the training range are refused |
| `--command-schedule FILE` | lines `t,vx,vy,wz`, first `t` 0, then increasing; not together with `--command` |
| `--config FILE` | configuration |
| `--log FILE` | log of every policy step, written at exit |

Exit codes: [Troubleshooting](troubleshooting.md#2-exit-codes-of-g1_ctrl).
