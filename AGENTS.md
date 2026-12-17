# AGENTS.md — rules for coding agents

Simulation and pre-deployment verification platform for the Unitree G1 (23-DoF, `mode_machine` 10), C++17 / CMake: the MuJoCo simulator `g1_sim` and the controller `g1_ctrl`, connected by the SDK2 / DDS messages of the real robot. Start with `README.md`; details are in `docs/`.

The hardware mode in `g1_ctrl` is untested and not developed here; operation on a robot belongs to a separate repository.

## Hard boundaries
- **Agents never run the hardware path.** Never start `g1_ctrl --mode hw`, not on loopback and not in a copy either; never touch the robot network, acquire control of the robot or send commands to it. People do all hardware steps. The only `--mode hw` command lines in this repository are the refusal cases of `tests/cpp/test_ctrl_cli.cpp`: each one ends in the argument parser, before any network is opened. Add no others.
- Simulation uses DDS domain **1** on **`lo`** only, as compiled constants. Hardware uses domain **0** on an explicitly named interface. Do not weaken the command-line checks that keep them apart, also not in seeded defects.
- Run simulator and controller under `timeout -k 5 <s>`, one pair at a time. Stop only processes you started.
- No `sudo`. Ask before installing anything, opening a window, or pushing.
- `refs/` (ignored by git) may hold clones of other projects for reading. Never build or run anything in it. Code taken from elsewhere is recorded in `THIRD_PARTY.md` with source, commit and license.

## Values
- The training environment is the source of truth for gains, limits, default pose, action scale, observation order and rates: `config/source/` → generators in `tools/` → `config/g1_23dof_p01.yaml`, `sim/model/`. Do not tune them or edit generated files by hand.
- The rate of the PD loop inside the robot is unconfirmed. Do not assume 500 Hz.
- Report what was not run as NOT RUN. Never relax a test tolerance or a criterion in `config/validation/` to make a run pass.

## Not for this public repository
Trained policies, recorded training samples, raw logs, unpublished results, credentials, personal paths.

## Build and test
```bash
cmake -S . -B build && cmake --build build -j 8      # our code must build without warnings
ctest --test-dir build --output-on-failure
```
