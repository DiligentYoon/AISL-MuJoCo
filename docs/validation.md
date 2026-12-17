# Validation and logging

- [Tests](#tests) · [Logs](#logs) · [Sim2Sim validation](#sim2sim-validation) · [Known limitations](#known-limitations) · [What has been run](#what-has-been-run)

## Tests

`ctest --test-dir build --output-on-failure` (about 75 s; opens DDS on domain 1 / `lo`, so stop other simulators first). Seeded defects, about 10 minutes for all groups: `python3 -I -B tests/mutants.py [fsm|ctrl|io|policy|dep009]`.

| Test | Checks | Needs |
|---|---|---|
| `test_versions` | pinned libraries link and load | |
| `test_config` | configuration loader, refusal of wrong entries | |
| `test_physics` | time step, PD law and saturation, sensor values, band | |
| `test_state_io` | CRC, admission of messages, motor slots | |
| `test_fsm` | every transition and fault, with synthetic time | |
| `test_sim_loopback`, `test_ctrl_loopback` | simulator and controller threads over real DDS | |
| `test_ort_runner`, `test_policy` | against recorded training data: inference and observation (limit 1e-5), joint targets (1e-6 rad), complete policy with its own action history (1e-4) | policy, samples |
| `test_ctrl_cli` | command line, keys, a run with the real policy | policy |
| `test_replay_log` | independent recomputation of that run | policy, Python packages |
| `test_validation_metrics` | the evaluation on synthetic logs with known answers | Python packages |
| `test_dep002_python` | robot model and configuration against URDF and training values | the Python environment `venv` |

A test whose policy, samples or replay packages are missing is reported as *Skipped*, never as passed. Without the environment `venv`, `test_dep002_python` fails. See [files](user-guide.md#files-that-are-not-in-this-repository) and [packages](user-guide.md#dependencies).

## Logs

Both are CSV with a header line.

| | Rows | Content |
|---|---|---|
| `g1_sim --log FILE` | 100 Hz | tick, time, base pose and velocity (world; angular: body), band, contact forces, `q_ dq_ tau_` and the applied `qcmd_ kp_` of every joint |
| `g1_ctrl --log FILE` | every policy step, written at exit | command, LowState tick, IMU, `q_ dq_ target_`, raw actions, clock, state age, step duration |
| `g1_ctrl` output | | state transitions with time and tick; at exit the timing of all loops |

`tick` is the physics step counter in both files. The simulator logs every 5th step, the controller the step of the state it used: a controller tick need not have a row in the simulator log, and can appear twice. `python3 -I tools/replay_log.py LOG.csv` recomputes every observation, action and target of a controller log without the C++ code.

## Sim2Sim validation

The protocol was passed at `v0.1.0-sim2sim`. For the [current robot values and their policy](configuration.md#robot-version-and-policy) only a reduced version was run: phase A with 3 of the 10 initial states, phase B complete.

The protocol (`config/validation/dep009_protocol.json`) was fixed before the runs; the definitions are at the top of `tools/validation/analyze_sim2sim.py`.

```bash
R=~/g1-sim2sim-runs
python3 -I tools/validation/run_sim2sim.py --phase A --out $R/A       # 100 episodes, about 42 min
python3 -I tools/validation/run_sim2sim.py --phase B --out $R/B       # 5 episodes, about 4 min
python3 -I tools/validation/analyze_sim2sim.py $R/A $R/A_report       # REPORT.md, episodes.csv, plots
python3 -I tools/validation/analyze_sim2sim.py $R/B $R/B_report
```

The runner uses the programs in `build/` of the same checkout and the default configuration, so the policy file must be in `policies/`. `python3` needs the [Python packages](user-guide.md#dependencies); if they are in the venv, use its `python` for the evaluation.

The runner needs a clean commit (`--allow-dirty` marks the run as exploration); output directories must not exist yet. A short check is `--commands 4 --seeds 0` (the evaluation then reports an incomplete run).

| Criterion, every single episode | Limit |
|---|---|
| Success rate | 100 % |
| RMSE of vx, vy [m/s], wz [rad/s] | 0.20, 0.15, 0.25 |
| Maximum base tilt | 30° |
| Falls | 0 |
| NaN/Inf, controller faults, unexpected transitions | 0 |

Controller faults include refused requests, rejected messages, failed writes and an exit code other than 0. An episode also fails if its logs are incomplete or show that the planned command, initial state or procedure was not followed.

Phase A tests the policy: 10 commands (vx 0–1.5 m/s, wz −1…1 rad/s) × 10 perturbed initial states, 20 s each. RMSE counts from 3 s on, tilt and falls over the whole episode. Phase B tests the full [deployment procedure](user-guide.md#rehearse-the-deployment-procedure), 5 times with different velocities. RMSE counts from 3 s after the full command is reached to the last policy step with the full command; the steps back to zero are not part of it. Tilt and falls count from the start, hanging included, to the user stop. A fall is base height ≤ 0.3 m together with a net normal contact force > 1 N on a non-ankle body within the last 3 physics steps. Measured results are not published here.

## Known limitations

- Nominal model, flat floor, no pushes, no sensor noise: passing the protocol shows that the deployment chain works, not robustness, and says nothing about hardware safety.
- The repetitions differ only in the initial state, so they mainly test the start.
- The evaluation reports joint-torque saturation but sets no limit for it, and it does not judge contact between links of the robot. Check both for your policy before any hardware test: `tau_…` columns of the simulator log, and `tools/validation/contact_bodies.py`, which lists the contacts found in the logged 100 Hz states of a phase A run (samples, not a complete record).
- FixStand does not balance, and Passive does not hold the robot up.
- Physics engine differences to training are accepted and not compensated, see [Architecture](architecture.md#simulator).

## What has been run

On 2026-12-16, on one Ubuntu 24.04 workstation, with the first version of this repository (`8a0299d`) unless noted. Later changes to the documentation did not touch the programs.

| Commands | Status |
|---|---|
| Build and `ctest` from a fresh clone without the two [unpublished files](user-guide.md#files-that-are-not-in-this-repository); dependencies, also the optional Python packages, already installed | run: 9 tests pass, 4 are skipped |
| Build and `ctest` with both files; build with the viewer | run: 13/13 tests pass; the viewer build compiles |
| Both test procedures of the user guide and the schedule, without `--viewer`; policy replacement A with a copy of the same policy file | run in pseudo-terminals with the listed keys |
| Validation runner, 3 episodes of phase A and 1 of phase B; `replay_log.py` on them | run to the end; a functional check, not a validation |
| Policy replacement B, generators with other output paths | run with the committed specification: output identical to the committed files |
| `install_deps.sh` and the Python environment | run once when this workstation was set up; **not** tried on a second machine |
| Optional packages in the venv | **not run**; the packages of another Python environment were used |
| `install_glfw.sh`, viewer build, both test procedures with `--viewer` | run on an X11 display before the move to this repository; source of the viewer unchanged |
| Validation runner and evaluation over the full protocol | run before the move to this repository; not repeated |
| Current [robot values](configuration.md#robot-version-and-policy): clean build and `ctest` with both files | run: 13/13 tests pass |
| Current robot values with the policy of `v0.1.0-sim2sim`: runner, 8 episodes of phase A and 2 of phase B | run; a cross-configuration check, **not** a validation; results are not published |
| Current robot values and their policy (`ad6aa14`): clean build and `ctest` with both files | run: 13/13 tests pass |
| Same: phase A with all 10 commands and initial states 0–2 (30 of 100 episodes, `--seeds 0,1,2`), phase B complete (5 episodes), `replay_log.py` on all 35 | run; reduced, **not** the full protocol; results are not published |
| Same: full phase A | **not completed**: a first run was stopped after 8 episodes to save time and is not evaluated; the 30 episodes above are a new run. The other 70 episodes are not validated |
| `mode_machine` 10 in the messages (`454b4e2`, 2026-12-17): clean build and `ctest` with both files; 1 episode of phase A, 1 of phase B, `replay_log.py` on both | run: 13/13 tests pass, no message rejected; a functional check, not a validation |
| Policy replacement B and C with another policy | **not run** |
| Hardware mode, anything on a robot | **not run** |
