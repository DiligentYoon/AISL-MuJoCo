# Validation and Logging

## 1. Tests

```bash
ctest --test-dir build --output-on-failure       # about 1-2 min; uses DDS domain 1 on lo: stop other simulators first
```

| Test | Checks | Needs |
|---|---|---|
| `test_versions` | pinned libraries link and load | |
| `test_config` | configuration loader, refusal of wrong entries | |
| `test_physics` | time step, PD law and saturation, sensor values, band | |
| `test_state_io` | CRC, admission of messages, motor slots | |
| `test_fsm` | start checks, every transition and fault, with synthetic time | |
| `test_sim_loopback`, `test_ctrl_loopback` | simulator and controller threads over real DDS: 500 Hz commands, about five commands per policy target, faults, start refusals | |
| `test_ort_runner`, `test_policy` | tensor checks of the ONNX file, inference; observation layout, history and reset, action → joint target | policy |
| `test_ctrl_cli` | command line, keys, a run with the real policy | policy |
| `test_replay_log` | independent recomputation of that run | policy, Python packages |
| `test_validation_metrics` | the validation analysis on synthetic logs with known answers | Python packages |
| `test_dep002_python` | robot model and configuration against URDF and training values | the venv |

A test whose policy or Python packages are missing is reported as *Skipped*, never as passed. Without the venv, `test_dep002_python` fails.

**Seeded defects** check that the tests find deliberate errors. All of them take about 15 minutes; a part of a defect name or a test name selects some:

```bash
python3 -I -B tests/mutants.py [name part | test name]
```

## 2. Logs

| | Rows | Content |
|---|---|---|
| `g1_sim --log FILE` | 100 Hz | tick, time, base pose and velocity (world; angular: body), band, contact forces, `q_ dq_ tau_` and the applied `qcmd_ kp_` of every joint |
| `g1_ctrl --log FILE` | every policy step, written at exit | command, LowState tick, IMU, `q_ dq_ target_`, raw actions, clock, state age, step duration |
| `g1_ctrl` output | | mode transitions with time and tick; at exit the timing of all loops |

Both logs are CSV with a header line. `tick` is the physics step counter in both: the simulator logs every 5th step, the controller the step of the state it used.

To recompute every observation, action and target of a controller log without the C++ code:

```bash
python3 -I tools/replay_log.py /tmp/g1_ctrl.csv
```

## 3. Sim2Sim Validation

The validation runs the [deployment procedure](user-guide.md#6-run-the-deployment-procedure) five times with different velocity commands, records both programs and judges every episode against the protocol `config/validation/dep009_protocol.json`.

```bash
R=~/g1-sim2sim-runs
python3 -I tools/validation/run_sim2sim.py --out $R/B                 # 5 episodes, about 3 min
python3 -I tools/validation/analyze_sim2sim.py $R/B $R/B_report       # REPORT.md, episodes.csv, plots
```

- The runner uses the programs in `build/` and the default configuration, so the policy must be in `policies/`. Use the Python with the [packages](user-guide.md#1-dependencies) for the analysis.
- A formal run needs a clean commit; `--allow-dirty` marks the run as exploration. Output directories must not exist yet.
- A short check: `--commands 4 --seeds 0` (the analysis then reports an incomplete run).

Each episode: start checks, FixStand while the robot hangs, band lowered, RL, band released, the velocity command for 11 s, back to zero, exit.

| Criterion, every single episode | Limit |
|---|---|
| Success rate | 100 % |
| RMSE of vx, vy [m/s], wz [rad/s] | 0.20, 0.15, 0.25 |
| Maximum base tilt | 30° |
| Falls | 0 |
| NaN/Inf, controller faults, unexpected transitions | 0 |

- RMSE counts from 3 s after the full command is reached to the last policy step with it.
- Tilt and falls count from the start, hanging included, to the exit.
- A fall is a base height ≤ 0.3 m together with a net contact force > 1 N on a body that is not an ankle link.
- Controller faults include refused requests, rejected messages, failed writes and an exit code other than 0.
- An episode also fails if its logs are incomplete or show that the planned procedure, including 2 s of damping at the exit, was not followed.

The exact definitions are at the top of `tools/validation/analyze_sim2sim.py`.

## 4. Before Using a Policy on the Robot

- The validation uses the nominal model on a flat floor, without pushes or sensor noise. Passing it shows that the deployment chain works, not robustness.
- The five episodes cover vx 0.5 and 1.0 m/s and wz ±0.5 rad/s, not the whole command range.
- Joint-torque saturation is reported but not judged, and contact between links of the robot is not judged. Check both: the `tau_…` columns of the simulator log, and `tools/validation/contact_bodies.py RUN`, which lists the contacts found in the logged states.
