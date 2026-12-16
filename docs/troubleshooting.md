# Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| CMake: `missing ~/.local/g1-deps/...` | run `tools/deps/install_deps.sh`, or pass `-DG1_DEPS=<prefix>` |
| CMake: `missing .../glfw-3.3.10` | run `tools/deps/install_glfw.sh`, or configure with `-DG1_VIEWER=OFF` |
| `test_dep002_python` fails to start | the Python environment `venv` is missing: step 2 of the [installation](../README.md#4-installation-and-quick-start) |
| `test_replay_log` or `test_validation_metrics` *Skipped* | `python3` lacks numpy, PyYAML, onnxruntime or matplotlib; choose another with `-DG1_REPLAY_PYTHON=<python>`. `test_replay_log` is also skipped without the policy file |
| `onnx: cannot read ...` | the policy is not in the repository, see [files](user-guide.md#files-that-are-not-in-this-repository); a relative `policy.onnx` starts at the folder of the configuration file |
| `onnx: sha256 ... != configured ...` | another policy file than configured; see [policy replacement A](configuration.md#a-same-environment-new-checkpoint) |
| `onnx: input shape is not [batch, 546]`, `input name mismatch` | the network does not match `policy.obs`/`input`; see [policy replacement B and C](configuration.md#use-another-policy) |
| `config: ...` | the message names the entry; the programs accept no unknown or missing entries |
| `model: armature of ...`, `torque range of ...` | configuration and MJCF disagree; regenerate both from the same export |
| `--command`: `outside the training range` | allowed are vx 0…1.5 m/s, vy 0, wz −1…1 rad/s (`policy.command`) |
| No `receiving LowState` | simulator not running or stopped, controller not in `--mode sim`, or every state rejected (the exit summary of `g1_ctrl` shows `rejected`) |
| `refused: arm: another LowCmd publisher` | a foreign `LowCmd` was seen within the last 0.5 s: look for a second controller (`pgrep -a g1_ctrl`), also one that has just ended |
| `refused: arm first`, `RL: only from a finished FixStand`, `FixStand not finished` | order is `a`, `f`, 3 s, `r` |
| `RL -> Passive: invalid or stale LowState` | no state for 20 ms (simulator ended, machine stalled), or 3 rejected states in a row |
| `RL -> Passive: bad orientation` | base tilt above 1.0 rad |
| `RL -> Passive: no first policy target`, `first policy target too late`, `stale policy target`, `non-finite policy target`, `policy error` | inference too slow, stopped or failed; see the timing summary at exit |
| `... -> SILENT: authority lost; publishing stopped`, exit code 3 | another program published `LowCmd` after arming (in hardware mode also: motion service not confirmed released); find it before restarting |
| `g1_sim: LowCmd gap > 20 ms` | no new command for more than 20 ms: the controller ended or stalled, or a message was delayed; the simulator keeps applying the last command |
| `--viewer: this binary was built without the viewer` | build with `-DG1_VIEWER=ON` |
| Keys do nothing | the program runs in the background or its terminal has no focus |
| DDS warning `"lo" is not multicast-capable` | harmless |

## Exit codes of `g1_ctrl`

| Code | Meaning |
|---|---|
| 0 | normal end |
| 1 | error, e.g. wrong configuration or policy file |
| 2 | wrong command line |
| 3 | SILENT: authority lost while armed (another program published `LowCmd`; in hardware mode also: motion service not confirmed released) |
