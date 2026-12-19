# Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| CMake: `missing ~/.local/g1-deps/...` | run `tools/deps/install_deps.sh`, or pass `-DG1_DEPS=<prefix>` |
| CMake: `missing .../glfw-3.3.10` | run `tools/deps/install_glfw.sh`, or configure with `-DG1_VIEWER=OFF` |
| `test_dep002_python` fails to start | the Python environment `venv` is missing: step 2 of the [installation](../README.md#4-installation-and-quick-start) |
| `test_replay_log` or `test_validation_metrics` *Skipped* | `python3` lacks numpy, PyYAML, onnxruntime or matplotlib; choose another with `-DG1_REPLAY_PYTHON=<python>`. `test_replay_log` is also skipped without the policy file |
| `onnx: cannot read ...` | the policy is not in the repository, see [files](user-guide.md#files-that-are-not-in-this-repository); a relative `policy.onnx` starts at the folder of the configuration file |
| `onnx: input shape is not [batch, 546]`, `input name mismatch` | the network does not match `policy.obs`/`input`; see [policy replacement B and C](configuration.md#use-another-policy) |
| `config: ...` | the message names the entry; the programs accept no unknown or missing entries |
| `model: armature of ...`, `torque range of ...` | configuration and MJCF disagree; regenerate both from the same export |
| `--command`: `outside the training range` | allowed are vx 0…1.5 m/s, vy 0, wz −1…1 rad/s (`policy.command`) |
| `start refused, nothing was sent: LowState: none received` | simulator not running, or every state rejected (the exit summary of `g1_ctrl` shows `rejected`) |
| `start refused, nothing was sent: LowState: ...` (gap or silence) | the states did not arrive without a gap of more than 20 ms during the start checks: machine overloaded, or the simulator ended |
| `start refused, nothing was sent: another LowCmd publisher` | a foreign `LowCmd` was seen within the last 0.5 s: look for a second controller (`pgrep -a g1_ctrl`), also one that has just ended |
| `start refused, nothing was sent: exit requested` | `q` or a signal during the 2 s of start checks |
| `refused: RL: only from FixStand` | `r` in Passive: press `f` first |
| `... -> Passive: LowState: no valid message for 20 ms` | simulator ended or the machine stalled |
| `RL -> Passive: policy fault: ...` | the inference failed; the message names the reason |
| `... -> Terminated: authority lost; publishing stopped`, exit code 3 | another program published `LowCmd` after the start; find it before restarting |
| `g1_sim: LowCmd gap > 20 ms` | no new command for more than 20 ms: the controller ended or stalled, or a message was delayed; the simulator keeps applying the last command |
| `--viewer: this binary was built without the viewer` | build with `-DG1_VIEWER=ON` |
| Keys do nothing | the program runs in the background or its terminal has no focus |
| DDS warning `"lo" is not multicast-capable` | harmless |

## Exit codes of `g1_ctrl`

| Code | Meaning |
|---|---|
| 0 | normal end |
| 1 | start refused, or an error such as a wrong configuration or policy file |
| 2 | wrong command line |
| 3 | authority lost: another program published `LowCmd` after the start |
