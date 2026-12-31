"""Seeded-defect check: each mutant must make its test fail (IMPL workflow step 6).
Works on a copy of the tree in a temporary directory; the checkout is never modified.
Usage: python3 tests/mutants.py [name filter]     (CPU only; runs the same time-limited tests as ctest)"""
import os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (name, file, old, new, test)
M = [
    ("pd: kd sign", "sim/physics.cpp", "(static_cast<double>(cmd->dq[j.slot]) - d->sensordata[j.s_vel])", "(static_cast<double>(cmd->dq[j.slot]) + d->sensordata[j.s_vel])", "test_physics"),
    ("pd: no feed-forward torque", "sim/physics.cpp", "tau = static_cast<double>(cmd->tau[j.slot]) +", "tau = 0.0 +", "test_physics"),
    ("pd: clamp wider than effort", "sim/physics.cpp", "std::clamp(tau, -j.effort, j.effort)", "std::clamp(tau, -1.01 * j.effort, 1.01 * j.effort)", "test_physics"),
    ("pd: mode ignored", "sim/physics.cpp", "cmd->mode[j.slot] == 1", "true", "test_physics"),
    ("pd: PD on previous sensors (after step2)", "sim/physics.cpp", "  mj_step1(m, d);  // position", "  // position", "test_physics"),
    ("state: gyro from acc", "sim/physics.cpp", "y[s_gyro_ + i]", "y[s_acc_ + i]", "test_physics"),
    ("state: quaternion xyzw", "sim/physics.cpp", "y[s_quat_ + i]", "y[s_quat_ + (i + 1) % 4]", "test_physics"),
    ("state: kinematics read after integration", "sim/physics.cpp", "  read_acceleration(s);\n  check_stable();", "  mj_step1(m, d);\n  read_position_velocity(s);\n  read_acceleration(s);\n  check_stable();", "test_physics"),
    ("state: slot = joint index", "sim/physics.cpp", "x = {j.slot,", "x = {i,", "test_physics"),
    ("band: force kept after release", "sim/physics.cpp", "for (int i = 0; i < 3; ++i) d->xfrc_applied", "if (band.enabled) for (int i = 0; i < 3; ++i) d->xfrc_applied", "test_physics"),
    ("band: damping sign", "sim/elastic_band.h", "- damping * along", "+ damping * along", "test_physics"),
    ("physics: silent reset on divergence", "sim/physics.cpp", "  check_stable();\n  ++k_;", "  ++k_;", "test_physics"),
    ("physics: held state not checked", "sim/physics.cpp", "  mj_checkAcc(m_.get(), d_.get());\n  check_stable();", "", "test_physics"),
    ("physics: sensor object not checked", "sim/physics.cpp", "m->sensor_objid[id] != objid", "false", "test_physics"),
    ("config: slot table not checked", "common/config.cpp", "expect(j.name == kSlotNames[j.slot]", "expect(true", "test_config"),
    ("io: state CRC not checked", "common/state_io.cpp", "Reject decode(const LowStateMsg& m, RobotState& out) {\n  if (m.crc() != message_crc(m))", "Reject decode(const LowStateMsg& m, RobotState& out) {\n  if (false)", "test_state_io"),
    ("io: cmd CRC not checked", "common/state_io.cpp", "Reject decode(const LowCmdMsg& m, JointCommand& out) {\n  if (m.crc() != message_crc(m))", "Reject decode(const LowCmdMsg& m, JointCommand& out) {\n  if (false)", "test_state_io"),
    ("io: CRC skips a field", "common/state_io.cpp", "    copy(b.reserve, a.reserve());\n", "", "test_state_io"),
    ("io: CRC one word short", "common/state_io.cpp", "words.size() - 1", "words.size() - 2", "test_state_io"),
    ("io: kp and kd swapped on receive", "common/state_io.cpp", "    c.kp[i] = a.kp();\n    c.kd[i] = a.kd();", "    c.kp[i] = a.kd();\n    c.kd[i] = a.kp();", "test_state_io"),
    ("io: gyro not checked for NaN", "common/state_io.cpp", "finite({u.gyroscope()[i], u.accelerometer()[i], u.rpy()[i]})", "finite({u.accelerometer()[i], u.rpy()[i]})", "test_state_io"),
    ("io: reject streak never resets", "common/state_io.h", "      reject_consecutive_ = 0;\n", "", "test_state_io"),
    ("io: rejected sample stored", "common/state_io.h", "      ++reject_consecutive_;\n      return r;\n", "      ++reject_consecutive_;\n", "test_state_io"),
    ("io: unused slots not zeroed", "common/state_io.cpp", "!= kUnusedSlots.end()) continue;", "!= kUnusedSlots.end()) {}", "test_state_io"),
    ("io: unused motor slots not checked", "common/state_io.cpp", "for (const auto& a : m.motor_state())\n    if (!finite({a.q(), a.dq(), a.ddq(),", "for (const auto& a : m.motor_state())\n    if (&a - m.motor_state().data() < 29 && !finite({a.q(), a.dq(), a.ddq(),", "test_state_io"),
    ("io: gap not measured", "common/state_io.h", "if (gap > kGapNs) {", "if (false) {", "test_state_io"),
    ("io: closed gap reported twice", "common/state_io.h", "return std::exchange(new_gaps_ns_, {});", "return new_gaps_ns_;", "test_state_io"),
    ("sim: physics runs while held", "sim/main.cpp", "const bool held = o.hold && !cmd;", "const bool held = false;", "test_sim_loopback"),
    ("sim: command dropped after a gap", "sim/main.cpp", "phys.step(cmd ? &cmd->value : nullptr)", "phys.step(cmd && age < 20000000 ? &cmd->value : nullptr)", "test_sim_loopback"),
    ("sim: half rate", "sim/main.cpp", "nanoseconds(2'000'000)", "nanoseconds(4'000'000)", "test_sim_loopback"),
    ("dep009: initial velocity dropped", "sim/physics.cpp", "  std::copy_n(v.begin() + m->nq, m->nv, d_->qvel);\n", "", "test_physics"),
    ("dep009: self and floor contact sign", "sim/physics.cpp", "side ? world[a] : -world[a]", "side ? -world[a] : world[a]", "test_physics"),
    ("dep009: contact force not rotated", "sim/physics.cpp", "mju_scl3(world, c.frame, local[0]);", "mju_copy3(world, local);", "test_physics"),
    ("dep009: ankle counted as body", "sim/physics.cpp", "    if (!ankle_[b]) r.other", "    if (true) r.other", "test_physics"),
    ("dep009: penetrating start accepted", "sim/physics.cpp", "dist < -1e-3", "dist < -1e3", "test_physics"),
    ("dep009: band keys swapped", "sim/band_keys.h", "case '7': b.length -= 0.1", "case '7': b.length += 0.1", "test_physics"),
    ("fsm: another publisher ignored", "ctrl/fsm.cpp", "if (in.last_foreign_ns != foreign_at_start_ns_) return", "if (false) return", "test_fsm"),
    ("fsm: exit before the publisher check", "ctrl/fsm.cpp", "if (in.last_foreign_ns != foreign_at_start_ns_) return", "if (!exiting_ && in.last_foreign_ns != foreign_at_start_ns_) return", "test_fsm"),
    ("fsm: start despite a recent publisher", "ctrl/fsm.cpp", "if (in.last_foreign_ns != 0 && in.now_ns - in.last_foreign_ns < kForeignQuietNs)", "if (false)", "test_fsm"),
    ("fsm: publisher before the start counts as lost authority", "ctrl/fsm.cpp", "foreign_at_start_ns_ = in.last_foreign_ns;", "foreign_at_start_ns_ = 0;", "test_fsm"),
    ("fsm: start despite an exit", "ctrl/fsm.cpp", "  if (in.requests.exit) refuse_start(", "  if (false) refuse_start(", "test_fsm"),
    ("fsm: stale state ignored", "ctrl/fsm.cpp", "if (longest_silence > ns(cfg_.timing.state_timeout))", "if (false)", "test_fsm"),
    ("fsm: gap ignored", "ctrl/fsm.cpp", "std::max(in.now_ns - in.state->rx_ns, in.longest_gap_ns)", "in.now_ns - in.state->rx_ns", "test_fsm"),
    ("fsm: exit held up by a stale state", "ctrl/fsm.cpp", "if (in.requests.exit || exiting_) return", "if ((in.requests.exit || exiting_) && state_problem(in).empty()) return", "test_fsm"),
    ("fsm: exit damping too short", "ctrl/fsm.cpp", "now_ns - exit_start_ns_ >= ns(cfg_.fsm.exit_damping_s)", "now_ns - exit_start_ns_ >= ns(cfg_.fsm.exit_damping_s / 2)", "test_fsm"),
    ("fsm: activation during a fault", "ctrl/fsm.cpp", "  if (fault.status == FaultStatus::None) {\n    user_requests(in);", "  user_requests(in);\n  if (fault.status == FaultStatus::None) {", "test_fsm"),
    ("fsm: f ignored in RL", "ctrl/fsm.cpp", "      if (r.fixstand) {\n        begin_fixstand(in);\n        go(Mode::FixStand, \"user\");\n      }\n      break;\n    case Mode::Terminated:", "      break;\n    case Mode::Terminated:", "test_fsm"),
    ("fsm: RL -> FixStand keeps the ramp of the first entry", "ctrl/fsm.cpp", "      if (r.fixstand) {\n        begin_fixstand(in);\n        go(Mode::FixStand, \"user\");\n      }\n      break;\n    case Mode::Terminated:", "      if (r.fixstand) {\n        go(Mode::FixStand, \"user\");\n      }\n      break;\n    case Mode::Terminated:", "test_fsm"),
    ("controller: f ignored in RL", "ctrl/fsm.cpp", "      if (r.fixstand) {\n        begin_fixstand(in);\n        go(Mode::FixStand, \"user\");\n      }\n      break;\n    case Mode::Terminated:", "      break;\n    case Mode::Terminated:", "test_ctrl_loopback"),
    ("obs: phase not masked in a stop", "ctrl/policy/obs_builder.cpp", "static_cast<float>(stop_mask * std::sin(angle)), static_cast<float>(stop_mask * std::cos(angle))", "static_cast<float>(std::sin(angle)), static_cast<float>(std::cos(angle))", "test_policy"),
    ("obs: phase runs on in a stop", "ctrl/policy/obs_builder.cpp", "  step_ = stopped ? 0 : (step_ + 1) % period_steps_;", "  step_ = (step_ + 1) % period_steps_;", "test_policy"),
    ("obs: phase frozen, not reset, in a stop", "ctrl/policy/obs_builder.cpp", "  step_ = stopped ? 0 : (step_ + 1) % period_steps_;", "  if (!stopped) step_ = (step_ + 1) % period_steps_;", "test_policy"),
    ("obs: walking restarts at phase 1", "ctrl/policy/obs_builder.cpp", "  step_ = stopped ? 0 : (step_ + 1) % period_steps_;", "  step_ = stopped ? 1 : (step_ + 1) % period_steps_;", "test_policy"),
    ("obs: stop masks the angle, not sin and cos", "ctrl/policy/obs_builder.cpp", "static_cast<float>(stop_mask * std::sin(angle)), static_cast<float>(stop_mask * std::cos(angle))", "static_cast<float>(std::sin(stop_mask * angle)), static_cast<float>(std::cos(stop_mask * angle))", "test_policy"),
    ("obs: stop judged by vx only", "ctrl/policy/obs_builder.cpp", "const bool stopped = c.vx == 0 && c.vy == 0 && c.wz == 0;", "const bool stopped = c.vx == 0;", "test_policy"),
    ("command: key steps leave a remainder at zero", "ctrl/command.cpp", "return std::fabs(v) < 1e-9 ? 0.0 : v;", "return v;", "test_fsm"),
    ("fsm: RL from Passive", "ctrl/fsm.cpp", "refuse(\"RL: only from FixStand\");", "{ ++epoch_; go(Mode::RL, \"user\"); }", "test_fsm"),
    ("fsm: episode number not incremented", "ctrl/fsm.cpp", "        ++epoch_;\n", "        epoch_ = 1;\n", "test_fsm"),
    ("fsm: FixStand from the zero pose", "ctrl/fsm.cpp", "fixstand_start_q_[i] = in.state->value.q[cfg_.joints[i].slot];", "fixstand_start_q_[i] = 0;", "test_fsm"),
    ("fsm: first FixStand from the pose of the start checks", "ctrl/fsm.cpp", "  mode_start_ns_ = 0;  // = the first FixStand has not begun yet", "  begin_fixstand(in);", "test_fsm"),
    ("fsm: FixStand ramp twice as long", "ctrl/fsm.cpp", "* 1e-9 / cfg_.fsm.fixstand_duration_s", "* 1e-9 / (2 * cfg_.fsm.fixstand_duration_s)", "test_fsm"),
    ("fsm: wrong Passive damping", "ctrl/controller.cpp", "c.kd[j.slot] = static_cast<float>(cfg.fsm.passive_kd);", "c.kd[j.slot] = static_cast<float>(j.kd);", "test_fsm"),
    ("fsm: target clamped", "ctrl/controller.cpp", "    c.q[j.slot] = q_target[i];", "    c.q[j.slot] = std::clamp(q_target[i], static_cast<float>(j.pos_lim[0]), static_cast<float>(j.pos_lim[1]));", "test_fsm"),
    ("fsm: exit lost in a full queue", "ctrl/input.h", "void exit() { exit_ = true; }", "void exit() { push('q'); }", "test_fsm"),
    ("fsm: unsent message counts as ours", "ctrl/own_messages.h", "    if (!sent_.empty()) sent_.pop_back();\n", "", "test_fsm"),
    ("fsm: action clipped", "ctrl/controller.cpp", "scale * action[k++]", "scale * std::clamp(action[k++], -5.f, 5.f)", "test_fsm"),
    ("fsm: foreign message with our CRC field accepted", "ctrl/own_messages.h", "const uint32_t crc = message_crc(m);", "const uint32_t crc = m.crc();", "test_fsm"),
    ("ctrl: half rate", "ctrl/controller.cpp", "std::chrono::duration<double>(cfg_.timing.ctrl_dt)", "std::chrono::duration<double>(2 * cfg_.timing.ctrl_dt)", "test_ctrl_loopback"),
    ("ctrl: policy at control rate", "ctrl/controller.cpp", "std::chrono::duration<double>(cfg_.timing.policy_dt)", "std::chrono::duration<double>(cfg_.timing.ctrl_dt)", "test_ctrl_loopback"),
    ("ctrl: policy target ignored", "ctrl/controller.cpp", "has_target ? target->q_target : default_pose(cfg_)", "default_pose(cfg_)", "test_ctrl_loopback"),
    ("ctrl: policy fault ignored", "ctrl/controller.cpp", "policy_fault_epoch_ == fsm_.rl_epoch()) fsm_.check_policy_fault", "policy_fault_epoch_ == 99) fsm_.check_policy_fault", "test_ctrl_loopback"),
    ("ctrl: fault of an old episode taken", "ctrl/controller.cpp", "policy_fault_epoch_ == fsm_.rl_epoch()) fsm_.check_policy_fault", "policy_fault_epoch_ != 0) fsm_.check_policy_fault", "test_ctrl_loopback"),
    ("ctrl: history not reset at RL entry", "ctrl/controller.cpp", "      opt_.policy->reset();\n", "", "test_ctrl_loopback"),
    ("ctrl: arm and leg orders swapped", "ctrl/controller.cpp", "{&cfg.policy.arm, &cfg.policy.leg}", "{&cfg.policy.leg, &cfg.policy.arm}", "test_ctrl_loopback"),
    ("ctrl: own messages not registered", "ctrl/controller.cpp", "        own_.about_to_send(m.crc());\n", "", "test_ctrl_loopback"),
    ("ctrl: mode_machine not passed back", "ctrl/controller.cpp", "encode(cmd, in.state->value.mode_machine)", "encode(cmd, kModeMachine)", "test_ctrl_loopback"),
    ("ctrl: start checks too short", "ctrl/controller.cpp", "kConnecting = std::chrono::milliseconds(1500)", "kConnecting = std::chrono::milliseconds(100)", "test_ctrl_loopback"),
    ("ctrl: exit while connecting forgotten", "ctrl/controller.cpp", "const bool exit_while_connecting = requests_.drain().exit;", "const bool exit_while_connecting = false;", "test_ctrl_loopback"),
    ("ctrl: keys of the start checks kept", "ctrl/controller.cpp", "read_inputs({false, false, requests_.drain().exit || exit_while_connecting})", "read_inputs({false, false, exit_while_connecting})", "test_ctrl_loopback"),
    ("ctrl: rejected sample counted but stored", "common/state_io.h", "      ++reject_consecutive_;\n      return r;\n", "      ++reject_consecutive_;\n      s->rx_ns = now_ns(), latest_ = std::move(s);\n      return r;\n", "test_ctrl_loopback"),
    ("ctrl: second join() claims success", "ctrl/controller.cpp", "return !policy_stuck_;", "return true;", "test_ctrl_loopback"),
    ("ctrl: late result tagged with the new episode", "ctrl/controller.cpp", "target->q_target = action", "target->epoch = rl_epoch_;\n          target->q_target = action", "test_ctrl_loopback"),
    ("ctrl: terminal not restored", "ctrl/input.cpp", "  if (saved_) tcsetattr(STDIN_FILENO, TCSANOW, &saved_->t);\n", "", "test_ctrl_cli"),
    ("ctrl: SIGPIPE not ignored", "ctrl/main.cpp", "  std::signal(SIGPIPE, SIG_IGN);", "  ", "test_ctrl_cli"),
    ("policy: history newest first", "ctrl/policy/obs_builder.cpp", "    a.history.pop_front();\n    a.history.push_back(std::move(f));", "    a.history.pop_back();\n    a.history.push_front(std::move(f));", "test_policy"),
    ("policy: history includes the current frame", "ctrl/policy/obs_builder.cpp", "    for (const auto& h : a.history) obs_.insert(obs_.end(), h.begin(), h.end());\n    a.history.pop_front();\n    a.history.push_back(std::move(f));", "    a.history.pop_front();\n    a.history.push_back(std::move(f));\n    for (const auto& h : a.history) obs_.insert(obs_.end(), h.begin(), h.end());", "test_policy"),
    ("policy: history kept at reset", "ctrl/policy/obs_builder.cpp", "  for (auto& a : agents_) a.history.assign(", "  for (auto& a : agents_) if (a.history.empty()) a.history.assign(", "test_policy"),
    ("policy: previous action kept at reset", "ctrl/policy/obs_builder.cpp", "  previous_.fill(0);\n", "", "test_policy"),
    ("policy: phase kept at reset", "ctrl/policy/obs_builder.cpp", "  step_ = 0;\n", "", "test_policy"),
    ("policy: phase one step ahead", "ctrl/policy/obs_builder.cpp", "kPi * step_ /", "kPi * (step_ + 1) /", "test_policy"),
    ("policy: sin and cos swapped", "ctrl/policy/obs_builder.cpp", "static_cast<float>(stop_mask * std::sin(angle)), static_cast<float>(stop_mask * std::cos(angle))", "static_cast<float>(stop_mask * std::cos(angle)), static_cast<float>(stop_mask * std::sin(angle))", "test_policy"),
    ("policy: absolute joint positions", "ctrl/policy/obs_builder.cpp", "s.q[a.slot[i]] - a.q_default[i]", "s.q[a.slot[i]]", "test_policy"),
    ("policy: gravity without normalization", "common/orientation.h", "  w /= n, x /= n, y /= n, z /= n;\n", "  (void)n;\n", "test_policy"),
    ("policy: gravity sign", "common/orientation.h", "return {-2 * (x * z - w * y),", "return {-2 * (x * z + w * y),", "test_policy"),
    ("policy: scaled previous action", "ctrl/policy/obs_builder.cpp", "f.push_back(previous_[a.first_action + i]);", "f.push_back(0.5f * previous_[a.first_action + i]);", "test_policy"),
    ("policy: agents share previous actions", "ctrl/policy/obs_builder.cpp", "previous_[a.first_action + i]", "previous_[i]", "test_policy"),
    ("policy: command kept from RL entry", "ctrl/policy/obs_builder.cpp", "  const double angle =", "  static VelocityCommand first;\n  if (step_ == 0) first = c;\n  const_cast<VelocityCommand&>(c) = first;\n  const double angle =", "test_policy"),
    ("policy: own action not fed back", "ctrl/policy/onnx_policy.h", "    obs_.set_action(a);\n", "", "test_policy"),
    ("policy: target clipped to the soft limits", "ctrl/controller.cpp", "    for (int joint : *order) q[joint] = static_cast<float>(cfg.joints[joint].q_default) + scale * action[k++];", "    for (int joint : *order) q[joint] = std::clamp(static_cast<float>(cfg.joints[joint].q_default) + scale * action[k++], static_cast<float>(cfg.joints[joint].soft_pos_lim[0]), static_cast<float>(cfg.joints[joint].soft_pos_lim[1]));", "test_policy"),
    ("onnx: output name not checked", "ctrl/policy/ort_runner.cpp", "GetOutputNameAllocated(0, alloc).get() != output_", "GetOutputNameAllocated(0, alloc).get() == nullptr", "test_ort_runner"),
    ("onnx: output shape not checked", "ctrl/policy/ort_runner.cpp", "check_tensor(session_.GetOutputTypeInfo(0), act_dim_, \"output\");", "", "test_ort_runner"),
]


def targets(test):
    return [test] + {"test_sim_loopback": ["g1_sim"], "test_ctrl_loopback": ["g1_sim"], "test_ctrl_cli": ["g1_sim", "g1_ctrl"]}.get(test, [])


def main():
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    todo = [m for m in M if flt in m[0] or flt == m[4]]
    work = tempfile.mkdtemp(prefix="g1_mutants_")
    src = os.path.join(work, "src")
    shutil.copytree(ROOT, src, ignore=shutil.ignore_patterns("refs", "build", ".git", ".harness"))
    bld = os.path.join(work, "build")
    subprocess.run(["cmake", "-S", src, "-B", bld], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    missed = 0
    try:
        for t in sorted({m[4] for m in todo}):
            subprocess.run(["cmake", "--build", bld, "-j", "8", "--target", *targets(t)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            r = subprocess.run(["ctest", "--test-dir", bld, "-R", f"^{t}$"], capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"{t} fails without a mutant")
            if "Skipped" in r.stdout:
                sys.exit(f"NOT RUN: {t} is skipped, files are missing (docs/user-guide.md, section 2)")
        for name, file, old, new, test in todo:
            p = os.path.join(src, file)
            with open(p) as fh:
                orig = fh.read()
            assert orig.count(old) == 1, f"{name}: pattern found {orig.count(old)} times"
            with open(p, "w") as fh:
                fh.write(orig.replace(old, new))
            b = subprocess.run(["cmake", "--build", bld, "-j", "8", "--target", *targets(test)], capture_output=True, text=True)
            if b.returncode:
                sys.exit(f"{name}: mutant does not compile\n{b.stdout[-2000:]}{b.stderr[-2000:]}")
            killed = subprocess.run(["ctest", "--test-dir", bld, "-R", f"^{test}$"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0
            print(("detected " if killed else "MISSED   ") + f"{test}: {name}", flush=True)
            missed += not killed
            with open(p, "w") as fh:
                fh.write(orig)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"{len(todo)} mutants, {missed} missed")
    sys.exit(1 if missed or not todo else 0)


if __name__ == "__main__":
    main()
