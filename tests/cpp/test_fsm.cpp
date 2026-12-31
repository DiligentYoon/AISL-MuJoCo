// The state machine with synthetic time: start checks, every transition, faults, exit, and the commands of each mode.
#include <cmath>
#include <stdexcept>

#include "check.h"
#include "ctrl/controller.h"
#include "ctrl/fsm.h"
#include "ctrl/input.h"
#include "ctrl/own_messages.h"

using namespace g1;

namespace {
Config cfg;
constexpr int64_t kMs = 1'000'000;

// Drives one Fsm with a fresh LowState (1 ms old) every 2 ms cycle; tests change single inputs.
struct Rig {
  Fsm fsm{cfg};
  int64_t now = 10'000 * kMs;
  RobotState robot;
  FsmInput in;
  std::string log;
  bool fresh_state = true;

  Rig() {
    robot.quat_wxyz = {1, 0, 0, 0};
    for (int i = 0; i < kSlots; ++i) robot.q[i] = 0.01f * static_cast<float>(i + 1);
    in.state = sample(now - kMs);
  }
  std::shared_ptr<StateBuffer::Sample> sample(int64_t rx) const {
    return std::make_shared<StateBuffer::Sample>(StateBuffer::Sample{robot, rx});
  }
  FsmInput& next(Requests r = {}) {
    now += 2 * kMs;
    in.now_ns = now;
    in.requests = r;
    in.longest_gap_ns = 0;
    if (fresh_state) in.state = sample(now - kMs);
    return in;
  }
  void collect() {
    for (const auto& e : fsm.take_events()) log += e + "\n";
  }
  // Start checks; returns the refusal, empty if the start was accepted.
  std::string start(Requests r = {}) {
    try {
      fsm.start(next(r));
    } catch (const std::runtime_error& e) {
      return e.what();
    }
    collect();
    return "";
  }
  void tick(Requests r = {}) {
    fsm.update(next(r));
    collect();
  }
  void run(int cycles) {
    for (int i = 0; i < cycles; ++i) tick();
  }
  bool logged(const std::string& s) const { return log.find(s) != std::string::npos; }
  bool is(Mode m) const { return fsm.mode() == m; }
  void to_fixstand() {
    CHECK(start().empty());
    tick();
  }
  void to_rl() { to_fixstand(), tick({.rl = true}); }
  void to_passive() { to_fixstand(), fsm.check_policy_fault("test"); }
};

bool is_passive(const JointCommand& c) {
  for (int s = 0; s < kSlots; ++s) {
    const bool used = !(s == 13 || s == 14 || s == 20 || s == 21 || s == 27 || s == 28);
    if (c.mode[s] != (used ? 1 : 0) || c.kp[s] != 0 || c.kd[s] != (used ? 3.f : 0.f) || c.q[s] != 0 || c.dq[s] != 0 || c.tau[s] != 0) return false;
  }
  return true;
}

std::array<float, 4> pitched(double a) { return {static_cast<float>(std::cos(a / 2)), 0, static_cast<float>(std::sin(a / 2)), 0}; }
}  // namespace

int main() {
  cfg = Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");

  {  // start checks: each refusal names its reason and leaves the mode Passive, i.e. nothing would be sent
    Rig exit_requested;
    CHECK(exit_requested.start({.exit = true}) == "start refused, nothing was sent: exit requested");
    Rig none;
    none.fresh_state = false, none.in.state = nullptr;
    CHECK(none.start() == "start refused, nothing was sent: LowState: none received");
    Rig stale;
    stale.fresh_state = false, stale.in.state = stale.sample(stale.now - 19 * kMs);  // 21 ms old at the check
    CHECK(stale.start() == "start refused, nothing was sent: LowState: no valid message for 20 ms");
    Rig gap;
    gap.next(), gap.in.longest_gap_ns = 21 * kMs;
    bool refused = false;
    try {
      gap.fsm.start(gap.in);  // an interruption that was already over
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("no valid message for 20 ms") != std::string::npos;
    }
    CHECK(refused);
    Rig foreign;
    foreign.in.last_foreign_ns = foreign.now + 2 * kMs - 499 * kMs;
    CHECK(foreign.start() == "start refused, nothing was sent: another LowCmd publisher");
    for (const Rig* r : {&exit_requested, &none, &stale, &foreign}) CHECK(r->is(Mode::Passive) && !r->fsm.finished());

    Rig quiet;  // a foreign LowCmd 0.5 s ago, a state exactly 20 ms old: accepted
    quiet.in.last_foreign_ns = quiet.now + 2 * kMs - 500 * kMs;
    quiet.fresh_state = false, quiet.in.state = quiet.sample(quiet.now + 2 * kMs - 20 * kMs);
    CHECK(quiet.start().empty() && quiet.is(Mode::FixStand) && quiet.fsm.rl_epoch() == 0);
    CHECK(quiet.log == "start checks passed, FixStand: moving to the default pose\n");
  }
  {  // FixStand from the pose of the first cycle: a straight line to the default pose in 3 s, held afterwards
    Rig r;
    CHECK(r.start().empty());
    r.robot.q.fill(5.f);  // the pose of the start checks does not count
    r.run(500);           // first cycle at 0 s, so this ends 0.998 s later
    r.robot.q.fill(9.f);  // nor does a later one
    r.now += 502 * kMs;   // 1.5 s after the first cycle
    const JointTarget half = r.fsm.fixstand_target(r.now);
    const JointTarget end = r.fsm.fixstand_target(r.now + 1500 * kMs), later = r.fsm.fixstand_target(r.now + 60'000 * kMs);
    for (int i = 0; i < kJoints; ++i) {
      CHECK_NEAR(half[i], 0.5 * (5.0 + cfg.joints[i].q_default), 1e-5);
      CHECK_NEAR(end[i], cfg.joints[i].q_default, 1e-6);
      CHECK(later[i] == end[i]);
    }
    CHECK(r.is(Mode::FixStand));
  }
  {  // FixStand -> RL at any time of the ramp; every entry is a new episode; RL from Passive is refused
    Rig r;
    r.to_rl();
    CHECK(r.is(Mode::RL) && r.fsm.rl_epoch() == 1 && r.logged("FixStand -> RL: user"));
    r.tick({.rl = true});  // nothing to do in RL
    CHECK(r.is(Mode::RL) && r.fsm.rl_epoch() == 1);
    r.fsm.check_policy_fault("bad");
    r.collect();
    CHECK(r.is(Mode::Passive) && r.fsm.rl_epoch() == 0 && r.logged("RL -> Passive: policy fault: bad"));
    r.tick({.rl = true});
    CHECK(r.is(Mode::Passive) && r.logged("refused: RL: only from FixStand"));
    r.robot.q.fill(7.f);
    r.tick({.fixstand = true});
    CHECK(r.is(Mode::FixStand) && r.logged("Passive -> FixStand: user"));
    for (float q : r.fsm.fixstand_target(r.now)) CHECK(q == 7.f);  // from where the joints are
    r.tick({.rl = true});
    CHECK(r.is(Mode::RL) && r.fsm.rl_epoch() == 2);
    Rig a;
    a.to_passive();
    a.tick({.fixstand = true, .rl = true});  // both in one cycle: FixStand only
    CHECK(a.is(Mode::FixStand));
  }
  {  // RL -> FixStand with f: the policy episode ends; the ramp starts from the pose of that cycle, not the first entry's
    Rig r;
    r.to_rl();
    r.run(2000);  // 4 s in RL: the first FixStand ramp is long over
    r.robot.q.fill(-0.3f);
    r.tick({.fixstand = true, .rl = true});  // both: FixStand
    CHECK(r.is(Mode::FixStand) && r.fsm.rl_epoch() == 0 && r.logged("RL -> FixStand: user"));
    const JointTarget entry = r.fsm.fixstand_target(r.now), half = r.fsm.fixstand_target(r.now + 1500 * kMs);
    const JointTarget end = r.fsm.fixstand_target(r.now + 3000 * kMs);
    for (int i = 0; i < kJoints; ++i) {
      CHECK(entry[i] == -0.3f);
      CHECK_NEAR(half[i], (-0.3 + cfg.joints[i].q_default) / 2, 1e-6);
      CHECK_NEAR(end[i], cfg.joints[i].q_default, 1e-6);
    }
    r.robot.q.fill(0.5f);
    r.tick({.fixstand = true});  // f again in FixStand: the ramp goes on
    CHECK(r.fsm.fixstand_target(r.now - 2 * kMs)[0] != 0.5f);
    r.tick({.rl = true});
    CHECK(r.is(Mode::RL) && r.fsm.rl_epoch() == 2 && r.logged("FixStand -> RL: user"));
    Rig s;  // a stale state in the same cycle wins
    s.to_rl();
    s.next({.fixstand = true});
    s.in.state = s.sample(s.now - 21 * kMs);
    s.fsm.update(s.in), s.collect();
    CHECK(s.is(Mode::Passive));
  }
  // stale LowState -> Passive, from FixStand and RL: too old now, or an interruption that is already over; no way back by
  // itself
  for (int kind = 0; kind < 2; ++kind)
    for (int rl = 0; rl < 2; ++rl) {
      Rig r;
      rl ? r.to_rl() : r.to_fixstand();
      r.next();
      if (kind == 0) r.in.state = r.sample(r.now - 21 * kMs);
      else r.in.longest_gap_ns = 21 * kMs;
      r.fsm.update(r.in), r.collect();
      CHECK(r.is(Mode::Passive) && r.logged(" -> Passive: LowState: no valid message for 20 ms") && r.fsm.rl_epoch() == 0);
      r.run(100);
      CHECK(r.is(Mode::Passive));
      Rig ok;  // 20 ms is still fine
      rl ? ok.to_rl() : ok.to_fixstand();
      ok.next(), ok.in.longest_gap_ns = 20 * kMs;
      ok.fsm.update(ok.in);
      CHECK(ok.is(rl ? Mode::RL : Mode::FixStand));
    }
  {  // a stale state blocks activations
    Rig r;
    r.to_passive();
    r.fresh_state = false;
    r.in.state = r.sample(r.now - 30 * kMs);
    r.tick({.fixstand = true});
    CHECK(r.is(Mode::Passive) && !r.logged("Passive -> FixStand"));
  }
  // exit from every mode: Passive at once, Terminated after exactly 2 s, also with a stale state; requests meanwhile do
  // nothing
  for (int from = 0; from < 3; ++from) {
    Rig r;
    from == 0 ? r.to_passive() : from == 1 ? r.to_fixstand() : r.to_rl();
    r.tick({.fixstand = true, .rl = true, .exit = true});
    CHECK(r.is(Mode::Passive) && r.logged("exit requested: damping, then stop"));
    CHECK((from == 0) != r.logged(std::string(from == 1 ? "FixStand" : "RL") + " -> Passive: exit"));
    const int64_t begun = r.now;
    r.fresh_state = from != 2;  // the state goes stale during the exit
    while (r.now + 2 * kMs < begun + 2000 * kMs) {
      r.tick({.fixstand = true});
      CHECK(r.is(Mode::Passive));
    }
    r.tick();
    CHECK(r.now - begun == 2000 * kMs && r.fsm.finished() && r.is(Mode::Terminated) && !r.fsm.lost_authority());
    CHECK(r.logged("exit sequence complete; publishing stopped"));
    r.tick({.fixstand = true});
    CHECK(r.is(Mode::Terminated));
  }
  // another LowCmd publisher after the start -> Terminated at once, from every mode and during the exit
  for (int from = 0; from < 4; ++from) {
    Rig r;
    r.in.last_foreign_ns = r.now - 600 * kMs;  // before the start: allowed
    from == 0 ? r.to_passive() : from == 1 ? r.to_fixstand() : from == 2 ? r.to_rl() : (r.to_rl(), r.tick({.exit = true}));
    CHECK(!r.fsm.finished());
    r.next({.exit = true});
    r.in.last_foreign_ns = r.now - 1000 * kMs;  // its time differs from the one at the start, however old it is
    r.fsm.update(r.in), r.collect();
    CHECK(r.is(Mode::Terminated) && r.fsm.lost_authority() && r.fsm.rl_epoch() == 0);
    CHECK(r.logged("-> Terminated: authority lost; publishing stopped (another LowCmd publisher)"));
  }
  {  // no tilt limit, no stop and no arming: a robot lying on its back stays in RL; unknown keys are not requests
    Rig r;
    r.to_rl();
    r.robot.quat_wxyz = pitched(3.0);
    r.run(100);
    CHECK(r.is(Mode::RL));
    Rig f;
    f.robot.quat_wxyz = pitched(2.0);
    CHECK(f.start().empty());
    f.tick();
    CHECK(f.is(Mode::FixStand));
  }

  {  // commands: Passive damps every joint, FixStand / RL hold a target with the training gains; no clamp
    CHECK(is_passive(passive_command(cfg)));
    JointTarget far{};
    far.fill(4.5f);
    const JointCommand c = position_command(cfg, far);
    for (const auto& j : cfg.joints) {
      CHECK(c.mode[j.slot] == 1 && c.q[j.slot] == 4.5f && j.pos_lim[1] < 4.5);
      CHECK(c.kp[j.slot] == static_cast<float>(j.kp) && c.kd[j.slot] == static_cast<float>(j.kd));
      CHECK(c.dq[j.slot] == 0 && c.tau[j.slot] == 0);
    }
    for (int s : kUnusedSlots) CHECK(c.mode[s] == 0 && c.kp[s] == 0 && c.kd[s] == 0 && c.q[s] == 0);
    const JointTarget d = default_pose(cfg);
    for (int i = 0; i < kJoints; ++i) CHECK(d[i] == static_cast<float>(cfg.joints[i].q_default));
    CHECK(encode(c, 4).mode_machine() == 4 && encode(c, 10).mode_machine() == 10);  // passed on, not fixed
  }
  {  // action -> target: 0.5 * a around the default, policy order -> joint order, no clip however large
    std::array<float, kJoints> a{};
    for (int i = 0; i < kJoints; ++i) a[i] = (i % 2 ? -10.f : 10.f) - static_cast<float>(i);
    const auto t = action_to_target(cfg, a);
    CHECK(cfg.joints[cfg.policy.arm[0]].name == "waist_yaw_joint");
    for (size_t i = 0; i < 11; ++i) CHECK_NEAR(t[cfg.policy.arm[i]], cfg.joints[cfg.policy.arm[i]].q_default + 0.5 * static_cast<double>(a[i]), 1e-5);
    for (size_t i = 0; i < 12; ++i) CHECK_NEAR(t[cfg.policy.leg[i]], cfg.joints[cfg.policy.leg[i]].q_default + 0.5 * static_cast<double>(a[11 + i]), 1e-5);
  }

  // request queue: the exit survives a full queue and later keys; requests are delivered once
  RequestQueue q;
  for (int i = 0; i < 100; ++i) q.fixstand();
  q.rl();
  q.exit();
  Requests d = q.drain();
  CHECK(d.fixstand && d.exit && !d.rl);  // the queue was full: the late key is dropped, the exit is not
  d = q.drain();
  CHECK(!d.fixstand && !d.rl && !d.exit);
  q.exit();
  q.fixstand(), q.rl();
  d = q.drain();
  CHECK(d.exit && d.fixstand && d.rl);

  // keys and commands
  FixedCommand c(cfg.policy, "0.5,0,0");
  std::string msg;
  for (int i = 0; i < 20; ++i) CHECK(handle_key('w', q, c, msg));
  CHECK_NEAR(c.at(0).vx, 1.5, 1e-6);  // stays in the training range
  for (int i = 0; i < 30; ++i) handle_key('l', q, c, msg);
  CHECK_NEAR(c.at(0).wz, -1.0, 1e-6);
  for (char k : {'\x1b', 'z', 'a', ' '}) CHECK(!handle_key(k, q, c, msg));  // no arm key, no stop key
  FixedCommand stop(cfg.policy, "0,0,0");  // up and down again by keys: exactly zero, as a stop must reach the policy
  for (char k : {'w', 'w', 'w', 'w', 'w', 'j', 'j', 'j', 's', 's', 's', 's', 's', 'l', 'l', 'l'}) handle_key(k, q, stop, msg);
  CHECK(stop.at(0).vx == 0 && stop.at(0).wz == 0);
  for (int i = 0; i < 7; ++i) handle_key('w', q, stop, msg), handle_key('j', q, stop, msg);
  CHECK_NEAR(stop.at(0).vx, 0.7, 1e-6);
  CHECK_NEAR(stop.at(0).wz, 0.7, 1e-6);
  d = q.drain();
  CHECK(!d.fixstand && !d.rl && !d.exit);
  handle_key('f', q, c, msg), handle_key('r', q, c, msg), handle_key('q', q, c, msg);
  d = q.drain();
  CHECK(d.fixstand && d.rl && d.exit);
  for (const char* bad : {"2,0,0", "0,0.1,0", "0,0,-1.1", "0,0", "0,0,0,0", "a,0,0", "nan,0,0", ""}) {
    bool threw = false;
    try {
      FixedCommand x(cfg.policy, bad);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) std::printf("accepted command '%s'\n", bad);
    CHECK(threw);
  }

  // own messages are recognised by content; anything else is foreign
  OwnMessages own;
  JointCommand jc;
  LowCmdMsg m = encode(jc, kModeMachine);
  own.about_to_send(m.crc());
  own.received(m);
  CHECK(own.last_foreign_ns() == 0);
  LowCmdMsg forged = m;  // our CRC on changed content
  forged.motor_cmd()[0].q(1);
  own.received(forged);
  CHECK(own.last_foreign_ns() != 0);
  OwnMessages failed;  // a message that could not be sent is not ours
  failed.about_to_send(m.crc());
  failed.send_failed();
  failed.received(m);
  CHECK(failed.last_foreign_ns() != 0);
  OwnMessages full;  // a failed send does not cost the oldest of 64 successful ones
  full.about_to_send(m.crc());
  for (uint32_t i = 1; i < 64; ++i) full.about_to_send(i);
  full.about_to_send(99);
  full.send_failed();
  full.received(m);
  CHECK(full.last_foreign_ns() == 0);
  OwnMessages fresh;
  fresh.received(LowCmdMsg());  // nothing sent yet: also an all-zero message with CRC 0 is foreign
  CHECK(fresh.last_foreign_ns() != 0);
  OwnMessages ring;
  for (uint32_t i = 0; i < 65; ++i) ring.about_to_send(i == 0 ? m.crc() : i);
  ring.received(m);
  CHECK(ring.last_foreign_ns() != 0);  // only the last 64
  return test_result("test_fsm");
}
