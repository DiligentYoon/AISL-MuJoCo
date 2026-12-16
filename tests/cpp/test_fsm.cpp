// DEP-006: one case per transition row (IMPL.md §4.5) and the required combinations, with synthetic time.
#include <cmath>
#include <limits>
#include <stdexcept>

#include "check.h"
#include "common/orientation.h"
#include "ctrl/controller.h"
#include "ctrl/fsm.h"

using namespace g1;

namespace {
Config cfg;
constexpr int64_t kMs = 1'000'000;

// Drives one Fsm with a fresh valid state every 2 ms tick; tests change single inputs.
struct Rig {
  Fsm fsm;
  bool hw;
  int64_t now = 10'000 * kMs;
  RobotState robot;
  FsmInput in;
  FsmOutput out;
  std::string log;
  bool state_ok = true, auto_target = true;
  std::array<float, kJoints> q_target{};
  int64_t first_target = 0;

  explicit Rig(bool hardware = false, Entry e = Entry::kPassive, bool policy = true) : fsm(cfg, hardware, e, policy), hw(hardware) {
    robot.quat_wxyz = {1, 0, 0, 0};
    for (int i = 0; i < kSlots; ++i) robot.q[i] = 0.01f * static_cast<float>(i + 1);
    for (int i = 0; i < kJoints; ++i) q_target[i] = 0.5f + 0.01f * static_cast<float>(i);
  }
  FsmOutput& tick(Requests r = {}) {
    now += 2 * kMs;
    in.now_ns = now;
    in.req = r;
    if (state_ok) in.state = std::make_shared<StateBuffer::Sample>(StateBuffer::Sample{robot, now - kMs});
    if (hw && auto_authority) in.authority = std::make_shared<AuthorityStatus>(AuthorityStatus{now - 100 * kMs, true, false});
    if (out.rl_epoch && auto_target && (!in.target || in.target->epoch != out.rl_epoch)) first_target = now - kMs;
    if (out.rl_epoch && auto_target) in.target = std::make_shared<PolicyTarget>(PolicyTarget{out.rl_epoch, first_target, now - 3 * kMs, {}, q_target});
    out = fsm.tick(in);
    for (const auto& e : fsm.take_events()) log += e + "\n";
    return out;
  }
  bool auto_authority = true;
  void run(int ticks) {
    for (int i = 0; i < ticks; ++i) tick();
  }
  bool logged(const std::string& s) const { return log.find(s) != std::string::npos; }
  bool is(State s) const { return fsm.state() == s; }
  void to_passive() { tick({.arm = true}); }
  void to_fixstand() { to_passive(), tick({.fixstand = true}); }
  void to_rl() { to_fixstand(), run(1501), tick({.rl = true}); }
};

bool passive_cmd(const JointCommand& c) {
  for (int s = 0; s < kSlots; ++s) {
    const bool used = !(s == 13 || s == 14 || s == 20 || s == 21 || s == 27 || s == 28);
    if (c.mode[s] != (used ? 1 : 0) || c.kp[s] != 0 || c.kd[s] != (used ? 3.f : 0.f) || c.q[s] != 0 || c.dq[s] != 0 || c.tau[s] != 0) return false;
  }
  return true;
}
// Fault check: Passive is entered, and the very command published in that tick is already the damping command.
bool damped(const Rig& r) { return r.is(State::kPassive) && r.out.publish && passive_cmd(r.out.cmd) && r.out.rl_epoch == 0; }

std::array<float, 4> pitched(double a) { return {static_cast<float>(std::cos(a / 2)), 0, static_cast<float>(std::sin(a / 2)), 0}; }
}  // namespace

int main() {
  cfg = Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");

  {  // IDLE never publishes; row 0: exit from IDLE, nothing published
    Rig r;
    for (int i = 0; i < 100; ++i) CHECK(!r.tick().publish);
    r.tick({.fixstand = true, .rl = true});
    CHECK(r.is(State::kIdle) && !r.out.publish && r.logged("arm first"));
    r.tick({.exit = true});
    CHECK(r.out.finished && !r.out.publish && r.is(State::kIdle));
  }
  {  // row 8: arm -> Passive with the exact damping command; row 9, FixStand interpolation and hold; row 10
    Rig r;
    r.to_passive();
    CHECK(damped(r));
    r.tick({.rl = true});
    CHECK(damped(r) && r.logged("only from a finished FixStand"));
    r.tick({.fixstand = true});
    CHECK(r.is(State::kFixStand) && r.out.publish);
    const JointCommand first = r.out.cmd;
    r.robot.q.fill(9.f);  // the start pose is the one measured at entry
    r.run(750);
    const JointCommand half = r.out.cmd;
    r.tick({.rl = true});
    CHECK(r.is(State::kFixStand) && r.logged("not finished"));
    r.run(800);
    const JointCommand end = r.out.cmd;
    for (int i = 0; i < kJoints; ++i) {
      const auto& j = cfg.joints[i];
      const double q0 = 0.01 * (j.slot + 1);
      CHECK_NEAR(first.q[j.slot], q0, 1e-6);
      CHECK_NEAR(half.q[j.slot], 0.5 * (q0 + j.q_default), 1e-5);
      CHECK_NEAR(end.q[j.slot], j.q_default, 1e-7);
      CHECK(end.kp[j.slot] == static_cast<float>(j.kp) && end.kd[j.slot] == static_cast<float>(j.kd) && end.mode[j.slot] == 1);
      CHECK(end.dq[j.slot] == 0 && end.tau[j.slot] == 0);
    }
    for (int s : kUnusedSlots) CHECK(end.mode[s] == 0 && end.kp[s] == 0 && end.kd[s] == 0 && end.q[s] == 0);
    r.tick({.rl = true});
    CHECK(r.is(State::kRl) && r.out.rl_epoch == 1);
    for (const auto& j : cfg.joints) CHECK(r.out.cmd.q[j.slot] == static_cast<float>(j.q_default));  // before the first target
    r.tick();
    for (int i = 0; i < kJoints; ++i) CHECK(r.out.cmd.q[cfg.joints[i].slot] == r.q_target[i]);
    r.tick({.arm = true, .fixstand = true, .rl = true});  // nothing to do in RL
    CHECK(r.is(State::kRl) && r.out.rl_epoch == 1);
  }
  {  // no clamp (O12): targets far outside the joint limits pass unchanged
    Rig r;
    r.to_rl();
    r.q_target.fill(4.5f);
    r.tick();
    for (const auto& j : cfg.joints) CHECK(r.out.cmd.q[j.slot] == 4.5f && j.pos_lim[1] < 4.5);
  }
  // row 1: foreign LowCmd in every publishing state -> SILENT, nothing published, for ever
  for (int target = 0; target < 3; ++target) {
    Rig r;
    target == 0 ? r.to_passive() : target == 1 ? r.to_fixstand() : r.to_rl();
    CHECK(r.out.publish);
    r.in.last_foreign_ns = r.now + kMs;
    r.tick();
    CHECK(r.is(State::kSilent) && !r.out.publish && r.out.finished && r.out.rl_epoch == 0);
    r.now += 10'000 * kMs;
    r.tick({.arm = true});
    CHECK(r.is(State::kSilent) && !r.out.publish && r.out.finished);
  }
  {  // a foreign LowCmd is not forgotten when the control thread was stopped for longer than the quiet period
    Rig r;
    r.to_fixstand();
    r.in.last_foreign_ns = r.now + kMs;
    r.now += 600 * kMs;
    r.tick();
    CHECK(r.is(State::kSilent) && !r.out.publish);
  }
  {  // arming is refused within 0.5 s of a foreign LowCmd and allowed later
    Rig r;
    r.in.last_foreign_ns = r.now;
    r.run(200);
    r.tick({.arm = true});
    CHECK(r.is(State::kIdle) && !r.out.publish && r.logged("another LowCmd publisher"));
    r.run(60);
    r.to_passive();
    CHECK(r.is(State::kPassive));
    r.run(500);
    CHECK(r.is(State::kPassive));  // the old foreign sample from before arming does not count
  }
  {  // row 0': exit sequence = 2 s damping, then silence; also from RL and during a persistent invalid state
    for (int bad = 0; bad < 3; ++bad) {
      Rig r;
      r.to_rl();
      if (bad == 2) {  // the state is already invalid, for a while, when exit is requested
        r.state_ok = false, r.in.state = nullptr;
        r.run(50);
        CHECK(damped(r));
      }
      r.tick({.exit = true});
      CHECK(damped(r));
      if (bad) r.state_ok = false, r.in.state = nullptr;
      int published = 0;
      while (!r.tick({.arm = true, .fixstand = true, .rl = true}).finished && published < 5000) {
        CHECK(damped(r));
        ++published;
      }
      CHECK_NEAR(published, 999, 1);
      CHECK(!r.out.publish && r.logged("exit sequence complete"));
    }
  }
  {  // exit and authority loss in the same tick, and authority loss during the exit sequence -> SILENT
    Rig r;
    r.to_fixstand();
    r.in.last_foreign_ns = r.now + kMs;
    r.tick({.exit = true});
    CHECK(r.is(State::kSilent) && !r.out.publish && r.out.finished);
    Rig s;
    s.to_passive();
    s.tick({.exit = true});
    CHECK(s.out.publish);
    s.in.last_foreign_ns = s.now + kMs;
    s.tick();
    CHECK(s.is(State::kSilent) && !s.out.publish);
  }
  // row 3: missing, stale (> 20 ms) or repeatedly rejected state
  for (int kind = 0; kind < 3; ++kind)
    for (int rl = 0; rl < 2; ++rl) {
      Rig r;
      rl ? r.to_rl() : r.to_fixstand();
      if (kind == 0) r.state_ok = false, r.in.state = nullptr;
      if (kind == 1) {
        r.state_ok = false;
        r.in.target = nullptr;
        r.run(9);  // last sample 1 ms old at the previous tick: 19 ms now
        CHECK(!r.is(State::kPassive));
      }
      if (kind == 2) {
        r.in.reject_consecutive = 2;
        r.tick();
        CHECK(!r.is(State::kPassive));
        r.in.reject_consecutive = 3;
      }
      r.tick();
      CHECK(damped(r) && r.logged("LowState"));
      r.state_ok = true, r.in.reject_consecutive = 0;
      r.tick();
      CHECK(r.is(State::kPassive));  // no automatic return
    }
  {  // row 3': arming impossible without a valid state
    Rig r;
    r.state_ok = false;
    r.tick({.arm = true});
    CHECK(r.is(State::kIdle) && !r.out.publish && r.logged("no valid LowState"));
  }
  {  // row 4: first-target timeout, late result of an old epoch, stale target, policy error, non-finite target
    Rig r;
    r.to_rl();
    r.auto_target = false;
    r.in.target = std::make_shared<PolicyTarget>(PolicyTarget{0, r.now, r.now, {}, r.q_target});  // other epoch: ignored
    r.run(10);
    CHECK(r.is(State::kRl));
    for (const auto& j : cfg.joints) CHECK(r.out.cmd.q[j.slot] == static_cast<float>(j.q_default));
    r.tick();
    CHECK(damped(r) && r.logged("no first policy target"));

    Rig l;  // the first result was finished after the deadline, between two control cycles
    l.to_rl();
    l.auto_target = false;
    const int64_t entry = l.now;
    l.run(10);
    l.in.target = std::make_shared<PolicyTarget>(PolicyTarget{1, entry + 21 * kMs, entry + 12 * kMs, {}, l.q_target});
    l.tick();
    CHECK(damped(l) && l.logged("too late"));
    Rig e;  // finished in time, seen one cycle after the deadline
    e.to_rl();
    e.auto_target = false;
    const int64_t entry2 = e.now;
    e.run(10);
    e.in.target = std::make_shared<PolicyTarget>(PolicyTarget{1, entry2 + 19 * kMs, entry2 + 12 * kMs, {}, e.q_target});
    e.tick();
    CHECK(e.is(State::kRl) && e.out.cmd.q[0] == e.q_target[0]);

    Rig s;
    s.to_rl();
    s.tick();
    s.auto_target = false;
    const int64_t rx = s.in.target->state_rx_ns;
    while (s.now + 2 * kMs - rx <= 30 * kMs) {
      s.tick();
      CHECK(s.is(State::kRl));
    }
    s.tick();
    CHECK(damped(s) && s.logged("stale policy target"));
    // re-entry gets a new epoch; the old target is not used
    s.tick({.fixstand = true});
    s.run(1501);
    s.tick({.rl = true});
    CHECK(s.is(State::kRl) && s.out.rl_epoch == 2);
    s.in.target = std::make_shared<PolicyTarget>(PolicyTarget{1, s.now, s.now, {}, s.q_target});
    s.tick();
    CHECK(s.is(State::kRl) && s.out.cmd.q[0] == static_cast<float>(cfg.joints[0].q_default));

    Rig t;
    t.to_rl();
    t.run(5);
    t.in.policy_fault_epoch = 1;
    t.tick();
    CHECK(damped(t) && t.logged("policy error"));

    for (float bad : {std::nanf(""), std::numeric_limits<float>::infinity()}) {
      Rig u;
      u.to_rl();
      u.run(5);
      u.q_target[22] = bad;
      u.tick();
      CHECK(damped(u) && u.logged("non-finite"));
    }
  }
  {  // row 5 and the orientation math at |q| = 0.9, 1.1 and upside down
    for (double n : {0.9, 1.0, 1.1})
      for (double a : {0.0, 0.5, 0.99, 1.01, 2.0, 3.14159265358979}) {
        auto q = pitched(a);
        for (float& v : q) v = static_cast<float>(v * n);
        CHECK_NEAR(tilt(q), a, 1e-3);
      }
    CHECK_NEAR(projected_gravity(pitched(0.3))[0], std::sin(0.3), 1e-6);  // nose down: gravity points forward
    for (int rl = 0; rl < 2; ++rl) {
      Rig r;
      rl ? r.to_rl() : r.to_fixstand();
      r.robot.quat_wxyz = pitched(0.99);
      r.tick();
      CHECK(!r.is(State::kPassive));
      r.robot.quat_wxyz = pitched(-1.01);
      r.tick();
      CHECK(damped(r) && r.logged("bad orientation"));
      r.tick({.fixstand = true});
      CHECK(r.is(State::kPassive) && r.logged("refused: FixStand: bad orientation"));
    }
    Rig f;  // tipped in the very cycle in which RL is requested from a finished FixStand
    f.to_fixstand();
    f.run(1501);
    f.robot.quat_wxyz = pitched(1.2);
    f.tick({.rl = true});
    CHECK(damped(f));
    f.tick({.rl = true});
    CHECK(f.is(State::kPassive));
    Rig r(false, Entry::kRl);
    r.robot.quat_wxyz = {0, 1, 0, 0};
    r.tick({.arm = true});
    CHECK(r.is(State::kIdle) && !r.out.publish && r.logged("bad orientation"));
    Rig p;  // damping of a fallen robot stays possible
    p.robot.quat_wxyz = {0, 1, 0, 0};
    p.to_passive();
    CHECK(p.is(State::kPassive));
  }
  {  // row 6: user stop; a stop wins over every other request of the same tick
    for (int rl = 0; rl < 2; ++rl) {
      Rig r;
      rl ? r.to_rl() : r.to_fixstand();
      r.tick({.arm = true, .fixstand = true, .rl = true, .stop = true});
      CHECK(damped(r) && r.logged("user stop"));
    }
    Rig r;
    r.to_passive();
    r.tick({.fixstand = true, .stop = true});
    CHECK(r.is(State::kPassive));
    Rig i;
    i.tick({.arm = true, .stop = true});
    CHECK(i.is(State::kIdle));
  }
  {  // --entry rl: direct RL in simulation only; refused without a policy
    Rig r(false, Entry::kRl);
    r.tick({.arm = true});
    CHECK(r.is(State::kRl) && r.out.publish && r.out.rl_epoch == 1);
    CHECK(r.out.cmd.q[3] == static_cast<float>(cfg.joints[3].q_default) && r.out.cmd.kp[3] == static_cast<float>(cfg.joints[3].kp));
    Rig n(false, Entry::kRl, false);
    n.tick({.arm = true});
    CHECK(n.is(State::kIdle) && n.logged("no policy"));
    Rig m(false, Entry::kPassive, false);
    m.to_rl();
    CHECK(m.is(State::kFixStand) && m.logged("RL: no policy"));
    bool threw = false;
    try {
      Fsm bad(cfg, true, Entry::kRl, true);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }
  // hardware authority: null, unreleased, error or older than 1 s refuses arming and, later, silences the controller
  for (int kind = 0; kind < 4; ++kind) {
    const auto status = [&](int64_t now) -> std::shared_ptr<const AuthorityStatus> {
      if (kind == 0) return nullptr;
      if (kind == 1) return std::make_shared<AuthorityStatus>(AuthorityStatus{now, false, false});
      if (kind == 2) return std::make_shared<AuthorityStatus>(AuthorityStatus{now, true, true});
      return std::make_shared<AuthorityStatus>(AuthorityStatus{now - 1001 * kMs, true, false});
    };
    Rig r(true);
    r.auto_authority = false;
    r.in.authority = status(r.now);
    r.tick({.arm = true});
    CHECK(r.is(State::kIdle) && !r.out.publish && r.logged("refused: arm"));
    r.auto_authority = true;
    r.to_fixstand();
    CHECK(r.is(State::kFixStand) && r.out.publish);
    r.auto_authority = false;
    r.in.authority = status(r.now);
    r.tick();
    CHECK(r.is(State::kSilent) && !r.out.publish && r.out.finished);
  }

  // request queue: stop and exit survive a full queue and later keys; requests are delivered once
  RequestQueue q;
  for (int i = 0; i < 100; ++i) q.arm();
  q.stop();
  q.rl();
  q.exit();
  Requests d = q.drain();
  CHECK(d.arm && d.stop && d.exit && !d.rl);  // the queue was full: the late key is dropped, stop/exit are not
  d = q.drain();
  CHECK(!d.arm && !d.stop && !d.exit);

  q.stop();
  q.arm(), q.fixstand(), q.rl();  // later keys, accepted by the queue, do not clear the stop
  d = q.drain();
  CHECK(d.stop && d.arm && d.fixstand && d.rl);
  q.exit();
  q.stop(), q.arm();
  d = q.drain();
  CHECK(d.exit && d.stop && d.arm);

  {  // action -> target (O12): 0.5 * a around the default, policy order -> joint order, no clip however large
    std::array<float, kJoints> a{};
    for (int i = 0; i < kJoints; ++i) a[i] = (i % 2 ? -10.f : 10.f) - static_cast<float>(i);
    const auto t = action_to_target(cfg, a);
    const char* first_arm = cfg.joints[cfg.policy.arm[0]].name.c_str();
    CHECK(std::string(first_arm) == "waist_yaw_joint");
    for (size_t i = 0; i < 11; ++i) CHECK_NEAR(t[cfg.policy.arm[i]], cfg.joints[cfg.policy.arm[i]].q_default + 0.5 * static_cast<double>(a[i]), 1e-5);
    for (size_t i = 0; i < 12; ++i) CHECK_NEAR(t[cfg.policy.leg[i]], cfg.joints[cfg.policy.leg[i]].q_default + 0.5 * static_cast<double>(a[11 + i]), 1e-5);
  }

  // keys and commands
  FixedCommand c(cfg.policy, "0.5,0,0");
  std::string msg;
  for (int i = 0; i < 20; ++i) CHECK(handle_key('w', q, c, msg));
  CHECK_NEAR(c.at(0).vx, 1.5, 1e-6);  // stays in the training range
  for (int i = 0; i < 30; ++i) handle_key('l', q, c, msg);
  CHECK_NEAR(c.at(0).wz, -1.0, 1e-6);
  CHECK(!handle_key('\x1b', q, c, msg) && !handle_key('z', q, c, msg));
  handle_key('a', q, c, msg), handle_key(' ', q, c, msg);
  d = q.drain();
  CHECK(d.arm && d.stop && !d.exit);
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

  std::array<uint8_t, 40> remote{};
  CHECK(!remote_stop(remote));
  remote[2] = 0x20;  // L2
  CHECK(!remote_stop(remote));
  remote[3] = 0x02;  // B
  CHECK(remote_stop(remote));

  // own messages are recognised by content; anything else is foreign
  OwnMessages own;
  JointCommand jc;
  LowCmdMsg m = encode(jc);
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
