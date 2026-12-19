// DEP-005: CRC (round trip, official formula, padding independence, corruption), admission, slot mapping, buffers.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <unitree/dds_wrapper/common/crc.h>

#include "check.h"
#include "common/state_io.h"

using namespace g1;

namespace {
RobotState sample_state() {
  RobotState s;
  s.tick = 123456;
  s.mode_machine = 10;
  for (int i = 0; i < kSlots; ++i) {
    const auto f = static_cast<float>(i);
    s.q[i] = 0.1f * f, s.dq[i] = -0.2f * f, s.tau_est[i] = 1 + f, s.motor_err[i] = 100u + i;
  }
  s.quat_wxyz = {0.5f, -0.5f, 0.5f, 0.5f};
  s.gyro = {1, 2, 3};
  s.acc = {4, 5, 6};
  for (int i = 0; i < 40; ++i) s.remote[i] = static_cast<uint8_t>(i + 1);
  return s;
}
JointCommand sample_cmd() {
  JointCommand c;
  for (int i = 0; i < kSlots; ++i) {
    const auto f = static_cast<float>(i);
    c.mode[i] = static_cast<uint8_t>(i % 2), c.q[i] = 0.1f * f, c.dq[i] = 0.2f * f, c.kp[i] = 10 + f, c.kd[i] = 1 + f, c.tau[i] = -f;
  }
  return c;
}

// The SDK's formula exactly as in its example (crc32_core over the object), on an object whose storage was zeroed or
// filled with garbage beforehand; member initializers do not touch the padding.
template <class Msg>
uint32_t official_crc(const Msg& m, int fill) {
  alignas(Msg) unsigned char buf[sizeof(Msg)];
  std::memset(buf, fill, sizeof buf);
  auto* p = new (buf) Msg();
  std::memset(buf, fill, sizeof buf);
  if constexpr (std::is_same_v<Msg, LowCmdMsg>) {
    p->mode_pr(m.mode_pr()), p->mode_machine(m.mode_machine()), p->reserve(m.reserve()), p->crc(m.crc());
    for (int i = 0; i < 35; ++i) {
      auto& a = p->motor_cmd()[i];
      const auto& b = m.motor_cmd()[i];
      a.mode(b.mode()), a.q(b.q()), a.dq(b.dq()), a.tau(b.tau()), a.kp(b.kp()), a.kd(b.kd()), a.reserve(b.reserve());
    }
  } else {
    p->version(m.version()), p->mode_pr(m.mode_pr()), p->mode_machine(m.mode_machine()), p->tick(m.tick());
    auto& u = p->imu_state();
    const auto& v = m.imu_state();
    u.quaternion(v.quaternion()), u.gyroscope(v.gyroscope()), u.accelerometer(v.accelerometer()), u.rpy(v.rpy()), u.temperature(v.temperature());
    for (int i = 0; i < 35; ++i) {
      auto& a = p->motor_state()[i];
      const auto& b = m.motor_state()[i];
      a.mode(b.mode()), a.q(b.q()), a.dq(b.dq()), a.ddq(b.ddq()), a.tau_est(b.tau_est()), a.temperature(b.temperature());
      a.vol(b.vol()), a.sensor(b.sensor()), a.motorstate(b.motorstate()), a.reserve(b.reserve());
    }
    p->wireless_remote(m.wireless_remote()), p->reserve(m.reserve()), p->crc(m.crc());
  }
  CHECK(message_crc(*p) == message_crc(m));  // ours does not depend on the padding
  uint32_t words[sizeof(Msg) / 4];
  std::memcpy(words, buf, sizeof buf);
  return crc32_core(words, (sizeof(Msg) >> 2) - 1);
}

template <class Msg, class Out>
void crc_tests(Msg m) {
  Out out;
  CHECK(decode(m, out) == Reject::kNone);
  CHECK(m.crc() != 0 && m.crc() == official_crc(m, 0));
  CHECK(m.crc() != official_crc(m, 0xff));  // why padding must be canonical: the raw formula depends on it
}

template <class Msg, class Out, class F>
void corrupted(Msg m, F&& change, const char* what) {
  change(m);
  Out out;
  const Reject r = decode(m, out);
  if (r != Reject::kCrc) std::printf("corruption '%s' -> %s\n", what, to_string(r));
  CHECK(r == Reject::kCrc);
}

// A semantically invalid sample with a *correct* CRC must still be refused.
template <class Msg, class Out, class F>
void invalid(Msg m, F&& change, Reject want) {
  change(m);
  m.crc(message_crc(m));
  Out out{};
  out.q[3] = 77;
  const Reject r = decode(m, out);
  if (r != want) std::printf("got %s, wanted %s\n", to_string(r), to_string(want));
  CHECK(r == want);
  CHECK(out.q[3] == 77);  // a refused sample leaves no trace
}
}  // namespace

int main() {
  const float nan = std::nanf(""), inf = std::numeric_limits<float>::infinity();
  const RobotState s = sample_state();
  const JointCommand c = sample_cmd();
  const LowStateMsg ms = encode(s);
  const LowCmdMsg mc = encode(c, kModeMachine);

  // fixed HG wire positions: slot i is motor i; quaternion w first
  CHECK(mc.mode_machine() == 10 && mc.mode_pr() == 0 && mc.motor_cmd()[15].q() == c.q[15] && mc.motor_cmd()[26].kp() == c.kp[26]);
  CHECK(encode(c, 4).mode_machine() == 4);  // the controller passes on what LowState says
  CHECK(ms.motor_state()[6].q() == s.q[6] && ms.imu_state().quaternion()[0] == 0.5f && ms.imu_state().quaternion()[1] == -0.5f);
  for (int i = kSlots; i < 35; ++i) CHECK(mc.motor_cmd()[i].mode() == 0 && mc.motor_cmd()[i].kp() == 0);

  RobotState s2;
  CHECK(decode(ms, s2) == Reject::kNone);
  CHECK(s2.tick == s.tick && s2.q == s.q && s2.dq == s.dq && s2.tau_est == s.tau_est && s2.motor_err == s.motor_err);
  CHECK(s2.quat_wxyz == s.quat_wxyz && s2.gyro == s.gyro && s2.acc == s.acc && s2.remote == s.remote && s2.mode_machine == 10);
  JointCommand c2;
  CHECK(decode(mc, c2) == Reject::kNone);
  for (int i = 0; i < kSlots; ++i) {
    const bool unused = i == 13 || i == 14 || i == 20 || i == 21 || i == 27 || i == 28;
    if (unused)  // D3: zero on the wire whatever the caller filled in
      CHECK(c2.mode[i] == 0 && c2.q[i] == 0 && c2.dq[i] == 0 && c2.kp[i] == 0 && c2.kd[i] == 0 && c2.tau[i] == 0);
    else
      CHECK(c2.mode[i] == c.mode[i] && c2.q[i] == c.q[i] && c2.dq[i] == c.dq[i] && c2.kp[i] == c.kp[i] && c2.kd[i] == c.kd[i] && c2.tau[i] == c.tau[i]);
  }

  crc_tests<LowStateMsg, RobotState>(ms);
  crc_tests<LowCmdMsg, JointCommand>(mc);

  using S = LowStateMsg;
  using C = LowCmdMsg;
  corrupted<S, RobotState>(ms, [](S& m) { m.version()[1] ^= 1; }, "version");
  corrupted<S, RobotState>(ms, [](S& m) { m.mode_machine(4); }, "mode_machine");
  corrupted<S, RobotState>(ms, [](S& m) { m.tick(m.tick() + 1); }, "tick");
  corrupted<S, RobotState>(ms, [](S& m) { m.imu_state().quaternion()[2] += 0.01f; }, "quat");
  corrupted<S, RobotState>(ms, [](S& m) { m.imu_state().gyroscope()[2] += 0.01f; }, "gyro");
  corrupted<S, RobotState>(ms, [](S& m) { m.imu_state().temperature(9); }, "imu temperature");
  for (int i : {0, 28, 34}) {
    corrupted<S, RobotState>(ms, [i](S& m) { m.motor_state()[i].q() += 0.01f; }, "motor q");
    corrupted<S, RobotState>(ms, [i](S& m) { m.motor_state()[i].mode(1); }, "motor mode");
    corrupted<S, RobotState>(ms, [i](S& m) { m.motor_state()[i].temperature()[1] = 3; }, "motor temperature");
    corrupted<S, RobotState>(ms, [i](S& m) { m.motor_state()[i].reserve()[3] = 3; }, "motor reserve");
    corrupted<C, JointCommand>(mc, [i](C& m) { m.motor_cmd()[i].tau() += 0.5f; }, "cmd tau");
    corrupted<C, JointCommand>(mc, [i](C& m) { m.motor_cmd()[i].mode(9); }, "cmd mode");
    corrupted<C, JointCommand>(mc, [i](C& m) { m.motor_cmd()[i].kd() += 0.5f; }, "cmd kd");
  }
  corrupted<S, RobotState>(ms, [](S& m) { m.wireless_remote()[39] ^= 1; }, "remote");
  corrupted<S, RobotState>(ms, [](S& m) { m.crc(m.crc() ^ 1); }, "crc");
  corrupted<C, JointCommand>(mc, [](C& m) { m.reserve()[0] = 1; }, "reserve");
  corrupted<C, JointCommand>(LowCmdMsg(), [](C&) {}, "default message");
  corrupted<S, RobotState>(LowStateMsg(), [](S&) {}, "default message");

  {  // LowState: mode_machine and mode_pr are passed on, not checked, as on the robot
    S other = ms;
    other.mode_machine(4), other.mode_pr(1);
    other.crc(message_crc(other));
    RobotState out;
    CHECK(decode(other, out) == Reject::kNone && out.mode_machine == 4 && out.mode_pr == 1);
  }
  invalid<S, RobotState>(ms, [&](S& m) { m.motor_state()[28].q(nan); }, Reject::kNotFinite);
  invalid<S, RobotState>(ms, [&](S& m) { m.motor_state()[0].dq(inf); }, Reject::kNotFinite);
  invalid<S, RobotState>(ms, [&](S& m) { m.motor_state()[7].tau_est(nan); }, Reject::kNotFinite);
  invalid<S, RobotState>(ms, [&](S& m) { m.imu_state().quaternion()[0] = nan; }, Reject::kNotFinite);
  invalid<S, RobotState>(ms, [&](S& m) { m.imu_state().gyroscope()[0] = -inf; }, Reject::kNotFinite);
  invalid<S, RobotState>(ms, [&](S& m) { m.imu_state().accelerometer()[2] = nan; }, Reject::kNotFinite);
  for (int i : {0, 13, 34}) {
    invalid<S, RobotState>(ms, [&](S& m) { m.motor_state()[i].ddq(nan); }, Reject::kNotFinite);
    invalid<S, RobotState>(ms, [&](S& m) { m.motor_state()[i].vol(inf); }, Reject::kNotFinite);
    invalid<C, JointCommand>(mc, [&](C& m) { m.motor_cmd()[i].tau(nan); }, Reject::kNotFinite);
  }
  invalid<S, RobotState>(ms, [&](S& m) { m.imu_state().rpy()[1] = nan; }, Reject::kNotFinite);
  invalid<S, RobotState>(ms, [](S& m) { m.imu_state().quaternion({0, 0, 0, 0}); }, Reject::kQuaternion);
  invalid<S, RobotState>(ms, [](S& m) { m.imu_state().quaternion({0.89f, 0, 0, 0}); }, Reject::kQuaternion);
  invalid<S, RobotState>(ms, [](S& m) { m.imu_state().quaternion({0, 1.11f, 0, 0}); }, Reject::kQuaternion);
  invalid<C, JointCommand>(mc, [](C& m) { m.mode_machine(4); }, Reject::kBadModeMachine);
  invalid<C, JointCommand>(mc, [](C& m) { m.mode_pr(1); }, Reject::kBadModePr);
  invalid<C, JointCommand>(mc, [&](C& m) { m.motor_cmd()[28].kp(nan); }, Reject::kNotFinite);
  invalid<C, JointCommand>(mc, [&](C& m) { m.motor_cmd()[0].q(inf); }, Reject::kNotFinite);
  for (float n : {0.91f, 1.09f}) {  // inside the accepted norm band
    LowStateMsg m = ms;
    m.imu_state().quaternion({n, 0, 0, 0});
    m.crc(message_crc(m));
    CHECK(decode(m, s2) == Reject::kNone);
  }

  // buffer: only valid samples become visible; rejections are counted and the streak resets
  StateBuffer b;
  CHECK(!b.latest() && b.accepted() == 0);
  LowStateMsg bad = ms;
  bad.tick(1);
  CHECK(b.admit(bad) == Reject::kCrc && !b.latest() && b.reject_consecutive() == 1);
  const int64_t t0 = now_ns();
  CHECK(b.admit(ms) == Reject::kNone);
  const auto first = b.latest();
  CHECK(first && first->value.tick == s.tick && first->rx_ns >= t0 && first->rx_ns <= now_ns());
  CHECK(b.reject_consecutive() == 0 && b.reject_total() == 1 && b.rejected(Reject::kCrc) == 1);
  b.admit(bad), b.admit(bad), b.admit(bad);
  CHECK(b.latest() == first && b.reject_consecutive() == 3 && b.reject_total() == 4 && b.accepted() == 1);
  RobotState s3 = s;
  s3.tick = 7;
  b.admit(encode(s3));
  CHECK(b.latest()->value.tick == 7 && first->value.tick == s.tick);  // snapshots are immutable

  // gaps are measured between receptions, so a short one cannot hide between two polls
  StateBuffer g;
  g.admit(ms), g.admit(ms);
  CHECK(g.take_new_gaps().empty() && g.gap_summary().count == 0);
  usleep(30000);
  g.admit(bad);  // an invalid sample does not close the gap
  CHECK(g.take_new_gaps().empty() && g.gap_summary().count == 1);  // still open
  g.admit(ms), g.admit(ms);
  usleep(21000);
  g.admit(ms);
  CHECK(g.gap_summary().unreported.size() == 2);  // what a program ending now still has to report
  const auto gaps = g.take_new_gaps();  // both, although nothing polled in between
  CHECK(gaps.size() == 2 && gaps[0] >= 30'000'000 && gaps[1] >= 21'000'000);
  CHECK(g.take_new_gaps().empty() && g.gap_summary().unreported.empty());
  CHECK(g.gap_summary().count == 2 && g.gap_summary().longest_ns == std::max(gaps[0], gaps[1]));
  return test_result("test_state_io");
}
