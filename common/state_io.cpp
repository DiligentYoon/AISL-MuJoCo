#include "common/state_io.h"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <unitree/dds_wrapper/common/crc.h>

namespace g1 {
namespace {

// Plain mirrors of the IDL classes (same member order and types, hence the same layout), so that the bytes that enter
// the CRC, padding included, are fully defined.
struct WireMotorCmd {
  uint8_t mode;
  float q, dq, tau, kp, kd;
  uint32_t reserve;
};
struct WireLowCmd {
  uint8_t mode_pr, mode_machine;
  WireMotorCmd motor[35];
  uint32_t reserve[4];
  uint32_t crc;
};
struct WireImu {
  float quat[4], gyro[3], acc[3], rpy[3];
  int16_t temperature;
};
struct WireMotorState {
  uint8_t mode;
  float q, dq, ddq, tau_est;
  int16_t temperature[2];
  float vol;
  uint32_t sensor[2], motorstate, reserve[4];
};
struct WireLowState {
  uint32_t version[2];
  uint8_t mode_pr, mode_machine;
  uint32_t tick;
  WireImu imu;
  WireMotorState motor[35];
  uint8_t remote[40];
  uint32_t reserve[4];
  uint32_t crc;
};
static_assert(sizeof(WireMotorCmd) == sizeof(unitree_hg::msg::dds_::MotorCmd_));
static_assert(sizeof(WireLowCmd) == sizeof(LowCmdMsg));
static_assert(sizeof(WireImu) == sizeof(unitree_hg::msg::dds_::IMUState_));
static_assert(sizeof(WireMotorState) == sizeof(unitree_hg::msg::dds_::MotorState_));
static_assert(sizeof(WireLowState) == sizeof(LowStateMsg));
static_assert(offsetof(WireLowCmd, crc) == sizeof(WireLowCmd) - 4 && offsetof(WireLowState, crc) == sizeof(WireLowState) - 4);

template <class Wire>
uint32_t crc_of(const Wire& w) {
  std::array<uint32_t, sizeof(Wire) / 4> words;
  std::memcpy(words.data(), &w, sizeof w);
  return crc32_core(words.data(), static_cast<uint32_t>(words.size() - 1));
}

template <class Dst, class Src>
void copy(Dst& dst, const Src& src) {
  static_assert(sizeof(Dst) == sizeof(Src));
  std::memcpy(&dst, src.data(), sizeof dst);
}

bool finite(std::initializer_list<float> v) {
  for (float x : v)
    if (!std::isfinite(x)) return false;
  return true;
}
}  // namespace

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void finish_process(int code) {
  std::fflush(nullptr);
  std::_Exit(code);
}

uint32_t message_crc(const LowCmdMsg& m) {
  WireLowCmd w;
  std::memset(&w, 0, sizeof w);
  w.mode_pr = m.mode_pr();
  w.mode_machine = m.mode_machine();
  for (size_t i = 0; i < 35; ++i) {
    const auto& a = m.motor_cmd()[i];
    auto& b = w.motor[i];
    b.mode = a.mode(), b.q = a.q(), b.dq = a.dq(), b.tau = a.tau(), b.kp = a.kp(), b.kd = a.kd(), b.reserve = a.reserve();
  }
  copy(w.reserve, m.reserve());
  return crc_of(w);
}

uint32_t message_crc(const LowStateMsg& m) {
  WireLowState w;
  std::memset(&w, 0, sizeof w);
  copy(w.version, m.version());
  w.mode_pr = m.mode_pr();
  w.mode_machine = m.mode_machine();
  w.tick = m.tick();
  const auto& u = m.imu_state();
  copy(w.imu.quat, u.quaternion());
  copy(w.imu.gyro, u.gyroscope());
  copy(w.imu.acc, u.accelerometer());
  copy(w.imu.rpy, u.rpy());
  w.imu.temperature = u.temperature();
  for (size_t i = 0; i < 35; ++i) {
    const auto& a = m.motor_state()[i];
    auto& b = w.motor[i];
    b.mode = a.mode(), b.q = a.q(), b.dq = a.dq(), b.ddq = a.ddq(), b.tau_est = a.tau_est(), b.vol = a.vol();
    b.motorstate = a.motorstate();
    copy(b.temperature, a.temperature());
    copy(b.sensor, a.sensor());
    copy(b.reserve, a.reserve());
  }
  copy(w.remote, m.wireless_remote());
  copy(w.reserve, m.reserve());
  return crc_of(w);
}

LowCmdMsg encode(const JointCommand& c) {
  LowCmdMsg m;
  m.mode_pr(kModePr);
  m.mode_machine(kModeMachine);
  for (size_t i = 0; i < kSlots; ++i) {
    if (std::find(kUnusedSlots.begin(), kUnusedSlots.end(), static_cast<int>(i)) != kUnusedSlots.end()) continue;
    auto& a = m.motor_cmd()[i];
    a.mode(c.mode[i]);
    a.q(c.q[i]);
    a.dq(c.dq[i]);
    a.tau(c.tau[i]);
    a.kp(c.kp[i]);
    a.kd(c.kd[i]);
  }
  m.crc(message_crc(m));
  return m;
}

LowStateMsg encode(const RobotState& s) {
  LowStateMsg m;
  m.mode_pr(s.mode_pr);
  m.mode_machine(s.mode_machine);
  m.tick(s.tick);
  auto& u = m.imu_state();
  u.quaternion(s.quat_wxyz);
  u.gyroscope(s.gyro);
  u.accelerometer(s.acc);
  const float w = s.quat_wxyz[0], x = s.quat_wxyz[1], y = s.quat_wxyz[2], z = s.quat_wxyz[3];
  u.rpy({std::atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), std::asin(std::fmin(1.f, std::fmax(-1.f, 2 * (w * y - z * x)))),
         std::atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))});
  for (size_t i = 0; i < kSlots; ++i) {
    auto& a = m.motor_state()[i];
    a.q(s.q[i]);
    a.dq(s.dq[i]);
    a.tau_est(s.tau_est[i]);
    a.motorstate(s.motor_err[i]);
  }
  m.wireless_remote(s.remote);
  m.crc(message_crc(m));
  return m;
}

const char* to_string(Reject r) {
  switch (r) {
    case Reject::kNone: return "valid";
    case Reject::kCrc: return "crc";
    case Reject::kNotFinite: return "not finite";
    case Reject::kQuaternion: return "quaternion norm";
    case Reject::kBadModeMachine: return "mode_machine";
    case Reject::kBadModePr: return "mode_pr";
    case Reject::kCount: break;
  }
  return "?";
}

Reject decode(const LowStateMsg& m, RobotState& out) {
  if (m.crc() != message_crc(m)) return Reject::kCrc;
  if (m.mode_machine() != kModeMachine) return Reject::kBadModeMachine;
  if (m.mode_pr() != kModePr) return Reject::kBadModePr;
  RobotState s;
  s.tick = m.tick();
  s.mode_machine = m.mode_machine();
  s.mode_pr = m.mode_pr();
  for (const auto& a : m.motor_state())
    if (!finite({a.q(), a.dq(), a.ddq(), a.tau_est(), a.vol()})) return Reject::kNotFinite;
  for (size_t i = 0; i < kSlots; ++i) {
    const auto& a = m.motor_state()[i];
    s.q[i] = a.q();
    s.dq[i] = a.dq();
    s.tau_est[i] = a.tau_est();
    s.motor_err[i] = a.motorstate();
  }
  const auto& u = m.imu_state();
  double n2 = 0;
  for (float v : u.quaternion()) {
    if (!std::isfinite(v)) return Reject::kNotFinite;
    n2 += static_cast<double>(v) * v;
  }
  for (size_t i = 0; i < 3; ++i)
    if (!finite({u.gyroscope()[i], u.accelerometer()[i], u.rpy()[i]})) return Reject::kNotFinite;
  const double norm = std::sqrt(n2);
  if (!(norm >= 0.9 && norm <= 1.1)) return Reject::kQuaternion;
  s.quat_wxyz = u.quaternion();
  s.gyro = u.gyroscope();
  s.acc = u.accelerometer();
  s.remote = m.wireless_remote();
  out = s;
  return Reject::kNone;
}

Reject decode(const LowCmdMsg& m, JointCommand& out) {
  if (m.crc() != message_crc(m)) return Reject::kCrc;
  if (m.mode_machine() != kModeMachine) return Reject::kBadModeMachine;
  if (m.mode_pr() != kModePr) return Reject::kBadModePr;
  JointCommand c;
  for (const auto& a : m.motor_cmd())
    if (!finite({a.q(), a.dq(), a.tau(), a.kp(), a.kd()})) return Reject::kNotFinite;
  for (size_t i = 0; i < kSlots; ++i) {
    const auto& a = m.motor_cmd()[i];
    c.mode[i] = a.mode();
    c.q[i] = a.q();
    c.dq[i] = a.dq();
    c.tau[i] = a.tau();
    c.kp[i] = a.kp();
    c.kd[i] = a.kd();
  }
  out = c;
  return Reject::kNone;
}

}  // namespace g1
