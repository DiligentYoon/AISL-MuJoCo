// Observation and action processing with synthetic states, and the real policy end to end.
#include <algorithm>
#include <cmath>

#include "check.h"
#include "ctrl/controller.h"
#include "ctrl/policy/onnx_policy.h"

using namespace g1;

int main() {
  const Config cfg = Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");
  CHECK(cfg.policy.obs_arm == 264 && cfg.policy.obs_leg == 282 && cfg.policy.obs_dim() == 546);
  CHECK(cfg.policy.arm.size() == 11 && cfg.policy.leg.size() == 12 && cfg.policy.history == 5);

  // a state in which every quantity differs; unused slots get a value that must not matter
  RobotState state;
  state.q.fill(77.f), state.dq.fill(-77.f);
  for (int i = 0; i < kJoints; ++i) {
    state.q[cfg.joints[i].slot] = 0.1f + 0.01f * static_cast<float>(i);
    state.dq[cfg.joints[i].slot] = -0.2f - 0.02f * static_cast<float>(i);
  }
  state.quat_wxyz = {0.9f, 0.1f, -0.2f, 0.3f};  // not normalized: the gravity direction normalizes it
  state.gyro = {0.4f, -0.5f, 0.6f};
  const VelocityCommand command{0.7f, 0.f, -0.3f};
  // gravity (0, 0, -1) of the world seen from the body, computed here without projected_gravity(): q* (0, v) q of the
  // normalized quaternion, world from body
  const auto gravity = [&] {
    using Q = std::array<double, 4>;
    const auto mul = [](const Q& a, const Q& b) {
      return Q{a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
               a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
    };
    Q q{};
    double n = 0;
    for (int i = 0; i < 4; ++i) n += static_cast<double>(state.quat_wxyz[i]) * state.quat_wxyz[i];
    for (int i = 0; i < 4; ++i) q[i] = state.quat_wxyz[i] / std::sqrt(n);
    const Q v = mul(mul({q[0], -q[1], -q[2], -q[3]}, {0, 0, 0, -1}), q);
    return std::array<double, 3>{v[1], v[2], v[3]};
  }();

  // 1. layout of one frame: gyro, gravity, command, sin / cos of the phase, q - q_default, dq, previous raw action;
  //    then the 5 previous frames, oldest first, all zero at the start of an episode
  ObsBuilder b(cfg);
  std::array<float, kJoints> action{};
  for (int i = 0; i < kJoints; ++i) action[i] = 0.05f * static_cast<float>(i) - 0.3f;
  std::vector<float> first;
  for (int k = 0; k < 3; ++k) {
    const std::vector<float> obs = b.step(state, command);
    CHECK(obs.size() == 546);
    if (k == 0) first = obs;
    const double angle = 2 * 3.14159265358979323846 * k / 100;  // phase period 1 s = 100 steps
    for (int agent = 0; agent < 2; ++agent) {
      const auto& joints = agent ? cfg.policy.leg : cfg.policy.arm;
      const size_t n = joints.size(), at = agent ? 264 : 0, first_action = agent ? 11 : 0;
      const float* f = obs.data() + at;
      for (int i = 0; i < 3; ++i) CHECK(f[i] == state.gyro[i]);
      for (int i = 0; i < 3; ++i) CHECK_NEAR(f[3 + i], gravity[i], 1e-7);
      CHECK(f[6] == command.vx && f[7] == command.vy && f[8] == command.wz);
      CHECK_NEAR(f[9], std::sin(angle), 1e-6);
      CHECK_NEAR(f[10], std::cos(angle), 1e-6);
      for (size_t i = 0; i < n; ++i) {
        const JointSpec& j = cfg.joints[joints[i]];
        CHECK(f[11 + i] == state.q[j.slot] - static_cast<float>(j.q_default));
        CHECK(f[11 + n + i] == state.dq[j.slot]);
        CHECK(f[11 + 2 * n + i] == (k == 0 ? 0.f : action[first_action + i]));  // raw action of the previous step
      }
      const size_t frame = 11 + 3 * n;
      CHECK((agent ? 282 : 264) == static_cast<int>(6 * frame));
      for (int h = 0; h < 5; ++h) {  // history slot h holds step k - 5 + h
        const int step = k - 5 + h;
        const float* old = f + frame * static_cast<size_t>(1 + h);
        CHECK(step < 0 ? std::all_of(old, old + frame, [](float v) { return v == 0; }) : old[9] == static_cast<float>(std::sin(2 * 3.14159265358979323846 * step / 100)));
      }
    }
    b.set_action(action);
  }

  // 2. reset in the middle of a phase period: phase, previous action and history start again from zero
  for (int k = 0; k < 37; ++k) b.step(state, command), b.set_action(action);
  b.reset();
  CHECK(b.step(state, command) == first);

  // 3. a command that changes during the episode: the current one in both current frames, each old one in its history slot
  b.reset();
  const auto changing = [](int k) { return VelocityCommand{0.1f * static_cast<float>(k + 1), 0.01f * static_cast<float>(k + 1), -0.05f * static_cast<float>(k + 1)}; };
  for (int k = 0; k < 8; ++k) {
    const auto& obs = b.step(state, changing(k));
    for (int agent = 0; agent < 2; ++agent)
      for (int f = 0; f < 6; ++f) {  // frame 0: step k; frames 1..5: steps k-5..k-1, zero before the episode
        const int step = f == 0 ? k : k - 6 + f;
        const VelocityCommand want = step < 0 ? VelocityCommand{} : changing(step);
        const size_t at = static_cast<size_t>((agent ? 264 : 0) + f * (agent ? 47 : 44) + 6);
        CHECK(obs[at] == want.vx && obs[at + 1] == want.vy && obs[at + 2] == want.wz);
      }
  }

  // 3b. a stop command (vx = vy = wz = 0) masks sin and cos of the phase to 0 and holds the phase at 0
  {
    b.reset();
    const auto check_phase = [](const std::vector<float>& obs, int frame, int step, bool moving) {
      const double angle = 2 * 3.14159265358979323846 * (step % 100) / 100;
      for (int agent = 0; agent < 2; ++agent) {
        const size_t at = static_cast<size_t>((agent ? 264 : 0) + frame * (agent ? 47 : 44) + 9);
        if (moving) {
          CHECK_NEAR(obs[at], std::sin(angle), 1e-6);
          CHECK_NEAR(obs[at + 1], std::cos(angle), 1e-6);
        } else {
          CHECK(obs[at] == 0 && obs[at + 1] == 0);
        }
      }
    };
    const VelocityCommand turn{0, 0, 0.3f};
    for (int k = 0; k < 37; ++k) check_phase(b.step(state, {}), 0, 0, false);  // stop
    int walked = 0;  // steps since the command came back
    for (const VelocityCommand c : {VelocityCommand{0.5f, 0, 0}, VelocityCommand{0, 0.1f, 0}, VelocityCommand{0, 0, -0.5f}}) {
      const auto& obs = b.step(state, c);  // any one component moves; the first such step is at phase 0
      check_phase(obs, 0, walked, true);
      check_phase(obs, 5, walked - 1, walked > 0);  // the newest history frame, as it was observed
      check_phase(obs, 1, 0, false);                // an older one: still a stop step, masked
      ++walked;
    }
    for (; walked < 120; ++walked) check_phase(b.step(state, turn), 0, walked, true);  // wraps after a period
    // A stop of one step in the middle of a period: masked, then walking restarts at phase 0, not at 20 or 21.
    check_phase(b.step(state, {}), 0, 0, false);
    check_phase(b.step(state, turn), 0, 0, true);
    check_phase(b.step(state, turn), 0, 1, true);
    for (int k = 0; k < 7; ++k) check_phase(b.step(state, {}), 0, 0, false);
    for (int k = 0; k < 140; ++k) {  // alternating every 7 steps: each walking run counts from phase 0 again
      const bool moving = (k / 7) % 2 == 0;
      check_phase(b.step(state, moving ? turn : VelocityCommand{}), 0, k % 7, moving);
    }
    for (int k = 0; k < 9; ++k) check_phase(b.step(state, turn), 0, k, true);
    b.reset();
    check_phase(b.step(state, command), 0, 0, true);
  }

  // 4. action -> target: q_default + 0.5 * a in joint order, also far beyond the joint limits (no clamp)
  std::array<float, kJoints> big{};
  for (int i = 0; i < kJoints; ++i) big[i] = (i % 2 ? -10.f : 10.f) - static_cast<float>(i);
  const auto t = action_to_target(cfg, big);
  size_t k = 0;
  for (const auto* order : {&cfg.policy.arm, &cfg.policy.leg})
    for (int joint : *order) CHECK(t[joint] == static_cast<float>(cfg.joints[joint].q_default) + 0.5f * big[k++]);

  Config odd = cfg;
  odd.policy.phase_period_s = 1.005;
  bool threw = false;
  try {
    ObsBuilder x(odd);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);

  // 5. the real policy: the same as observation builder + runner by hand, deterministic after a reset
  need_file(cfg.policy.onnx);
  OnnxPolicy policy(cfg);
  OrtRunner runner(cfg.policy);
  ObsBuilder by_hand(cfg);
  std::vector<std::array<float, kJoints>> actions;
  for (int pass = 0; pass < 2; ++pass) {
    policy.reset();
    by_hand.reset();
    for (int step = 0; step < 50; ++step) {
      const auto a = policy.act(state, command);
      std::vector<float> raw;
      runner.run(by_hand.step(state, command), raw);
      std::array<float, kJoints> want{};
      std::copy(raw.begin(), raw.end(), want.begin());
      by_hand.set_action(want);
      CHECK(a == want);
      if (pass == 0) actions.push_back(a);
      else CHECK(a == actions[static_cast<size_t>(step)]);
    }
  }
  double amax = 0;
  for (const auto& a : actions)
    for (float v : a) amax = std::isfinite(v) ? std::max(amax, std::fabs(static_cast<double>(v))) : INFINITY;
  std::printf("real policy: max |action| %.3f over 50 steps\n", amax);
  CHECK(amax > 0.01 && std::isfinite(amax));  // not zeros, nothing infinite
  return test_result("test_policy");
}
