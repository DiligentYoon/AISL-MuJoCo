// DEP-008: observation and action processing against the recorded training environment (O2 E006, 300 steps, no reset).
#include <algorithm>
#include <cmath>

#include "check.h"
#include "ctrl/controller.h"
#include "ctrl/policy/onnx_policy.h"
#include "o2_samples.h"

using namespace g1;

namespace {
// Largest |a - b| so far; a value that is not finite counts as an infinite error.
struct Worst {
  double e = 0;
  int at = 0;
  void add(double a, double b, int where = 0) {
    const double d = std::isfinite(a) && std::isfinite(b) ? std::fabs(a - b) : INFINITY;
    if (d > e) e = d, at = where;
  }
};
}  // namespace

int main() {
  Worst probe;
  probe.add(1, 1), probe.add(std::nan(""), 1), probe.add(1, 1);
  CHECK(probe.e > 1e-5);

  const Config cfg = Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");
  need_file(cfg.policy.onnx);
  need_file(G1_SOURCE_DIR "/tests/data/o2_samples.bin");
  const auto s = O2Samples::load(G1_SOURCE_DIR "/tests/data/o2_samples.bin");
  CHECK(s.rows == 300);
  for (int i = 0; i < kJoints; ++i) CHECK(s.joints[i] == cfg.joints[i].name);
  for (int k = 0; k < s.rows; ++k) CHECK(s["done"].row(k)[0] == 0);  // one episode, from its first step

  const auto state = [&](int k) {  // raw recorded state in SDK slots; unused slots get a value that must not matter
    RobotState r;
    r.q.fill(77.f), r.dq.fill(-77.f);
    std::copy_n(s["quat_wxyz"].row(k), 4, r.quat_wxyz.begin());
    std::copy_n(s["gyro"].row(k), 3, r.gyro.begin());
    for (int i = 0; i < kJoints; ++i) r.q[cfg.joints[i].slot] = s["q"].row(k)[i], r.dq[cfg.joints[i].slot] = s["dq"].row(k)[i];
    return r;
  };
  const auto command = [&](int k) { const float* c = s["command"].row(k); return VelocityCommand{c[0], c[1], c[2]}; };

  // 1. observation from the raw state and the recorded previous action; twice, with a reset in between
  ObsBuilder b(cfg);
  std::vector<float> first;
  for (int pass = 0; pass < 2; ++pass) {
    Worst worst;
    for (int k = 0; k < s.rows; ++k) {
      const auto& obs = b.step(state(k), command(k));
      CHECK(obs.size() == 546);
      if (k == 0 && pass == 0) first = obs;
      if (k == 0) CHECK(obs == first);  // nothing of the earlier episode is left
      for (int i = 0; i < 546; ++i) worst.add(obs[i], s["obs"].row(k)[i], 1000 * k + i);
      std::array<float, kJoints> a{};
      std::copy_n(s["action_onnx"].row(k), kJoints, a.begin());
      b.set_action(a);
    }
    std::printf("observation: max error %.2e (row %d, column %d), limit 1e-5\n", worst.e, worst.at / 1000, worst.at % 1000);
    CHECK(worst.e <= 1e-5);
    for (int k = 0; k < 37; ++k) b.step(state(k), command(k));  // reset in the middle of a phase period
    b.reset();
  }

  // 2. action -> joint position target, all rows, also beyond the soft limits (O12: no clamp)
  Worst worst;
  int beyond = 0;
  for (int k = 0; k < s.rows; ++k) {
    std::array<float, kJoints> a{};
    std::copy_n(s["action_onnx"].row(k), kJoints, a.begin());
    const auto t = action_to_target(cfg, a);
    for (int i = 0; i < kJoints; ++i) {
      worst.add(t[i], s["target"].row(k)[i]);
      beyond += t[i] < cfg.joints[i].soft_pos_lim[0] || t[i] > cfg.joints[i].soft_pos_lim[1];
    }
  }
  std::printf("target: max error %.2e rad, limit 1e-6; %d of %d targets beyond the soft limits\n", worst.e, beyond, s.rows * kJoints);
  CHECK(worst.e <= 1e-6);
  CHECK(beyond > 400);

  // 3. the whole policy: raw state in, action out, feeding back its own actions
  OnnxPolicy policy(cfg);
  for (int pass = 0; pass < 2; ++pass) {
    policy.reset();
    worst = {};
    for (int k = 0; k < s.rows; ++k) {
      const auto a = policy.act(state(k), command(k));
      for (int i = 0; i < kJoints; ++i) worst.add(a[i], s["action_onnx"].row(k)[i]);
    }
    std::printf("policy: max action error %.2e\n", worst.e);
    CHECK(worst.e <= 1e-4);
  }

  // 4. a command that changes during the episode: the current one in both current frames, each old one in its history slot
  b.reset();
  const auto changing = [](int k) { return VelocityCommand{0.1f * static_cast<float>(k + 1), 0.01f * static_cast<float>(k + 1), -0.05f * static_cast<float>(k + 1)}; };
  for (int k = 0; k < 8; ++k) {
    const auto& obs = b.step(state(0), changing(k));
    for (int agent = 0; agent < 2; ++agent)
      for (int f = 0; f < 6; ++f) {  // frame 0: step k; frames 1..5: steps k-5..k-1, zero before the episode
        const int step = f == 0 ? k : k - 6 + f;
        const VelocityCommand want = step < 0 ? VelocityCommand{} : changing(step);
        const size_t at = static_cast<size_t>((agent ? 264 : 0) + f * (agent ? 47 : 44) + 6);
        CHECK(obs[at] == want.vx && obs[at + 1] == want.vy && obs[at + 2] == want.wz);
      }
  }

  Config odd = cfg;
  odd.policy.phase_period_s = 1.005;
  bool threw = false;
  try {
    ObsBuilder x(odd);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  return test_result("test_policy");
}
