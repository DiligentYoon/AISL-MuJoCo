#include "ctrl/policy/obs_builder.h"

#include <cmath>
#include <stdexcept>

#include "common/orientation.h"

namespace g1 {
namespace {
constexpr double kPi = 3.14159265358979323846;
}

ObsBuilder::ObsBuilder(const Config& cfg) : history_(static_cast<size_t>(cfg.policy.history)) {
  size_t first = 0;
  for (size_t i = 0; i < 2; ++i) {
    for (int joint : i == 0 ? cfg.policy.arm : cfg.policy.leg) {
      agents_[i].slot.push_back(cfg.joints[joint].slot);
      agents_[i].q_default.push_back(static_cast<float>(cfg.joints[joint].q_default));
    }
    agents_[i].first_action = first;
    first += agents_[i].slot.size();
  }
  const double steps = cfg.policy.phase_period_s / cfg.timing.policy_dt;
  period_steps_ = static_cast<int>(std::lround(steps));
  if (period_steps_ < 1 || std::fabs(steps - period_steps_) > 1e-6)
    throw std::runtime_error("policy.phase_period_s is not a whole number of policy steps");
  obs_.reserve(static_cast<size_t>(cfg.policy.obs_dim()));
  reset();
}

void ObsBuilder::reset() {
  step_ = 0;
  previous_.fill(0);
  for (auto& a : agents_) a.history.assign(history_, std::vector<float>(11 + 3 * a.slot.size(), 0.f));
}

const std::vector<float>& ObsBuilder::step(const RobotState& s, const VelocityCommand& c) {
  const auto g = projected_gravity(s.quat_wxyz);
  // Stop command (every component exactly 0): sin and cos of the phase are 0.
  const bool stopped = c.vx == 0 && c.vy == 0 && c.wz == 0;
  const double stop_mask = stopped ? 0.0 : 1.0;
  // Training accumulates phase += 1/100 in float32 and resets it every 100 steps; the exact value differs by < 1e-6.
  const double angle = 2 * kPi * step_ / period_steps_;
  // Held at 0 during a stop command, so the first step with a command again starts the gait at phase 0.
  step_ = stopped ? 0 : (step_ + 1) % period_steps_;

  obs_.clear();
  for (auto& a : agents_) {
    std::vector<float> f;
    f.reserve(11 + 3 * a.slot.size());
    f.insert(f.end(), s.gyro.begin(), s.gyro.end());
    for (double v : g) f.push_back(static_cast<float>(v));
    f.insert(f.end(), {c.vx, c.vy, c.wz, static_cast<float>(stop_mask * std::sin(angle)), static_cast<float>(stop_mask * std::cos(angle))});
    for (size_t i = 0; i < a.slot.size(); ++i) f.push_back(s.q[a.slot[i]] - a.q_default[i]);
    for (int slot : a.slot) f.push_back(s.dq[slot]);
    for (size_t i = 0; i < a.slot.size(); ++i) f.push_back(previous_[a.first_action + i]);

    obs_.insert(obs_.end(), f.begin(), f.end());
    for (const auto& h : a.history) obs_.insert(obs_.end(), h.begin(), h.end());
    a.history.pop_front();
    a.history.push_back(std::move(f));
  }
  return obs_;
}

}  // namespace g1
