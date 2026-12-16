#include "ctrl/controller.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace g1 {
namespace {
using clock = std::chrono::steady_clock;
}

std::array<float, kJoints> action_to_target(const Config& cfg, const std::array<float, kJoints>& action) {
  std::array<float, kJoints> q{};
  const auto scale = static_cast<float>(cfg.policy.action_scale);
  size_t k = 0;
  for (const auto* order : {&cfg.policy.arm, &cfg.policy.leg})
    for (int joint : *order) q[joint] = static_cast<float>(cfg.joints[joint].q_default) + scale * action[k++];
  return q;
}

double DurationStats::quantile_ms(double q) const {
  const auto want = static_cast<uint64_t>(std::ceil(q * static_cast<double>(n_)));
  uint64_t seen = 0;
  for (size_t i = 0; i < bins_.size(); ++i)
    if ((seen += bins_[i]) >= want && n_) return static_cast<double>(i + 1) * 0.01;
  return 0;
}

std::string DurationStats::text() const {
  char buf[160];
  std::snprintf(buf, sizeof buf, "n %llu mean %.3f p50 %.2f p99 %.2f p99.9 %.2f max %.3f ms", static_cast<unsigned long long>(n_),
                n_ ? sum_ / static_cast<double>(n_) * 1e-6 : 0.0, quantile_ms(0.5), quantile_ms(0.99), quantile_ms(0.999),
                static_cast<double>(max_) * 1e-6);
  return buf;
}

Controller::Controller(const Config& cfg, ControllerOptions opt)
    : cfg_(cfg), opt_(std::move(opt)), fsm_(cfg, opt_.hardware, opt_.entry, opt_.policy != nullptr) {
  if (!opt_.command) throw std::runtime_error("controller: no command source");
  if (opt_.hardware && !opt_.authority) throw std::runtime_error("controller: hardware mode without motion-service check");
}

void Controller::start() {
  state_sub_.InitChannel([this](const void* m) { states_.admit(*static_cast<const LowStateMsg*>(m)); });
  cmd_sub_.InitChannel([this](const void* m) { own_.received(*static_cast<const LowCmdMsg*>(m)); });
  cmd_pub_.InitChannel();
  if (opt_.policy) policy_thread_ = std::thread([this] { policy_loop(); });
  control_thread_ = std::thread([this] { control_loop(); });
}

void Controller::event(const std::string& s, const StateBuffer::Sample* seen) {
  char at[80];
  std::snprintf(at, sizeof at, " [t %.4f s, LowState tick %lld]", static_cast<double>(now_ns()) * 1e-9, seen ? static_cast<long long>(seen->value.tick) : -1LL);
  const std::lock_guard<std::mutex> lock(event_mutex_);
  events_.push_back(s + at);
}

std::vector<std::string> Controller::take_events() {
  const std::lock_guard<std::mutex> lock(event_mutex_);
  return std::exchange(events_, {});
}

void Controller::set_epoch(uint64_t epoch) {
  if (rl_epoch_ == epoch) return;
  {
    const std::lock_guard<std::mutex> lock(epoch_mutex_);
    rl_epoch_ = epoch;
  }
  epoch_cv_.notify_one();
}

void Controller::control_loop() {
  const auto dt = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(cfg_.timing.ctrl_dt));
  auto next = clock::now();
  int64_t last = 0;
  try {
    while (true) {
      FsmInput in;
      in.req = requests_.drain();
      const auto snapshot = states_.snapshot();
      in.state = snapshot.sample;
      in.reject_consecutive = snapshot.reject_consecutive;
      in.last_foreign_ns = own_.last_foreign_ns();
      if (opt_.authority) in.authority = opt_.authority();
      in.policy_fault_epoch = policy_fault_epoch_;
      {
        const std::lock_guard<std::mutex> lock(target_mutex_);
        in.target = target_;
      }
      in.now_ns = now_ns();  // after the snapshots, so that no age is negative
      if (opt_.hardware && in.state && remote_stop(in.state->value.remote)) in.req.stop = true;

      const FsmOutput out = fsm_.tick(in);
      state_ = fsm_.state();
      set_epoch(out.rl_epoch);
      if (out.publish) {
        const LowCmdMsg m = encode(out.cmd);
        own_.about_to_send(m.crc());
        if (!cmd_pub_.Write(m)) ++write_errors_, own_.send_failed();
        if (in.state) state_age_.add(in.now_ns - in.state->rx_ns);
        if (out.rl_epoch && in.target && in.target->epoch == out.rl_epoch) target_age_.add(in.now_ns - in.target->state_rx_ns);
      }
      for (const auto& e : fsm_.take_events()) event(e, in.state.get());
      if (out.finished) break;

      if (last) control_period_.add(in.now_ns - last);
      last = in.now_ns;
      next += dt;
      if (const auto now = clock::now(); now > next) {
        ++control_late_;
        next = now;  // no burst of catch-up cycles
      }
      std::this_thread::sleep_until(next);
    }
  } catch (const std::exception& e) {
    event(std::string("control thread stopped, publishing ended: ") + e.what(), states_.latest().get());
    failed_ = true;
  }
  set_epoch(0);
  finished_ = true;
}

void Controller::policy_loop() {
  const auto dt = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(cfg_.timing.policy_dt));
  uint64_t served = 0;
  while (true) {
    uint64_t epoch = 0;
    {
      std::unique_lock<std::mutex> lock(epoch_mutex_);
      epoch_cv_.wait(lock, [&] { return quit_policy_ || (rl_epoch_ != 0 && rl_epoch_ != served); });
      if (quit_policy_) break;
      epoch = rl_epoch_;
    }
    served = epoch;
    try {
      opt_.policy->reset();
      auto next = clock::now();
      int64_t last = 0, first_visible = 0;
      for (uint64_t k = 0; rl_epoch_ == epoch && !quit_policy_;) {
        const int64_t t0 = now_ns();
        const auto [s, rejects] = states_.snapshot();
        // an invalid state is never used; the control thread sees the same condition and leaves RL
        if (state_valid(cfg_, s.get(), rejects, t0)) {
          const double t = static_cast<double>(k) * cfg_.timing.policy_dt;
          const VelocityCommand command = opt_.command->at(t);
          auto target = std::make_shared<PolicyTarget>();
          target->epoch = epoch;
          target->state_rx_ns = s->rx_ns;
          target->action = opt_.policy->act(s->value, command);
          for (float a : target->action)
            if (!std::isfinite(a)) throw std::runtime_error("non-finite action");
          target->q_target = action_to_target(cfg_, target->action);
          {
            // stamped while holding the lock: a control cycle sees the target or waits here, so no cycle can miss a
            // target that carries an earlier time
            const std::lock_guard<std::mutex> lock(target_mutex_);
            if (!first_visible) first_visible = now_ns();
            target->epoch_first_ns = first_visible;
            target_ = target;
          }
          const int64_t took = now_ns() - t0;
          inference_.add(took);
          if (opt_.record)
            records_.push_back({t, epoch, command, s->value, target->action, target->q_target, static_cast<double>(t0) * 1e-9,
                                static_cast<double>(t0 - s->rx_ns) * 1e-6, static_cast<double>(took) * 1e-6});
          ++k;
        }
        if (last) policy_period_.add(t0 - last);
        last = t0;
        next += dt;
        if (const auto now = clock::now(); now > next) {
          ++policy_late_;
          next = now;
        }
        std::this_thread::sleep_until(next);
      }
    } catch (const std::exception& e) {
      event(std::string("policy error: ") + e.what(), states_.latest().get());
      policy_fault_epoch_ = epoch;
    }
  }
  policy_ended_ = true;
}

bool Controller::join() {
  if (control_thread_.joinable()) control_thread_.join();
  {
    const std::lock_guard<std::mutex> lock(epoch_mutex_);
    quit_policy_ = true;
  }
  epoch_cv_.notify_one();
  if (!policy_thread_.joinable()) return !policy_stuck_;
  for (int i = 0; i < 100 && !policy_ended_; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  if (!policy_ended_) {
    policy_thread_.detach();
    policy_stuck_ = true;
    return false;
  }
  policy_thread_.join();
  return true;
}

std::string Controller::timing_report() const {
  std::string s;
  s += "control period    " + control_period_.text() + ", late " + std::to_string(control_late_) + "\n";
  s += "LowState age      " + state_age_.text() + " (at command time)\n";
  s += "policy period     " + policy_period_.text() + ", late " + std::to_string(policy_late_) + "\n";
  s += "policy step       " + inference_.text() + "\n";
  s += "target state age  " + target_age_.text() + " (state used by the applied target, at command time)\n";
  s += "LowState accepted " + std::to_string(states_.accepted()) + ", rejected " + std::to_string(states_.reject_total()) +
       ", write errors " + std::to_string(write_errors_) + "\n";
  return s;
}

}  // namespace g1
