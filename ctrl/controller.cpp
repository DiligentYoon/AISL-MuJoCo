#include "ctrl/controller.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace g1 {
namespace {
using clock = std::chrono::steady_clock;
// Long enough to hear the simulator and any other program that commands the motors. What LowState looked like while
// the connection was being made does not count: the last 0.5 s must be free of faults.
constexpr auto kConnecting = std::chrono::milliseconds(1500), kChecked = std::chrono::milliseconds(500);
}  // namespace

JointTarget action_to_target(const Config& cfg, const std::array<float, kJoints>& action) {
  JointTarget q{};
  const auto scale = static_cast<float>(cfg.policy.action_scale);
  size_t k = 0;
  for (const auto* order : {&cfg.policy.arm, &cfg.policy.leg})
    for (int joint : *order) q[joint] = static_cast<float>(cfg.joints[joint].q_default) + scale * action[k++];
  return q;
}

JointTarget default_pose(const Config& cfg) {
  JointTarget q{};
  for (int i = 0; i < kJoints; ++i) q[i] = static_cast<float>(cfg.joints[i].q_default);
  return q;
}

JointCommand position_command(const Config& cfg, const JointTarget& q_target) {
  JointCommand c;  // all zero, mode 0
  for (int i = 0; i < kJoints; ++i) {
    const JointSpec& j = cfg.joints[i];
    c.mode[j.slot] = 1;
    c.q[j.slot] = q_target[i];
    c.kp[j.slot] = static_cast<float>(j.kp);
    c.kd[j.slot] = static_cast<float>(j.kd);
  }
  return c;
}

JointCommand passive_command(const Config& cfg) {
  JointCommand c;
  for (const JointSpec& j : cfg.joints) {
    c.mode[j.slot] = 1;
    c.kd[j.slot] = static_cast<float>(cfg.fsm.passive_kd);
  }
  return c;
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

Controller::Controller(const Config& cfg, ControllerOptions opt) : cfg_(cfg), opt_(std::move(opt)), fsm_(cfg) {
  if (!opt_.policy) throw std::runtime_error("controller: no policy");
  if (!opt_.command) throw std::runtime_error("controller: no command source");
}

void Controller::start() {
  state_sub_.InitChannel([this](const void* m) { states_.admit(*static_cast<const LowStateMsg*>(m)); });
  cmd_sub_.InitChannel([this](const void* m) { own_.received(*static_cast<const LowCmdMsg*>(m)); });
  cmd_pub_.InitChannel();
  policy_thread_ = std::thread([this] { policy_loop(); });
  control_thread_ = std::thread([this] { control_loop(); });
}

FsmInput Controller::read_inputs(const Requests& requests) {
  FsmInput in;
  in.requests = requests;
  in.state = states_.latest();
  for (int64_t gap : states_.take_new_gaps()) in.longest_gap_ns = std::max(in.longest_gap_ns, gap);
  in.last_foreign_ns = own_.last_foreign_ns();  // late, because a foreign command can come at any moment
  in.now_ns = now_ns();                          // last: waiting for any of the above counts as age
  return in;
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
  try {
    // Start checks. An exit counts during the whole time; other keys pressed meanwhile are dropped.
    std::this_thread::sleep_for(kConnecting);
    const bool exit_while_connecting = requests_.drain().exit;
    states_.take_new_gaps();
    std::this_thread::sleep_for(kChecked);
    const FsmInput first = read_inputs({false, false, requests_.drain().exit || exit_while_connecting});
    try {
      fsm_.start(first);
    } catch (const std::runtime_error& e) {
      event(e.what(), first.state.get());
      failed_ = true;
      finished_ = true;
      return;
    }
    for (const auto& e : fsm_.take_events()) event(e, first.state.get());
  } catch (const std::exception& e) {
    event(std::string("control thread stopped before the start: ") + e.what(), states_.latest().get());
    failed_ = true;
    finished_ = true;
    return;
  }

  auto next = clock::now();
  int64_t last = 0;
  try {
    while (true) {
      const FsmInput in = read_inputs(requests_.drain());
      fsm_.update(in);  // safety checks, then the user's requests

      std::shared_ptr<const PolicyTarget> target;
      {
        const std::lock_guard<std::mutex> lock(target_mutex_);
        target = target_;
        if (fsm_.mode() == Mode::RL && policy_fault_epoch_ == fsm_.rl_epoch()) fsm_.check_policy_fault(policy_fault_);
      }
      mode_ = fsm_.mode();
      set_epoch(fsm_.rl_epoch());

      if (!fsm_.finished()) {  // after the end of the exit damping or a loss of authority nothing is sent
        // FixStand and RL hold their target with the training gains; RL uses the newest target of its episode (the
        // default pose until the first one is there), so each one is applied in about 5 control cycles.
        const bool has_target = fsm_.mode() == Mode::RL && target && target->epoch == fsm_.rl_epoch();
        JointCommand cmd;
        switch (fsm_.mode()) {
          case Mode::Passive: cmd = passive_command(cfg_); break;
          case Mode::FixStand: cmd = position_command(cfg_, fsm_.fixstand_target(in.now_ns)); break;
          case Mode::RL: cmd = position_command(cfg_, has_target ? target->q_target : default_pose(cfg_)); break;
          case Mode::Terminated: break;
        }
        const LowCmdMsg m = encode(cmd, in.state->value.mode_machine);  // the start checks guarantee a state
        own_.about_to_send(m.crc());
        if (!cmd_pub_.Write(m)) ++write_errors_, own_.send_failed();
        state_age_.add(in.now_ns - in.state->rx_ns);
        if (has_target) target_age_.add(in.now_ns - target->state_rx_ns);
      }
      for (const auto& e : fsm_.take_events()) event(e, in.state.get());
      if (fsm_.finished()) break;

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
  lost_authority_ = fsm_.lost_authority();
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
      int64_t last = 0;
      for (uint64_t k = 0; rl_epoch_ == epoch && !quit_policy_;) {
        const int64_t t0 = now_ns();
        const auto s = states_.latest();
        // a stale state is never used; the control thread sees the same condition and leaves RL
        if (s && t0 - s->rx_ns <= static_cast<int64_t>(std::llround(cfg_.timing.state_timeout * 1e9))) {
          const double t = static_cast<double>(k) * cfg_.timing.policy_dt;
          const VelocityCommand command = opt_.command->at(t);
          auto target = std::make_shared<PolicyTarget>();
          target->epoch = epoch;
          target->state_rx_ns = s->rx_ns;
          target->action = opt_.policy->act(s->value, command);  // the target itself is not checked, as on the robot
          target->q_target = action_to_target(cfg_, target->action);
          {
            const std::lock_guard<std::mutex> lock(target_mutex_);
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
    } catch (const std::exception& e) {  // the control thread switches to Passive in its next cycle
      const std::lock_guard<std::mutex> lock(target_mutex_);
      policy_fault_epoch_ = epoch;
      policy_fault_ = e.what();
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
