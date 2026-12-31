#include "ctrl/fsm.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace g1 {
namespace {
int64_t ns(double s) { return static_cast<int64_t>(std::llround(s * 1e9)); }
}  // namespace

const char* to_string(Mode mode) {
  switch (mode) {
    case Mode::Passive: return "Passive";
    case Mode::FixStand: return "FixStand";
    case Mode::RL: return "RL";
    case Mode::Terminated: return "Terminated";
  }
  return "?";
}

// ---------------------------------------------------------------------------------------------------- start checks

void Fsm::start(const FsmInput& in) {
  const auto refuse_start = [](const std::string& reason) {
    throw std::runtime_error("start refused, nothing was sent: " + reason);
  };
  if (in.requests.exit) refuse_start("exit requested");
  const std::string problem = state_problem(in);
  if (!problem.empty()) refuse_start("LowState: " + problem);
  if (in.last_foreign_ns != 0 && in.now_ns - in.last_foreign_ns < kForeignQuietNs) refuse_start("another LowCmd publisher");
  foreign_at_start_ns_ = in.last_foreign_ns;  // from now on any later foreign LowCmd is a loss of authority

  // Pose and time of the first FixStand are taken in the first cycle, so that a delay before it does not shorten the ramp.
  mode_start_ns_ = 0;  // = the first FixStand has not begun yet
  mode_ = Mode::FixStand;
  events_.push_back("start checks passed, FixStand: moving to the default pose");
}

// ------------------------------------------------------------------------------------------------------- one cycle

void Fsm::update(const FsmInput& in) {
  if (mode_ == Mode::FixStand && mode_start_ns_ == 0) begin_fixstand(in);  // the first cycle after the start

  const Fault fault = check_fault(in);
  if (fault.status == FaultStatus::None) {
    user_requests(in);  // only a healthy cycle may activate something
  } else {
    react(fault, in.now_ns);
  }
}

// ------------------------------------------------------------------------------------------------------------ faults

void Fsm::check_policy_fault(const std::string& reason) { go(Mode::Passive, "policy fault: " + reason); }

// The order is the priority: with another publisher not even damping may be sent, and an exit must not be held up by
// anything else.
Fsm::Fault Fsm::check_fault(const FsmInput& in) const {
  // 1. Another program commands the same motors. Compared with the time at the start, not by age: one foreign command
  //    is enough, even if it was over before this cycle looked.
  if (in.last_foreign_ns != foreign_at_start_ns_) return {FaultStatus::Authority, "another LowCmd publisher"};

  // 2. Exit. Once begun, the damping goes on whatever the robot state is.
  if (in.requests.exit || exiting_) return {FaultStatus::Exit, "exit"};

  // 3. The robot state cannot be trusted.
  const std::string problem = state_problem(in);
  if (!problem.empty()) return {FaultStatus::Stale, "LowState: " + problem};
  return {};
}

void Fsm::react(const Fault& fault, int64_t now_ns) {
  switch (fault.status) {
    case FaultStatus::None:
      break;
    case FaultStatus::Stale:
      go(Mode::Passive, fault.reason);  // no effect, and no event, if it is Passive already
      break;
    case FaultStatus::Authority:  // two programs that command the same motors are worse than none
      go(Mode::Terminated, "authority lost; publishing stopped (" + fault.reason + ")");
      lost_authority_ = true;
      break;
    case FaultStatus::Exit:
      if (!exiting_) {
        exiting_ = true;
        exit_start_ns_ = now_ns;
        events_.push_back("exit requested: damping, then stop");
        go(Mode::Passive, "exit");
      } else if (now_ns - exit_start_ns_ >= ns(cfg_.fsm.exit_damping_s)) {
        events_.push_back("exit sequence complete; publishing stopped");
        mode_ = Mode::Terminated;
      }
      break;
  }
}

std::string Fsm::state_problem(const FsmInput& in) const {
  if (!in.state) return "none received";
  // The gap finds an interruption that was already over when this cycle looked.
  const int64_t longest_silence = std::max(in.now_ns - in.state->rx_ns, in.longest_gap_ns);
  if (longest_silence > ns(cfg_.timing.state_timeout)) return "no valid message for 20 ms";
  return "";
}

// ------------------------------------------------------------------------------------------------- user's requests

void Fsm::user_requests(const FsmInput& in) {
  const Requests& r = in.requests;
  switch (mode_) {
    case Mode::Passive:
      if (r.fixstand) {
        begin_fixstand(in);
        go(Mode::FixStand, "user");
      } else if (r.rl) {
        refuse("RL: only from FixStand");
      }
      break;
    case Mode::FixStand:
      if (r.rl) {
        ++epoch_;
        go(Mode::RL, "user");
      }
      break;
    case Mode::RL:  // back to the default pose; the policy episode ends (rl_epoch() 0)
      if (r.fixstand) {
        begin_fixstand(in);
        go(Mode::FixStand, "user");
      }
      break;
    case Mode::Terminated:
      break;
  }
}

// Start where the joints are, so that the command does not jump.
void Fsm::begin_fixstand(const FsmInput& in) {
  for (int i = 0; i < kJoints; ++i) fixstand_start_q_[i] = in.state->value.q[cfg_.joints[i].slot];
  mode_start_ns_ = in.now_ns;
}

void Fsm::go(Mode mode, const std::string& reason) {
  if (mode == mode_) return;
  events_.push_back(std::string(to_string(mode_)) + " -> " + to_string(mode) + ": " + reason);
  mode_ = mode;
}

std::vector<std::string> Fsm::take_events() { return std::exchange(events_, {}); }

// ----------------------------------------------------------------------------------------------------------- command

JointTarget Fsm::fixstand_target(int64_t now_ns) const {
  const double elapsed = static_cast<double>(now_ns - mode_start_ns_) * 1e-9 / cfg_.fsm.fixstand_duration_s;
  const double p = std::clamp(elapsed, 0.0, 1.0);  // 0 = pose at entry, 1 = default pose
  JointTarget q{};
  for (int i = 0; i < kJoints; ++i) q[i] = static_cast<float>((1 - p) * fixstand_start_q_[i] + p * cfg_.joints[i].q_default);
  return q;
}

}  // namespace g1
