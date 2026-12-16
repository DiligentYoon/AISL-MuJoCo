#include "ctrl/fsm.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common/orientation.h"

namespace g1 {
namespace {
constexpr int64_t kForeignQuietNs = 500'000'000;      // arming: no foreign LowCmd during the last 0.5 s
constexpr int64_t kAuthorityMaxAgeNs = 1'000'000'000;  // hw: motion-service status not older than 1 s
int64_t ns(double s) { return static_cast<int64_t>(std::llround(s * 1e9)); }
}  // namespace

const char* to_string(State s) {
  switch (s) {
    case State::kIdle: return "IDLE";
    case State::kPassive: return "Passive";
    case State::kFixStand: return "FixStand";
    case State::kRl: return "RL";
    case State::kSilent: return "SILENT";
  }
  return "?";
}

bool state_valid(const Config& cfg, const StateBuffer::Sample* s, uint32_t reject_consecutive, int64_t now_ns) {
  return s && now_ns - s->rx_ns <= ns(cfg.timing.state_timeout) && reject_consecutive < 3;
}

Fsm::Fsm(const Config& cfg, bool hardware, Entry entry, bool policy_available)
    : cfg_(cfg), hw_(hardware), policy_available_(policy_available), entry_(entry) {
  if (hw_ && entry_ == Entry::kRl) throw std::runtime_error("entry rl is simulation only");
}

std::vector<std::string> Fsm::take_events() { return std::exchange(events_, {}); }

void Fsm::go(State s, const std::string& why) {
  if (s == state_) return;
  events_.push_back(std::string(to_string(state_)) + " -> " + to_string(s) + ": " + why);
  state_ = s;
}

bool Fsm::may_arm(const FsmInput& in) const {
  return released_ok(in) && (in.last_foreign_ns == 0 || in.now_ns - in.last_foreign_ns >= kForeignQuietNs);
}

// Compares times of reception, not ages: a foreign sample counts however late this cycle runs.
bool Fsm::authority_lost(const FsmInput& in) const { return in.last_foreign_ns != foreign_at_arming_ns_ || !released_ok(in); }

bool Fsm::released_ok(const FsmInput& in) const {
  if (!hw_) return true;
  const auto& a = in.authority;
  return a && a->released && !a->error && in.now_ns - a->checked_ns <= kAuthorityMaxAgeNs;
}

std::string Fsm::rl_fault(const FsmInput& in) const {
  if (in.policy_fault_epoch == epoch_) return "policy error";
  if (!in.target || in.target->epoch != epoch_)
    return in.now_ns - entered_ns_ > ns(cfg_.timing.first_target_timeout) ? "no first policy target" : "";
  if (in.target->epoch_first_ns - entered_ns_ > ns(cfg_.timing.first_target_timeout)) return "first policy target too late";
  if (in.now_ns - in.target->state_rx_ns > ns(cfg_.timing.target_timeout)) return "stale policy target";
  const auto finite = [](float v) { return std::isfinite(v); };
  if (!std::all_of(in.target->q_target.begin(), in.target->q_target.end(), finite)) return "non-finite policy target";
  return "";
}

void Fsm::enter_rl(const FsmInput& in, const std::string& why) {
  ++epoch_;
  entered_ns_ = in.now_ns;
  go(State::kRl, why);
}

// Rows 8-10. Called only with a valid state and no fault, stop or exit.
void Fsm::user_requests(const FsmInput& in) {
  const bool upright = tilt(in.state->value.quat_wxyz) <= cfg_.fsm.bad_orientation_rad;
  switch (state_) {
    case State::kIdle:
      if (in.req.arm) {
        foreign_at_arming_ns_ = in.last_foreign_ns;
        if (!may_arm(in))
          refuse(hw_ ? "arm: another LowCmd publisher, or motion service not confirmed released" : "arm: another LowCmd publisher");
        else if (entry_ == Entry::kPassive)
          go(State::kPassive, "armed");
        else if (!policy_available_)
          refuse("arm: no policy");
        else if (!upright)
          refuse("arm: bad orientation");
        else
          enter_rl(in, "armed (entry rl)");
      } else if (in.req.fixstand || in.req.rl) {
        refuse("arm first");
      }
      break;
    case State::kPassive:
      if (in.req.fixstand) {
        if (!upright) {
          refuse("FixStand: bad orientation");
        } else {
          for (int i = 0; i < kJoints; ++i) stand_from_[i] = in.state->value.q[cfg_.joints[i].slot];
          entered_ns_ = in.now_ns;
          go(State::kFixStand, "user");
        }
      } else if (in.req.rl) {
        refuse("RL: only from a finished FixStand");
      }
      break;
    case State::kFixStand:
      if (in.req.rl) {
        if (!policy_available_)
          refuse("RL: no policy");
        else if (in.now_ns - entered_ns_ < ns(cfg_.fsm.fixstand_duration_s))
          refuse("RL: FixStand not finished");
        else
          enter_rl(in, "user");  // orientation already checked this cycle (row 5)
      }
      break;
    case State::kRl:
    case State::kSilent:
      break;
  }
}

FsmOutput Fsm::tick(const FsmInput& in) {
  FsmOutput out;
  const bool valid = state_valid(cfg_, in.state.get(), in.reject_consecutive, in.now_ns);
  const bool active = state_ == State::kFixStand || state_ == State::kRl;

  if (state_ == State::kSilent) {
    out.finished = true;
    return out;
  }
  if (state_ == State::kIdle) {
    if (in.req.exit) {  // row 0
      events_.push_back("exit from IDLE");
      out.finished = true;
      return out;
    }
    if (!valid) {  // row 3'
      if (in.req.arm) refuse("arm: no valid LowState");
    } else if (!in.req.stop) {
      user_requests(in);
    }
  } else if (authority_lost(in)) {  // row 1
    go(State::kSilent, "authority lost; publishing stopped");
    out.finished = true;
    return out;
  } else if (in.req.exit || exiting_) {  // row 0'
    if (!exiting_) {
      exiting_ = true;
      exit_ns_ = in.now_ns;
      events_.push_back("exit requested: damping, then stop");
      go(State::kPassive, "exit");
    }
    if (in.now_ns - exit_ns_ >= ns(cfg_.fsm.exit_damping_s)) {
      events_.push_back("exit sequence complete; publishing stopped");
      out.finished = true;
      return out;
    }
  } else if (!valid) {  // row 3
    go(State::kPassive, "invalid or stale LowState");
  } else if (const std::string f = state_ == State::kRl ? rl_fault(in) : ""; !f.empty()) {  // row 4
    go(State::kPassive, f);
  } else if (active && tilt(in.state->value.quat_wxyz) > cfg_.fsm.bad_orientation_rad) {  // row 5
    go(State::kPassive, "bad orientation");
  } else if (active && in.req.stop) {  // row 6
    go(State::kPassive, "user stop");
  } else if (!in.req.stop) {  // rows 8-10; a stop in the same tick cancels the other requests
    user_requests(in);
  }

  if (state_ == State::kIdle) return out;
  out.publish = true;
  out.cmd = command(in);
  out.rl_epoch = state_ == State::kRl ? epoch_ : 0;
  return out;
}

JointCommand Fsm::command(const FsmInput& in) const {
  JointCommand c;  // unused slots stay mode 0, all zero (D3)
  const bool has_target = state_ == State::kRl && in.target && in.target->epoch == epoch_;
  const double alpha =
      std::clamp(static_cast<double>(in.now_ns - entered_ns_) * 1e-9 / cfg_.fsm.fixstand_duration_s, 0.0, 1.0);
  for (int i = 0; i < kJoints; ++i) {
    const JointSpec& j = cfg_.joints[i];
    const int s = j.slot;
    c.mode[s] = 1;
    if (state_ == State::kPassive) {
      c.kd[s] = static_cast<float>(cfg_.fsm.passive_kd);
      continue;
    }
    c.kp[s] = static_cast<float>(j.kp);
    c.kd[s] = static_cast<float>(j.kd);
    if (state_ == State::kFixStand)
      c.q[s] = static_cast<float>((1 - alpha) * stand_from_[i] + alpha * j.q_default);
    else
      c.q[s] = has_target ? in.target->q_target[i] : static_cast<float>(j.q_default);
  }
  return c;
}

}  // namespace g1
