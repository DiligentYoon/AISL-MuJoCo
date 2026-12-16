// Controller state machine (IMPL.md §4.5). Pure logic: no clock, thread or DDS; one tick per control cycle.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/config.h"
#include "common/state_io.h"
#include "ctrl/policy/policy.h"

namespace g1 {

enum class State { kIdle, kPassive, kFixStand, kRl, kSilent };
const char* to_string(State s);

enum class Entry { kPassive, kRl };  // state entered by arming (kRl: simulation only)

struct Requests {  // user requests received since the previous tick
  bool arm = false, fixstand = false, rl = false, stop = false, exit = false;
};

// Result of the motion-service check (hardware only). A null pointer means "not checked yet" = not released.
struct AuthorityStatus {
  int64_t checked_ns = 0;
  bool released = false;
  bool error = true;
};

struct FsmInput {
  int64_t now_ns = 0;
  std::shared_ptr<const StateBuffer::Sample> state;
  uint32_t reject_consecutive = 0;
  int64_t last_foreign_ns = 0;  // last LowCmd on the topic that is not ours; 0 = never
  std::shared_ptr<const AuthorityStatus> authority;
  std::shared_ptr<const PolicyTarget> target;
  uint64_t policy_fault_epoch = 0;  // epoch in which the policy thread failed; 0 = none
  Requests req;
};

struct FsmOutput {
  bool publish = false;
  JointCommand cmd;
  uint64_t rl_epoch = 0;  // epoch the policy thread must serve; 0 = not in RL
  bool finished = false;  // stop the control loop now; nothing is published any more
};

bool state_valid(const Config& cfg, const StateBuffer::Sample* s, uint32_t reject_consecutive, int64_t now_ns);

class Fsm {
 public:
  Fsm(const Config& cfg, bool hardware, Entry entry, bool policy_available);
  FsmOutput tick(const FsmInput& in);
  State state() const { return state_; }
  // Human-readable transitions and refusals since the last call.
  std::vector<std::string> take_events();

 private:
  void go(State s, const std::string& why);
  void refuse(const std::string& why) { events_.push_back("refused: " + why); }
  bool released_ok(const FsmInput& in) const;     // hw: motion service confirmed released; sim: true
  bool may_arm(const FsmInput& in) const;         // arming: released and no foreign LowCmd during the last 0.5 s
  bool authority_lost(const FsmInput& in) const;  // publishing: any foreign LowCmd since arming, or not released
  std::string rl_fault(const FsmInput& in) const;  // empty = none
  void user_requests(const FsmInput& in);
  void enter_rl(const FsmInput& in, const std::string& why);
  JointCommand command(const FsmInput& in) const;

  const Config cfg_;
  const bool hw_, policy_available_;
  const Entry entry_;
  State state_ = State::kIdle;
  bool exiting_ = false;
  int64_t exit_ns_ = 0, entered_ns_ = 0;
  int64_t foreign_at_arming_ns_ = 0;
  uint64_t epoch_ = 0;
  std::array<float, kJoints> stand_from_{};
  std::vector<std::string> events_;
};

}  // namespace g1
