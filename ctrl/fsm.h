// The state machine of the controller, with the semantics of the onboard controller (OKsusu1411/G1). It decides; it
// never touches DDS, threads or the clock. One update() per 500 Hz control cycle.
//
//   start checks ──> FixStand ──r──> RL ──f──> FixStand
//   FixStand, RL ──fault (LowState, policy)──> Passive ──f──> FixStand
//   any of these ── another LowCmd publisher ──> Terminated (nothing is sent any more, the program ends)
//   any of these ── exit ──> Passive for 2 s, then Terminated
//
// Passive     damping only.
// FixStand    moves the joints from the pose at entry to the default pose in 3 s and holds it there.
// RL          the trained policy; its target comes from the 100 Hz policy thread.
// Terminated  sends nothing, for ever: the control loop ends.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/config.h"
#include "common/state_io.h"

namespace g1 {

enum class Mode { Passive, FixStand, RL, Terminated };
const char* to_string(Mode mode);

// Start: no foreign LowCmd for this long [ns].
inline constexpr int64_t kForeignQuietNs = 500'000'000;

using JointTarget = std::array<float, kJoints>;  // config joint order

struct Requests {  // what the user asked for since the previous cycle
  bool fixstand = false, rl = false;  // activations
  bool exit = false;                  // always wins over activations
};

// Everything a decision depends on.
struct FsmInput {
  int64_t now_ns = 0;  // taken after everything else, so that no age is negative
  std::shared_ptr<const StateBuffer::Sample> state;  // newest valid LowState; null = none received
  int64_t longest_gap_ns = 0;  // longest interval between two valid LowStates that ended since the previous cycle
  int64_t last_foreign_ns = 0;  // last LowCmd of another program; 0 = never
  Requests requests;
};

class Fsm {
 public:
  explicit Fsm(const Config& cfg) : cfg_(cfg) {}

  // Before the control loop: may this program begin to send? Throws "start refused, nothing was sent: ..." if not.
  // Afterwards the mode is FixStand, which begins in the first update() from the pose read there.
  void start(const FsmInput& in);

  // The safety check and the transitions, once per cycle: faults first, then the user's requests.
  void update(const FsmInput& in);

  // The policy failed in the current RL episode: RL -> Passive.
  void check_policy_fault(const std::string& reason);

  Mode mode() const { return mode_; }
  bool finished() const { return mode_ == Mode::Terminated; }
  bool lost_authority() const { return lost_authority_; }
  // The RL episode the policy thread must serve; 0 = not in RL. A new number for every entry into RL.
  uint64_t rl_epoch() const { return mode_ == Mode::RL ? epoch_ : 0; }

  // FixStand: straight line from the pose at entry to the default pose, reached after 3 s and held afterwards.
  JointTarget fixstand_target(int64_t now_ns) const;

  // Transitions and refusals since the last call, as text for the user.
  std::vector<std::string> take_events();

 private:
  enum class FaultStatus { None, Stale, Exit, Authority };
  struct Fault {
    FaultStatus status = FaultStatus::None;
    std::string reason;
  };
  Fault check_fault(const FsmInput& in) const;
  void react(const Fault& fault, int64_t now_ns);
  void user_requests(const FsmInput& in);
  std::string state_problem(const FsmInput& in) const;  // empty = the LowState is usable
  void begin_fixstand(const FsmInput& in);
  void go(Mode mode, const std::string& reason);
  void refuse(const std::string& reason) { events_.push_back("refused: " + reason); }

  const Config cfg_;
  Mode mode_ = Mode::Passive;
  bool exiting_ = false, lost_authority_ = false;
  int64_t mode_start_ns_ = 0, exit_start_ns_ = 0, foreign_at_start_ns_ = 0;
  uint64_t epoch_ = 0;
  JointTarget fixstand_start_q_{};
  std::vector<std::string> events_;
};

}  // namespace g1
