// Unified controller (IMPL.md §4.1, §4.3-§4.5): 500 Hz control thread, 100 Hz policy thread, DDS endpoints.
// The DDS network must already be initialised. A Controller is never destroyed (static or leaked): its buffers are
// used by SDK callbacks until the process ends with finish_process().
#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <vector>

#include "common/config.h"
#include "common/state_io.h"
#include "ctrl/command.h"
#include "ctrl/fsm.h"
#include "ctrl/input.h"
#include "ctrl/own_messages.h"
#include "ctrl/policy/policy.h"

namespace g1 {

// Duration histogram with 10 us bins up to 100 ms; written by one thread, read after that thread has ended.
class DurationStats {
 public:
  void add(int64_t ns) {
    ++bins_[static_cast<size_t>(std::clamp<int64_t>(ns / 10'000, 0, kBins - 1))];
    ++n_, sum_ += static_cast<double>(ns), max_ = std::max(max_, ns);
  }
  std::string text() const;  // "n, mean, p50, p99, p99.9, max" in ms
  uint64_t count() const { return n_; }
  double quantile_ms(double q) const;

 private:
  static constexpr int64_t kBins = 10'000;
  std::array<uint32_t, kBins> bins_{};
  uint64_t n_ = 0;
  double sum_ = 0;
  int64_t max_ = 0;
};

struct PolicyRecord {  // one policy tick
  double t;            // since RL entry
  uint64_t epoch;
  VelocityCommand command;
  RobotState state;
  std::array<float, kJoints> action, q_target;
  double mono_s;        // steady clock (shared by all processes of the machine) when the step began
  double state_age_ms;  // age of `state` at that time
  double step_ms;       // observation, inference and target together
};

struct ControllerOptions {
  bool hardware = false;
  Entry entry = Entry::kPassive;
  std::shared_ptr<Policy> policy;          // null: RL is refused
  std::shared_ptr<CommandSource> command;  // required
  std::function<std::shared_ptr<const AuthorityStatus>()> authority;  // hardware only
  bool record = false;                     // keep PolicyRecords in memory
};

class Controller {
 public:
  Controller(const Config& cfg, ControllerOptions opt);
  Controller(const Controller&) = delete;
  ~Controller() = delete;

  void start();
  RequestQueue& requests() { return requests_; }
  bool finished() const { return finished_; }   // the control thread has stopped publishing for good
  bool failed() const { return failed_; }       // ended by an internal error
  State final_state() const { return state_; }  // meaningful at any time
  // After finished(): ends both threads. False if the policy does not return from act() within 1 s; its thread is
  // then left to the end of the process, and timing_report() and records() must not be used.
  // A repeated call gives the same answer.
  bool join();
  std::vector<std::string> take_events();
  std::string timing_report() const;            // after join()
  const std::deque<PolicyRecord>& records() const { return records_; }  // after join()
  const StateBuffer& states() const { return states_; }
  const DurationStats& control_period() const { return control_period_; }
  const DurationStats& policy_period() const { return policy_period_; }

 private:
  void control_loop();
  void policy_loop();
  void set_epoch(uint64_t epoch);
  void event(const std::string& s, const StateBuffer::Sample* seen);  // adds the time and the tick of the state it was decided on

  const Config cfg_;
  const ControllerOptions opt_;
  Fsm fsm_;
  RequestQueue requests_;
  StateBuffer states_;
  OwnMessages own_;
  unitree::robot::ChannelSubscriber<LowStateMsg> state_sub_{kLowStateTopic};
  unitree::robot::ChannelSubscriber<LowCmdMsg> cmd_sub_{kLowCmdTopic};
  unitree::robot::ChannelPublisher<LowCmdMsg> cmd_pub_{kLowCmdTopic};

  std::atomic<State> state_{State::kIdle};
  std::atomic<bool> finished_{false}, failed_{false}, quit_policy_{false}, policy_ended_{false};
  std::atomic<uint64_t> rl_epoch_{0}, policy_fault_epoch_{0};
  std::mutex epoch_mutex_;
  std::condition_variable epoch_cv_;
  mutable std::mutex target_mutex_, event_mutex_;
  std::shared_ptr<const PolicyTarget> target_;
  std::vector<std::string> events_;

  DurationStats control_period_, policy_period_, state_age_, target_age_, inference_;
  uint64_t control_late_ = 0, policy_late_ = 0, write_errors_ = 0;
  std::deque<PolicyRecord> records_;
  bool policy_stuck_ = false;  // used by join() only
  std::thread control_thread_, policy_thread_;
};

// q_target = q_default + action_scale * action, policy order -> config joint order; no clip, no clamp (O12).
std::array<float, kJoints> action_to_target(const Config& cfg, const std::array<float, kJoints>& action);

}  // namespace g1
