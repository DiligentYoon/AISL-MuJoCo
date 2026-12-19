// LowState/LowCmd codec and the receive buffers (IMPL.md §4.2, §4.3). The only place that touches HG messages.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <utility>
#include <vector>

#include "common/types.h"

namespace g1 {

using LowStateMsg = unitree_hg::msg::dds_::LowState_;
using LowCmdMsg = unitree_hg::msg::dds_::LowCmd_;

inline constexpr const char* kLowStateTopic = "rt/lowstate";
inline constexpr const char* kLowCmdTopic = "rt/lowcmd";
inline constexpr uint8_t kModeMachine = 10;  // G1 23-DoF, model g1_23dof_mode_10: what the simulator sends and accepts
inline constexpr uint8_t kModePr = 0;       // ankle slots are pitch/roll

int64_t now_ns();  // steady clock

// Flushes stdio and ends the process without running destructors (see LatestValid).
[[noreturn]] void finish_process(int code);

// CRC of the SDK (crc32_core over the C++ object without its last word). The object contains padding bytes whose
// value C++ leaves undefined; they are taken as zero here, on both the sending and the receiving side.
uint32_t message_crc(const LowStateMsg& m);
uint32_t message_crc(const LowCmdMsg& m);

LowStateMsg encode(const RobotState& s);  // CRC set
// CRC set; mode_pr 0; unused slots forced to zero (D3). The controller passes the mode_machine of the newest LowState,
// as the Unitree SDK does.
LowCmdMsg encode(const JointCommand& c, uint8_t mode_machine);

enum class Reject { kNone, kCrc, kNotFinite, kQuaternion, kBadModeMachine, kBadModePr, kCount };
const char* to_string(Reject r);

// Full validity check (§4.3 "Admission"); `out` is written only when the result is kNone.
// Every float of the message must be finite, also in the slots that are not used. mode_machine and mode_pr are checked
// only in LowCmd (the simulator's input); in LowState they are passed on unchecked, as on the robot.
Reject decode(const LowStateMsg& m, RobotState& out);
Reject decode(const LowCmdMsg& m, JointCommand& out);

// Latest valid sample. Written by the DDS callback, read by any thread; invalid samples are only counted.
// Must outlive its DDS subscriber. The SDK offers no way to wait for a running callback (CloseChannel may free the
// listener while CycloneDDS is inside it), so a program never closes a subscriber: it ends with finish_process().
template <class Value, class Msg>
class LatestValid {
 public:
  struct Sample {
    Value value;
    int64_t rx_ns = 0;
  };
  Reject admit(const Msg& m) {
    auto s = std::make_shared<Sample>();
    const Reject r = decode(m, s->value);
    if (r != Reject::kNone) {
      const std::lock_guard<std::mutex> lock(mutex_);
      ++rejected_[static_cast<int>(r)];
      ++reject_total_;
      ++reject_consecutive_;
      return r;
    }
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      reject_consecutive_ = 0;
      s->rx_ns = now_ns();
      const int64_t gap = latest_ ? s->rx_ns - latest_->rx_ns : 0;
      if (gap > kGapNs) {
        ++gaps_;
        new_gaps_ns_.push_back(gap);  // at most 50 per second, drained by the reader
      }
      max_gap_ns_ = std::max(max_gap_ns_, gap);
      latest_ = std::move(s);
    }
    ++accepted_;
    return r;
  }
  std::shared_ptr<const Sample> latest() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
  }
  // The latest sample together with the number of samples rejected since it arrived (same instant).
  struct Snapshot {
    std::shared_ptr<const Sample> sample;
    uint32_t reject_consecutive = 0;
  };
  Snapshot snapshot() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return {latest_, reject_consecutive_};
  }
  static constexpr int64_t kGapNs = 20'000'000;
  // Closed gaps (intervals between consecutive valid samples > kGapNs) since the previous call, each exactly once.
  std::vector<int64_t> take_new_gaps() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return std::exchange(new_gaps_ns_, {});
  }
  // All gaps so far; the interval since the last sample counts if it is already longer than kGapNs. Consistent.
  // `unreported` are the closed gaps not yet returned by take_new_gaps() at the same instant.
  struct GapSummary {
    uint32_t count;
    int64_t longest_ns;
    std::vector<int64_t> unreported;
  };
  GapSummary gap_summary() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    const int64_t open = latest_ ? now_ns() - latest_->rx_ns : 0;
    return {gaps_ + (open > kGapNs ? 1u : 0u), std::max(max_gap_ns_, open), new_gaps_ns_};
  }
  uint32_t accepted() const { return accepted_; }
  uint32_t reject_total() const { return reject_total_; }
  uint32_t reject_consecutive() const { return reject_consecutive_; }
  uint32_t rejected(Reject r) const { return rejected_[static_cast<int>(r)]; }

 private:
  mutable std::mutex mutex_;
  std::shared_ptr<const Sample> latest_;
  std::atomic<uint32_t> accepted_{0}, reject_total_{0}, reject_consecutive_{0};
  uint32_t gaps_ = 0;
  int64_t max_gap_ns_ = 0;
  std::vector<int64_t> new_gaps_ns_;
  std::array<std::atomic<uint32_t>, static_cast<size_t>(Reject::kCount)> rejected_{};
};
using StateBuffer = LatestValid<RobotState, LowStateMsg>;
using CmdBuffer = LatestValid<JointCommand, LowCmdMsg>;

}  // namespace g1
