// Tells our own LowCmd messages from foreign ones on the same topic (IMPL.md §4.5 row 1, §4.8 "Limitation").
#pragma once
#include <algorithm>
#include <atomic>
#include <deque>
#include <mutex>
#include <optional>

#include "common/state_io.h"

namespace g1 {

class OwnMessages {
 public:
  void about_to_send(uint32_t crc) {  // before Write: the sample may come back before Write returns
    const std::lock_guard<std::mutex> lock(mutex_);
    sent_.push_back(crc);
    evicted_.reset();
    if (sent_.size() > 64) evicted_ = sent_.front(), sent_.pop_front();
  }
  void send_failed() {  // the message registered last never left
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!sent_.empty()) sent_.pop_back();
    if (evicted_) sent_.push_front(*evicted_), evicted_.reset();
  }
  // DDS callback of rt/lowcmd. A message is ours if its content hashes to the CRC of one of the last 64 sent.
  void received(const LowCmdMsg& m) {
    const uint32_t crc = message_crc(m);
    bool own = false;
    if (crc == m.crc()) {
      const std::lock_guard<std::mutex> lock(mutex_);
      own = std::find(sent_.begin(), sent_.end(), crc) != sent_.end();
    }
    if (!own) last_foreign_ns_ = now_ns();
  }
  int64_t last_foreign_ns() const { return last_foreign_ns_; }  // 0 = never

 private:
  std::mutex mutex_;
  std::deque<uint32_t> sent_;
  std::optional<uint32_t> evicted_;  // by the latest about_to_send()
  std::atomic<int64_t> last_foreign_ns_{0};
};

}  // namespace g1
