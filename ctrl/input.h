// User input (IMPL.md §4.2 "Terminal keys"): single characters from stdin, read with poll(); no escape sequences.
#pragma once
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "ctrl/command.h"
#include "ctrl/fsm.h"

namespace g1 {

// Requests from any thread, drained by the control thread. Stop and exit are latched separately: neither a full
// queue nor a later key can hide them.
class RequestQueue {
 public:
  void arm() { push('a'); }
  void fixstand() { push('f'); }
  void rl() { push('r'); }
  void stop() { stop_ = true; }
  void exit() { exit_ = true; }
  Requests drain();

 private:
  void push(char c);
  std::mutex mutex_;
  std::deque<char> keys_;
  std::atomic<bool> stop_{false}, exit_{false};
};

extern const char* const kKeyHelp;

// Applies one key. Returns false for a key without meaning. `message` receives the new velocity command, if changed.
bool handle_key(char c, RequestQueue& requests, CommandSource& command, std::string& message);

// Reads stdin in its own thread until it is closed or stop() is called. A terminal is switched to unbuffered, no-echo
// input and restored by stop().
class TerminalInput {
 public:
  TerminalInput(RequestQueue& requests, CommandSource& command);
  ~TerminalInput() { stop(); }
  void stop();
  std::string take_message();

 private:
  void loop();
  RequestQueue& requests_;
  CommandSource& command_;
  std::atomic<bool> quit_{false};
  std::mutex mutex_;
  std::string message_;
  struct SavedTerminal;
  std::shared_ptr<SavedTerminal> saved_;
  std::thread thread_;
};

// Stop chord on the wireless remote, L2 + B, as in unitree_rl_lab (Passive: LT + B). Bytes 2-3 of the 40-byte block
// are the button bits (unitree_sdk2 dds_wrapper/common/unitree_joystick.hpp).
inline bool remote_stop(const std::array<uint8_t, 40>& r) {
  const unsigned keys = r[2] | (static_cast<unsigned>(r[3]) << 8);
  constexpr unsigned kL2 = 1u << 5, kB = 1u << 9;
  return (keys & kL2) && (keys & kB);
}

}  // namespace g1
