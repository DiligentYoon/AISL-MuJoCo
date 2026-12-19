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

// Requests from any thread, drained by the control thread. The exit is latched separately: neither a full queue nor a
// later key can hide it.
class RequestQueue {
 public:
  void fixstand() { push('f'); }
  void rl() { push('r'); }
  void exit() { exit_ = true; }
  Requests drain();

 private:
  void push(char c);
  std::mutex mutex_;
  std::deque<char> keys_;
  std::atomic<bool> exit_{false};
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

}  // namespace g1
