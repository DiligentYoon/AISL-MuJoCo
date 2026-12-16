// Elastic-band keys as in unitree_mujoco (simulate/src/main.cc:634-640 @ 1eb6642e3f3f, BSD-3-Clause): 7 shorter (lift),
// 8 longer (lower), 9 release / attach. The same function serves the terminal and the viewer window.
#pragma once
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <mutex>
#include <string>
#include <utility>

#include "sim/elastic_band.h"

namespace g1 {

constexpr const char* kBandKeyHelp = "band keys: 7 lift (-0.1 m) | 8 lower (+0.1 m) | 9 release / attach";

inline bool band_key(ElasticBand& b, char key) {
  switch (key) {
    case '7': b.length -= 0.1; return true;
    case '8': b.length += 0.1; return true;
    case '9': b.enabled = !b.enabled; return true;
    default: return false;
  }
}

// Keys waiting for the physics thread; filled by the viewer's window callback and by the terminal.
class KeyQueue {
 public:
  void push(char c) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (keys_.size() < 64) keys_ += c;
  }
  std::string take() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return std::exchange(keys_, {});
  }

 private:
  std::mutex mutex_;
  std::string keys_;
};

// Standard input without blocking: single keys from a terminal, or bytes from a pipe. A background job does not touch
// the terminal.
class TerminalKeys {
 public:
  TerminalKeys() {
    if (!isatty(STDIN_FILENO)) return;
    open_ = tcgetpgrp(STDIN_FILENO) == getpgrp() && tcgetattr(STDIN_FILENO, &saved_) == 0;
    if (!open_) return;
    termios raw = saved_;
    raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);  // Ctrl-C keeps working (ISIG)
    raw.c_cc[VMIN] = raw.c_cc[VTIME] = 0;
    changed_ = tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
  }
  TerminalKeys(const TerminalKeys&) = delete;
  ~TerminalKeys() {
    if (changed_) tcsetattr(STDIN_FILENO, TCSANOW, &saved_);
  }
  void read_into(KeyQueue& q) {
    pollfd p{STDIN_FILENO, POLLIN, 0};
    if (!open_ || poll(&p, 1, 0) <= 0) return;
    char buf[16];
    const ssize_t n = read(STDIN_FILENO, buf, sizeof buf);
    if (n <= 0) open_ = false;  // end of file or error: no more keys, the simulator keeps running
    for (ssize_t i = 0; i < n; ++i) q.push(buf[i]);
  }

 private:
  bool open_ = true, changed_ = false;
  termios saved_{};
};

}  // namespace g1
