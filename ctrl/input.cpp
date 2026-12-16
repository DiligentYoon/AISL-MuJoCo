#include "ctrl/input.h"

#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <cstdio>
#include <utility>

namespace g1 {

const char* const kKeyHelp =
    "keys: a arm | f FixStand | r RL | space stop (Passive) | q exit | w/s vx +/-0.1 | j/l wz +/-0.1";

void RequestQueue::push(char c) {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (keys_.size() < 32) keys_.push_back(c);
}

Requests RequestQueue::drain() {
  Requests r;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (char c : keys_) {
      r.arm |= c == 'a';
      r.fixstand |= c == 'f';
      r.rl |= c == 'r';
    }
    keys_.clear();
  }
  r.stop = stop_.exchange(false);
  r.exit = exit_.exchange(false);
  return r;
}

bool handle_key(char c, RequestQueue& q, CommandSource& command, std::string& message) {
  double dvx = 0, dwz = 0;
  switch (c) {
    case 'a': q.arm(); return true;
    case 'f': q.fixstand(); return true;
    case 'r': q.rl(); return true;
    case ' ': q.stop(); return true;
    case 'q': q.exit(); return true;
    case 'w': dvx = 0.1; break;
    case 's': dvx = -0.1; break;
    case 'j': dwz = 0.1; break;
    case 'l': dwz = -0.1; break;
    default: return false;
  }
  if (!command.nudge(dvx, dwz)) {
    message = "command schedule active: velocity keys ignored";
    return true;
  }
  const VelocityCommand v = command.at(0);
  char buf[80];
  std::snprintf(buf, sizeof buf, "command vx %.2f vy %.2f wz %.2f", static_cast<double>(v.vx), static_cast<double>(v.vy), static_cast<double>(v.wz));
  message = buf;
  return true;
}

struct TerminalInput::SavedTerminal {
  termios t{};
};

TerminalInput::TerminalInput(RequestQueue& requests, CommandSource& command) : requests_(requests), command_(command) {
  if (isatty(STDIN_FILENO)) {
    saved_ = std::make_shared<SavedTerminal>();
    if (tcgetattr(STDIN_FILENO, &saved_->t) == 0) {
      termios raw = saved_->t;
      raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);  // Ctrl-C keeps working (ISIG)
      raw.c_cc[VMIN] = 0;
      raw.c_cc[VTIME] = 0;
      tcsetattr(STDIN_FILENO, TCSANOW, &raw);
    } else {
      saved_.reset();
    }
  }
  try {
    thread_ = std::thread([this] { loop(); });
  } catch (...) {  // no destructor runs for a failed constructor
    stop();
    throw;
  }
}

void TerminalInput::stop() {
  quit_ = true;
  if (thread_.joinable()) thread_.join();
  if (saved_) tcsetattr(STDIN_FILENO, TCSANOW, &saved_->t);
  saved_.reset();
}

std::string TerminalInput::take_message() {
  const std::lock_guard<std::mutex> lock(mutex_);
  return std::exchange(message_, {});
}

void TerminalInput::loop() {
  while (!quit_) {
    pollfd p{STDIN_FILENO, POLLIN, 0};
    if (poll(&p, 1, 50) <= 0) continue;
    char c = 0;
    const ssize_t n = read(STDIN_FILENO, &c, 1);
    if (n == 0 && (!saved_ || (p.revents & POLLHUP))) return;  // stdin closed: no more keys; the controller keeps running
    if (n < 0 || (p.revents & (POLLERR | POLLNVAL))) return;
    if (n == 1) {
      std::string m;
      handle_key(c, requests_, command_, m);
      if (!m.empty()) {
        const std::lock_guard<std::mutex> lock(mutex_);
        message_ = m;
      }
    }
  }
}

}  // namespace g1
