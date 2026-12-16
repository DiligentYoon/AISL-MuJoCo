#include "ctrl/hw_authority.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

namespace g1 {
namespace {
struct Shared {
  std::mutex mutex;
  std::shared_ptr<const AuthorityStatus> latest;
};
}  // namespace

std::function<std::shared_ptr<const AuthorityStatus>()> start_motion_service_check() {
  static Shared shared;
  std::thread([] {
    std::unique_ptr<unitree::robot::b2::MotionSwitcherClient> client;  // created below; retried until it works
    auto next = std::chrono::steady_clock::now();
    while (true) {
      auto s = std::make_shared<AuthorityStatus>();
      std::string form, name;
      try {
        if (!client) {
          auto c = std::make_unique<unitree::robot::b2::MotionSwitcherClient>();
          c->SetTimeout(0.2f);
          c->Init();
          client = std::move(c);
        }
        s->error = client->CheckMode(form, name) != 0;
        s->released = !s->error && name.empty();  // an empty name means that no motion mode is active
      } catch (...) {
        s->error = true;
      }
      s->checked_ns = now_ns();
      {
        const std::lock_guard<std::mutex> lock(shared.mutex);
        shared.latest = s;
      }
      next = std::max(next + std::chrono::milliseconds(500), std::chrono::steady_clock::now());
      std::this_thread::sleep_until(next);
    }
  }).detach();
  return [] {
    const std::lock_guard<std::mutex> lock(shared.mutex);
    return shared.latest;
  };
}

}  // namespace g1
