// Stand-in for the wireless remote of the robot: terminal keys become the 40-byte packet in LowState.wireless_remote.
// Layout as in unitree_sdk2 dds_wrapper/common/unitree_joystick.hpp: bytes 2-3 buttons (little endian), then the floats
// lx, rx, ry, l2, ly. The keys send what a person would press on the remote; what it means is up to the controller.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>

namespace g1 {

constexpr const char* kGamepadKeyHelp =
    "gamepad keys: f L2+Up | r R1+X | space emergency stop (L2+F1+B) | q Select | w/s left stick forward/back | a/d right stick left/right | c sticks to the centre";

class VirtualGamepad {
 public:
  // False: the key has no meaning here. A button key holds its buttons for 0.1 s and then releases them for 0.05 s.
  // Other button keys typed meanwhile wait for their turn, except that stop and Select go before f and r and cancel them.
  // A stick stays where it was put.
  bool key(char c) {
    switch (c) {
      case 'f': press(kL2 | kUp); return true;
      case 'r': press(kR1 | kX); return true;
      case ' ': cancel_activations(), press(kStop); return true;
      case 'q': cancel_activations(), press(kSelect); return true;
      case 'w': forward_ = std::min(forward_ + 1, kForwardSteps); return true;
      case 's': forward_ = std::max(forward_ - 1, -kForwardSteps); return true;
      case 'a': right_ = std::max(right_ - 1, -kRightSteps); return true;
      case 'd': right_ = std::min(right_ + 1, kRightSteps); return true;
      case 'c': forward_ = right_ = 0; return true;
      default: return false;
    }
  }

  // Deflections -1 .. 1, forward and right positive.
  float left_y() const { return static_cast<float>(forward_) / kForwardSteps; }
  float right_x() const { return static_cast<float>(right_) / kRightSteps; }

  // The packet of the next LowState; to be called once per published message (500 Hz).
  std::array<uint8_t, 40> next_packet() {
    uint16_t buttons = 0;
    if (!presses_.empty()) {
      if (messages_ < kHeldMessages) buttons = presses_.front();
      if (++messages_ == kHeldMessages + kReleasedMessages) presses_.pop_front(), messages_ = 0;
    }
    const float ly = left_y(), rx = right_x();
    std::array<uint8_t, 40> packet{};
    std::memcpy(packet.data() + 2, &buttons, sizeof buttons);
    std::memcpy(packet.data() + 8, &rx, sizeof rx);
    std::memcpy(packet.data() + 20, &ly, sizeof ly);
    return packet;
  }

 private:
  enum : uint16_t { kR1 = 1 << 0, kSelect = 1 << 3, kL2 = 1 << 5, kF1 = 1 << 6, kB = 1 << 9, kX = 1 << 10, kUp = 1 << 12,
                    kStop = kL2 | kF1 | kB };  // the emergency stop button of the remote arrives as L2 + F1 + B
  static constexpr int kHeldMessages = 50, kReleasedMessages = 25;  // 0.1 s and 0.05 s
  // Steps from the centre to the end: one key is 0.1 m/s or 0.1 rad/s for a controller that maps the full stick to the
  // training range of the P01 policy (vx up to 1.5, wz up to 1).
  static constexpr int kForwardSteps = 15, kRightSteps = 10;

  void press(int buttons) {
    if (!presses_.empty() && presses_.back() == buttons) return;  // a key held down repeats itself
    presses_.push_back(static_cast<uint16_t>(buttons));
  }
  void cancel_activations() {
    const auto is_activation = [](uint16_t buttons) { return buttons != kStop && buttons != kSelect; };
    if (!presses_.empty() && is_activation(presses_.front())) messages_ = 0;
    presses_.erase(std::remove_if(presses_.begin(), presses_.end(), is_activation), presses_.end());
  }

  std::deque<uint16_t> presses_;  // the first one is being sent
  int messages_ = 0;              // sent of it
  int forward_ = 0, right_ = 0;
};

}  // namespace g1
