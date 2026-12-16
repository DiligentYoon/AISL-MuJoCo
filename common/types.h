// Core data types shared by the simulator and the controller (IMPL.md §4.3).
#pragma once
#include <array>
#include <cstdint>

namespace g1 {

inline constexpr int kSlots = 29;    // SDK motor slots used by the G1 (of 35 in the HG messages)
inline constexpr int kJoints = 23;   // actuated joints of the 23-DoF robot

// Slots without a motor on the 23-DoF robot: waist roll/pitch, wrist pitch/yaw. Always commanded mode 0, all zero (D3).
inline constexpr std::array<int, kSlots - kJoints> kUnusedSlots{13, 14, 20, 21, 27, 28};

// One LowState sample in SDK slot space. The receive time is kept next to it (LatestValid::Sample::rx_ns).
struct RobotState {
  uint32_t tick = 0;
  uint8_t mode_machine = 0, mode_pr = 0;
  std::array<float, kSlots> q{}, dq{}, tau_est{};
  std::array<uint32_t, kSlots> motor_err{};
  std::array<float, 4> quat_wxyz{};
  std::array<float, 3> gyro{}, acc{};
  std::array<uint8_t, 40> remote{};
};

// One LowCmd in SDK slot space.
struct JointCommand {
  std::array<uint8_t, kSlots> mode{};
  std::array<float, kSlots> q{}, dq{}, kp{}, kd{}, tau{};
};

}  // namespace g1
