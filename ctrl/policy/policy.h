// Policy interface between the controller threads and the observation/inference code.
#pragma once
#include <array>
#include <cstdint>

#include "common/types.h"

namespace g1 {

struct VelocityCommand {
  float vx = 0, vy = 0, wz = 0;  // base frame [m/s, m/s, rad/s]
};

// Called from the policy thread only.
class Policy {
 public:
  virtual ~Policy() = default;
  virtual void reset() = 0;  // start of an RL epoch: zero history, phase and previous action
  // One 100 Hz step: raw action in policy order (arm joints, then leg joints). May throw.
  virtual std::array<float, kJoints> act(const RobotState& state, const VelocityCommand& command) = 0;
};

struct PolicyTarget {
  uint64_t epoch = 0;
  int64_t epoch_first_ns = 0;              // when the first target of this epoch became visible
  int64_t state_rx_ns = 0;                 // reception time of the state the action was computed from
  std::array<float, kJoints> action{};     // policy order
  std::array<float, kJoints> q_target{};   // config joint order
};

}  // namespace g1
