// Policy observation from raw robot state (IMPL.md §3.5), as G1_loco_env.py `_get_observations` of the training run.
#pragma once
#include <array>
#include <deque>
#include <vector>

#include "common/config.h"
#include "common/types.h"
#include "ctrl/policy/policy.h"

namespace g1 {

// Input = [arm | leg]; per agent the current frame, then the previous `history` frames, oldest first. Frame:
// gyro 3, projected gravity 3, command 3, sin and cos of the phase, q - q_default, dq, previous raw action.
// sin and cos are 0 with a stop command (vx = vy = wz = 0); the phase is held at 0 meanwhile, so the first step with a
// command again is at phase 0.
class ObsBuilder {
 public:
  explicit ObsBuilder(const Config& cfg);
  // Start of an episode: phase 0, previous action 0, history filled with zero frames.
  void reset();
  // Observation of this 100 Hz step. Appends the current frames to the history and advances the phase, so it must be
  // called exactly once per step, and followed by set_action() with the raw action computed from it.
  const std::vector<float>& step(const RobotState& s, const VelocityCommand& c);
  void set_action(const std::array<float, kJoints>& action) { previous_ = action; }  // policy order: arm, leg

 private:
  struct Agent {
    std::vector<int> slot;       // SDK slot per action component
    std::vector<float> q_default;
    size_t first_action = 0;     // position of this agent's actions in the policy order
    std::deque<std::vector<float>> history;  // oldest first
  };
  std::array<Agent, 2> agents_;
  size_t history_;
  int period_steps_, step_ = 0;
  std::array<float, kJoints> previous_{};
  std::vector<float> obs_;
};

}  // namespace g1
