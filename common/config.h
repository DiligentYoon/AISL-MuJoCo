// Robot/policy configuration (config/g1_23dof_p01.yaml), strictly validated at load.
#pragma once
#include <array>
#include <string>
#include <vector>

#include "common/types.h"

namespace g1 {

struct JointSpec {
  std::string name;
  int slot = -1;  // SDK motor slot
  double q_default = 0, kp = 0, kd = 0, armature = 0, effort = 0, vel = 0;
  std::array<double, 2> pos_lim{}, soft_pos_lim{};
};

struct Timing {
  double physics_dt = 0, ctrl_dt = 0, policy_dt = 0;
  int decimation = 0;
  double state_timeout = 0, target_timeout = 0, first_target_timeout = 0;
};

struct PolicySpec {
  std::string onnx, sha256, input, output;
  int obs_arm = 0, obs_leg = 0, act_arm = 0, act_leg = 0;
  std::vector<int> arm, leg;  // policy order, as indices into Config::joints
  int history = 0;
  double action_scale = 0, phase_period_s = 0;
  std::array<double, 2> vx{}, vy{}, wz{};
  int obs_dim() const { return obs_arm + obs_leg; }
  int act_dim() const { return act_arm + act_leg; }
};

struct FsmSpec {
  double passive_kd = 0, fixstand_duration_s = 0, bad_orientation_rad = 0, exit_damping_s = 0;
};

struct Config {
  int mode_machine = 0, mode_pr = 0, hw_domain = 0;
  Timing timing;
  std::array<JointSpec, kJoints> joints;  // SDK slot order
  std::vector<int> unused_slots;
  PolicySpec policy;
  FsmSpec fsm;

  // Throws std::runtime_error naming the offending field on any missing, unknown or inconsistent value.
  static Config load(const std::string& path);
  static Config parse(const std::string& yaml_text);
};

}  // namespace g1
