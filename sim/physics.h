// MuJoCo physics, actuator PD and state extraction (IMPL.md §4.1, §4A "State timing"). No DDS, no threads:
// exactly one thread (the physics thread) may use a Physics object.
#pragma once
#include <mujoco/mujoco.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "common/config.h"
#include "common/types.h"
#include "sim/elastic_band.h"

namespace g1 {

class Physics {
 public:
  // Loads the scene and refuses a model that disagrees with the configuration (timestep, joints, armature, effort).
  Physics(const std::string& scene_xml, const Config& cfg);

  // Keyframe `training_init`: base at z 0.78, identity orientation, q_default, zero velocity.
  void reset_training_init();

  // Other initial state: "qpos,qvel" (30 + 29 numbers, MuJoCo order). Refuses non-finite values, a quaternion that is
  // not normalized, joint positions outside the model's range and bodies that penetrate the floor by more than 1 mm.
  void reset_to(const std::vector<double>& qpos_qvel);

  // Advances state k -> k+1 and returns state k (tick = k): q, dq, quat, gyro before integration; acc and tau_est
  // are the acceleration-stage values of the same state k under `cmd`. cmd == nullptr: no command yet, zero torque.
  // Throws if MuJoCo reports an unstable simulation (automatic reset is disabled).
  RobotState step(const JointCommand* cmd);

  // State k without advancing (used while physics is held). Torque is zero, as no command is applied.
  RobotState observe();

  // Contacts of the last step()/observe(), for logging. Net force per body as Isaac Lab's ContactSensor reports it
  // (net_forces_w): vector sum of the normal forces of all contacts of a body, floor and self contacts alike.
  struct Contacts {
    double left_foot, right_foot;  // vertical force on the ankle_roll links [N]
    double other;                  // largest |net force| of a body that is not an ankle link [N]
  };
  Contacts contacts();

  ElasticBand band;  // applied to torso_link at every step; disabling it zeroes the applied force

  const mjModel* model() const { return m_.get(); }
  mjData* data() { return d_.get(); }  // tests and logging
  uint64_t steps() const { return k_; }

 private:
  struct ModelDeleter {
    void operator()(mjModel* m) const { mj_deleteModel(m); }
  };
  struct DataDeleter {
    void operator()(mjData* d) const { mj_deleteData(d); }
  };
  struct Ids {
    int slot, dof, act, s_pos, s_vel, s_tau;
    double effort;
  };
  void read_position_velocity(RobotState& s) const;
  void read_acceleration(RobotState& s) const;
  void check_stable() const;
  int left_foot_ = -1, right_foot_ = -1;
  std::vector<bool> ankle_;  // by body id
  std::vector<std::array<double, 3>> net_;  // work space of contacts()

  std::unique_ptr<mjModel, ModelDeleter> m_;
  std::unique_ptr<mjData, DataDeleter> d_;
  std::array<Ids, kJoints> ids_{};
  int s_quat_ = -1, s_gyro_ = -1, s_acc_ = -1, torso_ = -1, key_ = -1;
  uint8_t mode_machine_, mode_pr_;
  uint64_t k_ = 0;
};

}  // namespace g1
