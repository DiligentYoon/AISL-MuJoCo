#include "sim/physics.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace g1 {
namespace {
int id_of(const mjModel* m, int type, const std::string& name) {
  const int id = mj_name2id(m, type, name.c_str());
  if (id < 0) throw std::runtime_error("model: missing " + name);
  return id;
}
bool close(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); }
}  // namespace

Physics::Physics(const std::string& scene_xml, const Config& cfg)
    : mode_machine_(static_cast<uint8_t>(cfg.mode_machine)), mode_pr_(static_cast<uint8_t>(cfg.mode_pr)) {
  char err[1024] = "";
  m_.reset(mj_loadXML(scene_xml.c_str(), nullptr, err, sizeof err));
  if (!m_) throw std::runtime_error(std::string("model: ") + err);
  const mjModel* m = m_.get();
  if (!close(m->opt.timestep, cfg.timing.physics_dt)) throw std::runtime_error("model: timestep != timing.physics_dt");
  // mj_step1/mj_step2 split the step only for these integrators
  if (m->opt.integrator == mjINT_RK4) throw std::runtime_error("model: RK4 cannot be split");
  if (m->nu != kJoints || m->njnt != kJoints + 1) throw std::runtime_error("model: joint or actuator count");
  if (m->jnt_type[0] != mjJNT_FREE || m->jnt_qposadr[0] != 0 || m->jnt_dofadr[0] != 0)
    throw std::runtime_error("model: joint 0 is not the floating base");
  if (m->na != 0 || m->opt.disableflags != 0 || m->opt.disableactuator != 0)
    throw std::runtime_error("model: stateful actuators or disabled physics features");
  m_->opt.disableflags |= mjDSBL_AUTORESET;  // a diverged simulation must stop, not restart silently

  // a sensor must have the expected type and measure the expected object, unfiltered
  const auto sensor = [&](const std::string& name, int type, int dim, int objtype, int objid) {
    const int id = id_of(m, mjOBJ_SENSOR, name);
    if (m->sensor_type[id] != type || m->sensor_dim[id] != dim || m->sensor_objtype[id] != objtype ||
        m->sensor_objid[id] != objid || m->sensor_refid[id] != -1 || m->sensor_cutoff[id] != 0)
      throw std::runtime_error("model: sensor " + name);
    return m->sensor_adr[id];
  };
  for (int i = 0; i < kJoints; ++i) {
    const JointSpec& j = cfg.joints[i];
    const int jid = id_of(m, mjOBJ_JOINT, j.name), aid = id_of(m, mjOBJ_ACTUATOR, j.name);
    Ids& x = ids_[i];
    x = {j.slot, m->jnt_dofadr[jid], aid, sensor(j.name + "_pos", mjSENS_JOINTPOS, 1, mjOBJ_JOINT, jid),
         sensor(j.name + "_vel", mjSENS_JOINTVEL, 1, mjOBJ_JOINT, jid),
         sensor(j.name + "_tau", mjSENS_JOINTACTFRC, 1, mjOBJ_JOINT, jid), j.effort};
    if (m->jnt_type[jid] != mjJNT_HINGE || m->actuator_trntype[aid] != mjTRN_JOINT || m->actuator_dyntype[aid] != mjDYN_NONE ||
        m->actuator_forcelimited[aid] || m->jnt_actfrclimited[jid] || m->actuator_trnid[2 * aid] != jid || m->actuator_gear[6 * aid] != 1.0 || m->actuator_gaintype[aid] != mjGAIN_FIXED ||
        m->actuator_gainprm[mjNGAIN * aid] != 1.0 || m->actuator_biastype[aid] != mjBIAS_NONE)
      throw std::runtime_error("model: actuator " + j.name + " is not a unit torque motor on its joint");
    if (!m->actuator_ctrllimited[aid] || !close(m->actuator_ctrlrange[2 * aid], -j.effort) ||
        !close(m->actuator_ctrlrange[2 * aid + 1], j.effort))
      throw std::runtime_error("model: torque range of " + j.name + " != configured effort");
    if (!close(m->dof_armature[x.dof], j.armature)) throw std::runtime_error("model: armature of " + j.name);
  }
  const int imu = id_of(m, mjOBJ_SITE, "imu_in_pelvis");
  const mjtNum* iq = m->site_quat + 4 * imu;
  if (m->site_bodyid[imu] != id_of(m, mjOBJ_BODY, "pelvis") || iq[0] != 1 || iq[1] != 0 || iq[2] != 0 || iq[3] != 0)
    throw std::runtime_error("model: imu_in_pelvis is not aligned with the pelvis");
  s_quat_ = sensor("imu_quat", mjSENS_FRAMEQUAT, 4, mjOBJ_SITE, imu);
  s_gyro_ = sensor("imu_gyro", mjSENS_GYRO, 3, mjOBJ_SITE, imu);
  s_acc_ = sensor("imu_acc", mjSENS_ACCELEROMETER, 3, mjOBJ_SITE, imu);
  torso_ = id_of(m, mjOBJ_BODY, "torso_link");
  key_ = id_of(m, mjOBJ_KEY, "training_init");
  ankle_.assign(static_cast<size_t>(m->nbody), false);
  for (const char* n : {"left_ankle_pitch_link", "left_ankle_roll_link", "right_ankle_pitch_link", "right_ankle_roll_link"})
    ankle_[static_cast<size_t>(id_of(m, mjOBJ_BODY, n))] = true;
  left_foot_ = id_of(m, mjOBJ_BODY, "left_ankle_roll_link");
  right_foot_ = id_of(m, mjOBJ_BODY, "right_ankle_roll_link");
  d_.reset(mj_makeData(m));
  if (!d_) throw std::runtime_error("model: mj_makeData failed");
  reset_training_init();
}

void Physics::reset_training_init() {
  mj_resetDataKeyframe(m_.get(), d_.get(), key_);
  k_ = 0;
}

void Physics::reset_to(const std::vector<double>& v) {
  const mjModel* m = m_.get();
  if (v.size() != static_cast<size_t>(m->nq + m->nv)) throw std::runtime_error("initial state: expected " + std::to_string(m->nq + m->nv) + " values");
  for (double x : v)
    if (!std::isfinite(x)) throw std::runtime_error("initial state: not finite");
  if (std::fabs(std::sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5] + v[6] * v[6]) - 1) > 1e-6)
    throw std::runtime_error("initial state: quaternion is not normalized");
  for (int j = 1; j < m->njnt; ++j) {
    const double q = v[static_cast<size_t>(m->jnt_qposadr[j])];
    if (q < m->jnt_range[2 * j] || q > m->jnt_range[2 * j + 1])
      throw std::runtime_error(std::string("initial state: outside the range of ") + mj_id2name(m, mjOBJ_JOINT, j));
  }
  mj_resetData(m, d_.get());
  std::copy_n(v.begin(), m->nq, d_->qpos);
  std::copy_n(v.begin() + m->nq, m->nv, d_->qvel);
  k_ = 0;
  observe();
  for (int i = 0; i < d_->ncon; ++i)
    if (d_->contact[i].dist < -1e-3) throw std::runtime_error("initial state: bodies in contact penetrate by more than 1 mm");
}

Physics::Contacts Physics::contacts() {
  const mjModel* m = m_.get();
  auto& net = net_;
  net.assign(static_cast<size_t>(m->nbody), {0, 0, 0});
  for (int i = 0; i < d_->ncon; ++i) {
    const mjContact& c = d_->contact[i];
    mjtNum local[6], world[3];
    mj_contactForce(m, d_.get(), i, local);
    mju_scl3(world, c.frame, local[0]);  // normal force on the body of geom[1]; the opposite acts on geom[0]
    for (int side = 0; side < 2; ++side)
      for (size_t a = 0; a < 3; ++a) net[static_cast<size_t>(m->geom_bodyid[c.geom[side]])][a] += side ? world[a] : -world[a];
  }
  Contacts r{net[static_cast<size_t>(left_foot_)][2], net[static_cast<size_t>(right_foot_)][2], 0};
  for (size_t b = 1; b < net.size(); ++b)  // 0 = world
    if (!ankle_[b]) r.other = std::max(r.other, mju_norm3(net[b].data()));
  return r;
}

void Physics::read_position_velocity(RobotState& s) const {
  const mjtNum* y = d_->sensordata;
  s.tick = static_cast<uint32_t>(k_);
  s.mode_machine = mode_machine_;
  s.mode_pr = mode_pr_;
  for (const Ids& j : ids_) {
    s.q[j.slot] = static_cast<float>(y[j.s_pos]);
    s.dq[j.slot] = static_cast<float>(y[j.s_vel]);
  }
  for (int i = 0; i < 4; ++i) s.quat_wxyz[i] = static_cast<float>(y[s_quat_ + i]);
  for (int i = 0; i < 3; ++i) s.gyro[i] = static_cast<float>(y[s_gyro_ + i]);
}

void Physics::read_acceleration(RobotState& s) const {
  const mjtNum* y = d_->sensordata;
  for (const Ids& j : ids_) s.tau_est[j.slot] = static_cast<float>(y[j.s_tau]);
  for (int i = 0; i < 3; ++i) s.acc[i] = static_cast<float>(y[s_acc_ + i]);
}

void Physics::check_stable() const {
  for (int w : {mjWARN_BADQPOS, mjWARN_BADQVEL, mjWARN_BADQACC, mjWARN_BADCTRL})
    if (d_->warning[w].number > 0)
      throw std::runtime_error(std::string("simulation unstable: ") + mju_warningText(w, static_cast<size_t>(d_->warning[w].lastinfo)));
}

RobotState Physics::observe() {
  mju_zero(d_->ctrl, m_->nu);
  mj_checkPos(m_.get(), d_.get());
  mj_checkVel(m_.get(), d_.get());
  mj_forward(m_.get(), d_.get());
  mj_checkAcc(m_.get(), d_.get());
  check_stable();
  RobotState s;
  read_position_velocity(s);
  read_acceleration(s);
  return s;
}

RobotState Physics::step(const JointCommand* cmd) {
  mjModel* m = m_.get();
  mjData* d = d_.get();
  mj_step1(m, d);  // position and velocity stage of state k
  RobotState s;
  read_position_velocity(s);

  // PD law of unitree_mujoco (unitree_sdk2_bridge.h:168-180), evaluated on state k and clamped to the actuator effort
  for (const Ids& j : ids_) {
    double tau = 0;
    if (cmd && cmd->mode[j.slot] == 1) {  // mode 0 = motor disabled
      tau = static_cast<double>(cmd->tau[j.slot]) +
            static_cast<double>(cmd->kp[j.slot]) * (static_cast<double>(cmd->q[j.slot]) - d->sensordata[j.s_pos]) +
            static_cast<double>(cmd->kd[j.slot]) * (static_cast<double>(cmd->dq[j.slot]) - d->sensordata[j.s_vel]);
      tau = std::clamp(tau, -j.effort, j.effort);
    }
    d->ctrl[j.act] = tau;
  }
  const auto f = band.force({d->qpos[0], d->qpos[1], d->qpos[2]}, {d->qvel[0], d->qvel[1], d->qvel[2]});
  for (int i = 0; i < 3; ++i) d->xfrc_applied[6 * torso_ + i] = f[i];

  mj_step2(m, d);  // acceleration stage of state k, then integration to k+1
  read_acceleration(s);
  check_stable();
  ++k_;
  return s;
}

}  // namespace g1
