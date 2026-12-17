// DEP-004: timestep, PD torque law with saturation, state extraction, stage timing, elastic band.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "common/config.h"
#include "sim/band_keys.h"
#include "sim/physics.h"

namespace {
const std::string kScene = G1_SOURCE_DIR "/sim/model/scene.xml";

int joint_id(const mjModel* m, const std::string& n) { return mj_name2id(m, mjOBJ_JOINT, n.c_str()); }

g1::JointCommand hold_default(const g1::Config& c) {
  g1::JointCommand cmd;
  for (const auto& j : c.joints) {
    cmd.mode[j.slot] = 1;
    cmd.q[j.slot] = static_cast<float>(j.q_default);
    cmd.kp[j.slot] = static_cast<float>(j.kp);
    cmd.kd[j.slot] = static_cast<float>(j.kd);
  }
  return cmd;
}

// Random commands around the state: every step's applied torque, returned state and stage timing are checked against
// values recomputed here from raw qpos/qvel and against a second mjData evaluated with mj_forward.
void test_pd_and_extraction(const g1::Config& cfg) {
  g1::Physics p(kScene, cfg);
  const mjModel* m = p.model();
  mjData* ref = mj_makeData(m);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(-1, 1);
  g1::JointCommand cmd = hold_default(cfg);
  int saturated = 0, linear = 0, contacts = 0;
  for (int k = 0; k < 1500; ++k) {
    if (k % 7 == 0)
      for (const auto& j : cfg.joints) {
        const float big = u(rng) > 0.5f ? 6.0f : 0.3f;  // some commands must saturate the actuator
        cmd.q[j.slot] = static_cast<float>(j.q_default) + big * u(rng);
        cmd.dq[j.slot] = u(rng);
        cmd.tau[j.slot] = 2 * u(rng);
        cmd.mode[j.slot] = u(rng) > -0.9f ? 1 : 0;
      }
    // garbage in the unused slots must have no effect (there is no actuator behind them)
    for (int s : cfg.unused_slots) cmd.mode[s] = 1, cmd.q[s] = 100, cmd.kp[s] = 1000, cmd.tau[s] = 50;

    mjData* d = p.data();
    const std::vector<mjtNum> qpos(d->qpos, d->qpos + m->nq), qvel(d->qvel, d->qvel + m->nv);
    const std::vector<mjtNum> warm(d->qacc_warmstart, d->qacc_warmstart + m->nv);
    const double t0 = d->time;
    const g1::RobotState s = p.step(&cmd);

    CHECK_NEAR(d->time - t0, 0.002, 1e-12);
    CHECK(s.tick == static_cast<uint32_t>(k) && s.mode_machine == 10 && s.mode_pr == 0);
    // reference evaluation of state k under the torque computed here
    mju_copy(ref->qpos, qpos.data(), m->nq);
    mju_copy(ref->qvel, qvel.data(), m->nv);
    mju_copy(ref->qacc_warmstart, warm.data(), m->nv);
    for (const auto& j : cfg.joints) {
      const int jid = joint_id(m, j.name), act = mj_name2id(m, mjOBJ_ACTUATOR, j.name.c_str());
      const double q = qpos[m->jnt_qposadr[jid]], dq = qvel[m->jnt_dofadr[jid]];
      const int sl = j.slot;
      double tau = static_cast<double>(cmd.kp[sl]) * (cmd.q[sl] - q) + static_cast<double>(cmd.kd[sl]) * (cmd.dq[sl] - dq) + cmd.tau[sl];
      if (std::fabs(tau) > j.effort) ++saturated; else ++linear;
      tau = std::fmax(-j.effort, std::fmin(j.effort, tau));
      if (cmd.mode[sl] != 1) tau = 0;
      ref->ctrl[act] = tau;
      CHECK_NEAR(d->ctrl[act], tau, 1e-9);  // our clamp, before MuJoCo applies ctrlrange
      CHECK_NEAR(d->actuator_force[act], tau, 1e-9);
      CHECK_NEAR(d->qfrc_actuator[m->jnt_dofadr[jid]], tau, 1e-9);
      CHECK_NEAR(s.tau_est[sl], tau, 1e-4);
      CHECK_NEAR(s.q[sl], q, 1e-6);
      CHECK_NEAR(s.dq[sl], dq, 1e-5 * std::fmax(1.0, std::fabs(dq)));
    }
    for (int sl : cfg.unused_slots) CHECK(s.q[sl] == 0 && s.dq[sl] == 0 && s.tau_est[sl] == 0);
    mj_forward(m, ref);
    contacts += ref->ncon;
    // pelvis orientation (w x y z) and body-frame angular velocity: free-joint qpos[3:7], qvel[3:6]
    for (int i = 0; i < 4; ++i) CHECK_NEAR(s.quat_wxyz[i], qpos[3 + i], 1e-6);
    for (int i = 0; i < 3; ++i) CHECK_NEAR(s.gyro[i], qvel[3 + i], 1e-5 * std::fmax(1.0, std::fabs(qvel[3 + i])));
    const int acc = m->sensor_adr[mj_name2id(m, mjOBJ_SENSOR, "imu_acc")];
    for (int i = 0; i < 3; ++i)
      CHECK_NEAR(s.acc[i], ref->sensordata[acc + i], 1e-4 * std::fmax(1.0, std::fabs(ref->sensordata[acc + i])));
  }
  std::printf("pd: %d saturated, %d linear joint-steps, %d contacts\n", saturated, linear, contacts);
  CHECK(saturated > 1000 && linear > 1000 && contacts > 1000);
  mj_deleteData(ref);
}

// Independent physical expectations (not read from MuJoCo sensors of the same stage).
void test_free_fall(const g1::Config& cfg) {
  g1::Physics p(kScene, cfg);
  mjData* d = p.data();
  d->qpos[2] = 5.0;
  const double z0 = d->qpos[2];
  g1::RobotState s;
  for (int k = 0; k < 100; ++k) s = p.step(nullptr);  // no command: zero torque
  for (const auto& j : cfg.joints) CHECK(s.tau_est[j.slot] == 0.0f);
  // semi-implicit Euler free fall: z = z0 - g dt^2 n(n+1)/2; proper acceleration of a falling IMU is ~0
  CHECK_NEAR(d->qpos[2], z0 - 9.81 * 0.002 * 0.002 * 100 * 101 / 2, 1e-3);
  for (float a : s.acc) CHECK_NEAR(a, 0.0, 0.2);
}

void test_hold_and_imu_sign(const g1::Config& cfg) {
  g1::Physics p(kScene, cfg);
  const g1::RobotState a = p.observe(), b = p.observe();
  CHECK(p.data()->time == 0.0 && a.tick == 0 && b.tick == 0 && a.q == b.q);  // observe does not advance
  for (const auto& j : cfg.joints) CHECK_NEAR(a.q[j.slot], j.q_default, 1e-7);

  // suspended by the band with the joints held: gravity is measured as +g upwards in the pelvis frame
  p.band.enabled = true;
  const g1::JointCommand cmd = hold_default(cfg);
  g1::RobotState s;
  double worst = 0;
  for (int k = 0; k < 5000; ++k) {
    s = p.step(&cmd);
    if (k > 4000)
      for (const auto& j : cfg.joints) worst = std::fmax(worst, std::fabs(s.q[j.slot] - j.q_default));
  }
  double R[9];
  const double q[4] = {s.quat_wxyz[0], s.quat_wxyz[1], s.quat_wxyz[2], s.quat_wxyz[3]};
  mju_quat2Mat(R, q);
  double up = 0, norm = 0;
  for (int i = 0; i < 3; ++i) up += R[6 + i] * s.acc[i], norm += static_cast<double>(s.acc[i]) * s.acc[i];
  std::printf("band: base z %.3f m, up-acc %.3f, |acc| %.3f, worst hold error %.3f rad, contacts %d\n", p.data()->qpos[2], up,
              std::sqrt(norm), worst, p.data()->ncon);
  CHECK_NEAR(up, 9.81, 0.2);
  CHECK_NEAR(std::sqrt(norm), 9.81, 0.2);
  CHECK(p.data()->qpos[2] > 1.2 && p.data()->ncon == 0);  // hangs clear of the floor
}

void test_band(const g1::Config& cfg) {
  g1::ElasticBand b;
  b.enabled = true;
  b.length = 0.5;
  auto f = b.force({0, 0, 1}, {0, 0, 0.1});  // 200*(2-0.5) - 100*0.1 = 290 up
  CHECK_NEAR(f[0], 0, 1e-12);
  CHECK_NEAR(f[2], 290, 1e-9);
  f = b.force({3, 0, -1}, {0, 0, 0});  // direction (-3, 0, 4)/5, 200*4.5 = 900
  CHECK_NEAR(f[0], -540, 1e-9);
  CHECK_NEAR(f[2], 720, 1e-9);
  f = b.force(b.point, {1, 1, 1});
  CHECK(f[0] == 0 && f[1] == 0 && f[2] == 0);  // no division by zero at the anchor

  g1::Physics p(kScene, cfg);
  const auto applied = [&] {
    double n = 0;
    for (int i = 0; i < 6 * p.model()->nbody; ++i) n += std::fabs(p.data()->xfrc_applied[i]);
    return n;
  };
  const g1::JointCommand cmd = hold_default(cfg);
  p.step(&cmd);
  CHECK(applied() == 0);  // off by default
  p.band.enabled = true;
  p.step(&cmd);
  const int torso = mj_name2id(p.model(), mjOBJ_BODY, "torso_link");
  CHECK_NEAR(p.data()->xfrc_applied[6 * torso + 2], 200 * (3 - 0.78), 2.0);
  CHECK_NEAR(applied(), std::fabs(p.data()->xfrc_applied[6 * torso + 2]), 2.0);  // force on the torso only
  p.band.enabled = false;
  p.step(&cmd);
  CHECK(applied() == 0);  // release leaves nothing behind
}

void test_refuses_mismatch(const g1::Config& cfg) {
  const auto refused = [](g1::Config c, const char* needle) {
    try {
      g1::Physics p(kScene, c);
      std::printf("accepted mismatch: %s\n", needle);
      ++g_failures;
    } catch (const std::runtime_error& e) {
      CHECK(std::strstr(e.what(), needle) != nullptr);
    }
  };
  auto c = cfg;
  c.timing.physics_dt = 0.001;
  refused(c, "timestep");
  c = cfg;
  c.joints[0].effort = 88;
  refused(c, "torque range");
  c = cfg;
  c.joints[3].armature = 0.01;
  refused(c, "armature");
  c = cfg;
  c.joints[5].name = "no_such_joint";
  refused(c, "missing");
}

std::string slurp(const std::string& p) {
  std::ifstream in(p);
  return {std::istreambuf_iterator<char>(in), {}};
}

// Models that would run but measure or actuate something else must be refused at load.
void test_refuses_bad_model(const g1::Config& cfg) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("g1_test_physics_" + std::to_string(getpid()));
  fs::create_directory(dir);
  std::string robot = slurp(G1_SOURCE_DIR "/sim/model/g1_23dof.xml");
  const auto sub = [](std::string s, const std::string& a, const std::string& b) {
    const auto i = s.find(a);
    CHECK(i != std::string::npos);
    return i == std::string::npos ? s : s.replace(i, a.size(), b);
  };
  robot = sub(robot, "../../assets/g1_23dof", G1_SOURCE_DIR "/assets/g1_23dof");
  std::ofstream(dir / "scene.xml") << slurp(kScene);
  const auto load = [&](const std::string& xml) -> std::string {
    std::ofstream(dir / "g1_23dof.xml") << xml;
    try {
      g1::Physics p((dir / "scene.xml").string(), cfg);
      return "";
    } catch (const std::runtime_error& e) {
      return e.what();
    }
  };
  const auto refused = [&](const std::string& a, const std::string& b, const char* needle) {
    const std::string why = load(sub(robot, a, b));
    if (why.find(needle) == std::string::npos) std::printf("model mutant '%s' -> '%s' (wanted '%s')\n", b.c_str(), why.c_str(), needle);
    CHECK(why.find(needle) != std::string::npos);
  };
  CHECK(load(robot).empty());  // the unmodified copy loads
  refused("name=\"left_hip_pitch_joint_pos\" joint=\"left_hip_pitch_joint\"", "name=\"left_hip_pitch_joint_pos\" joint=\"right_hip_pitch_joint\"", "sensor left_hip_pitch_joint_pos");
  refused("name=\"imu_gyro\" site=\"imu_in_pelvis\"", "name=\"imu_gyro\" site=\"imu_in_torso\"", "sensor imu_gyro");
  refused("name=\"imu_quat\" objtype=\"site\" objname=\"imu_in_pelvis\"", "name=\"imu_quat\" objtype=\"site\" objname=\"imu_in_torso\"", "sensor imu_quat");
  refused("<site name=\"imu_in_pelvis\"", "<site name=\"imu_in_pelvis\" euler=\"0 0 0.1\"", "imu_in_pelvis");
  const std::string motor = "<motor name=\"left_hip_pitch_joint\" joint=\"left_hip_pitch_joint\"";
  refused(motor, motor + " forcerange=\"-1 1\"", "actuator left_hip_pitch_joint");
  refused(motor, motor + " gear=\"2\"", "actuator left_hip_pitch_joint");
  refused(motor, "<general dyntype=\"integrator\" name=\"left_hip_pitch_joint\" joint=\"left_hip_pitch_joint\"", "stateful");
  refused("<joint name=\"left_hip_pitch_joint\"", "<joint name=\"left_hip_pitch_joint\" actuatorfrcrange=\"-1 1\"", "actuator left_hip_pitch_joint");
  refused("<option timestep=\"0.002\" />", "<option timestep=\"0.002\"><flag contact=\"disable\"/></option>", "disabled physics");
  refused("<option timestep=\"0.002\" />", "<option timestep=\"0.002\" integrator=\"RK4\" />", "RK4");
  fs::remove_all(dir);
}

void test_unstable_stops(const g1::Config& cfg) {
  g1::Physics held(kScene, cfg);
  held.data()->qvel[10] = std::nan("");
  bool held_threw = false;
  try {
    held.observe();
  } catch (const std::runtime_error&) {
    held_threw = true;
  }
  CHECK(held_threw);

  g1::Physics p(kScene, cfg);
  p.data()->qvel[10] = std::nan("");
  bool threw = false;
  try {
    for (int i = 0; i < 3; ++i) p.step(nullptr);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

// DEP-009: initial state from a file, contact forces for the log, band keys
void test_initial_state_and_contacts(const g1::Config& cfg) {
  g1::Physics p(kScene, cfg);
  const mjModel* m = p.model();
  std::vector<double> v(p.data()->qpos, p.data()->qpos + m->nq);
  v.insert(v.end(), static_cast<size_t>(m->nv), 0.0);
  std::vector<double> good = v;
  good[2] = 0.9, good[3] = std::cos(0.1), good[6] = std::sin(0.1), good[7] = 0.05, good[30] = 0.3, good[58] = -0.2;
  for (int i = 0; i < 20; ++i) p.step(nullptr);
  p.reset_to(good);
  CHECK(p.steps() == 0 && p.data()->time == 0);
  for (int i = 0; i < m->nq; ++i) CHECK(p.data()->qpos[i] == good[static_cast<size_t>(i)]);
  for (int i = 0; i < m->nv; ++i) CHECK(p.data()->qvel[i] == good[static_cast<size_t>(m->nq + i)]);
  CHECK(p.contacts().left_foot == 0 && p.contacts().right_foot == 0 && p.contacts().other == 0);  // in the air
  const auto refused = [&](size_t i, double x, const char* needle) {
    auto bad = good;
    bad[i] = x;
    try {
      p.reset_to(bad);
    } catch (const std::runtime_error& e) {
      return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
  };
  CHECK(refused(10, std::nan(""), "not finite"));
  CHECK(refused(3, 0.5, "quaternion"));
  CHECK(refused(10, 3.0, "left_knee_joint"));
  CHECK(refused(2, 0.5, "penetrate"));
  bool threw = false;
  try {
    p.reset_to({1, 2, 3});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);

  // standing still on the band's remaining pull: the feet carry the rest of the weight, nothing else touches
  g1::JointCommand c;
  for (const auto& j : cfg.joints) {
    const auto s = static_cast<size_t>(j.slot);
    c.mode[s] = 1, c.q[s] = static_cast<float>(j.q_default), c.kp[s] = static_cast<float>(j.kp), c.kd[s] = static_cast<float>(j.kd);
  }
  p.reset_training_init();
  p.band.enabled = true;
  p.band.length = 1.2;
  for (int i = 0; i < 2000; ++i) p.step(&c);
  const mjData* d = p.data();
  const double weight = mj_getTotalmass(m) * 9.81;
  const double pull = p.band.force({d->qpos[0], d->qpos[1], d->qpos[2]}, {d->qvel[0], d->qvel[1], d->qvel[2]})[2];
  const auto f = p.contacts();
  std::printf("band %.1f N + feet %.1f N, weight %.1f N\n", pull, f.left_foot + f.right_foot, weight);
  CHECK(f.left_foot > 10 && f.right_foot > 10);
  CHECK_NEAR(pull + f.left_foot + f.right_foot, weight, 5.0);
  CHECK(f.other == 0);
  // without command and band the robot ends on the floor: its body carries weight
  p.band.enabled = false;
  for (int i = 0; i < 2000; ++i) p.step(nullptr);
  CHECK(p.contacts().other > 20);

  g1::ElasticBand b;
  b.enabled = true;
  CHECK(g1::band_key(b, '8') && g1::band_key(b, '8') && g1::band_key(b, '7'));
  CHECK_NEAR(b.length, 0.1, 1e-12);
  CHECK(g1::band_key(b, '9') && !b.enabled && g1::band_key(b, '9') && b.enabled);
  CHECK(!g1::band_key(b, 'x') && b.enabled);
}
}  // namespace

int main() {
  mju_user_warning = [](const char* msg) { std::printf("mujoco warning: %s\n", msg); };  // no MUJOCO_LOG.TXT
  const auto cfg = g1::Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");
  test_pd_and_extraction(cfg);
  test_free_fall(cfg);
  test_hold_and_imu_sign(cfg);
  test_band(cfg);
  test_refuses_mismatch(cfg);
  test_refuses_bad_model(cfg);
  test_unstable_stops(cfg);
  test_initial_state_and_contacts(cfg);
  return test_result("test_physics");
}
