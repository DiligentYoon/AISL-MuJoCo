#include "common/config.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace g1 {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("config: " + what); }

// A map whose keys must be exactly `keys`.
YAML::Node section(const YAML::Node& parent, const std::string& name, const std::set<std::string>& keys) {
  const YAML::Node n = parent[name];
  if (!n || !n.IsMap()) fail("missing section " + name);
  std::set<std::string> seen;
  for (const auto& kv : n) {
    const auto k = kv.first.as<std::string>();
    if (!keys.count(k)) fail("unknown key " + name + "." + k);
    if (!seen.insert(k).second) fail("duplicate key " + name + "." + k);
  }
  for (const auto& k : keys)
    if (!seen.count(k)) fail("missing key " + name + "." + k);
  return n;
}

double num(const YAML::Node& n, const std::string& what) {
  double v = 0;
  try {
    v = n.as<double>();
  } catch (const YAML::Exception&) {
    fail(what + " is not a number");
  }
  if (!std::isfinite(v)) fail(what + " is not finite");
  return v;
}

double positive(const YAML::Node& n, const std::string& what) {
  const double v = num(n, what);
  if (v <= 0) fail(what + " must be > 0");
  return v;
}

int integer(const YAML::Node& n, const std::string& what) {
  try {
    return n.as<int>();
  } catch (const YAML::Exception&) {
    fail(what + " is not an integer");
  }
}

std::string text(const YAML::Node& n, const std::string& what) {
  if (!n.IsScalar() || n.Scalar().empty()) fail(what + " is not a string");
  return n.Scalar();
}

std::array<double, 2> range(const YAML::Node& n, const std::string& what) {
  if (!n.IsSequence() || n.size() != 2) fail(what + " must have 2 entries");
  const std::array<double, 2> r{num(n[0], what), num(n[1], what)};
  if (r[0] > r[1]) fail(what + " is reversed");
  return r;
}

// SDK motor slots of the G1 (IMPL.md §3.2; unitree_mujoco g1_23dof.xml motor order). Compiled in, so a config edit
// cannot silently route one joint's command to another motor. "" = not actuated on the 23-DoF robot.
constexpr std::array<const char*, kSlots> kSlotNames{
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "", "", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "", "",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "", ""};

void expect(bool ok, const std::string& what) {
  if (!ok) fail(what);
}

}  // namespace

Config Config::parse(const std::string& yaml_text) {
  YAML::Node raw;
  try {
    raw = YAML::Load(yaml_text);
  } catch (const YAML::Exception& e) {
    fail(std::string("YAML syntax: ") + e.what());
  }
  YAML::Node wrap;
  wrap["config"] = raw;
  const YAML::Node root =
      section(wrap, "config", {"robot", "timing", "hw", "joints", "unused_slots", "policy", "fsm"});
  Config c;

  const auto robot = section(root, "robot", {"name", "mode_machine", "mode_pr"});
  c.mode_machine = integer(robot["mode_machine"], "robot.mode_machine");
  c.mode_pr = integer(robot["mode_pr"], "robot.mode_pr");
  expect(c.mode_machine == 10, "robot.mode_machine must be 10 (G1 23-DoF, g1_23dof_mode_10)");
  expect(c.mode_pr == 0, "robot.mode_pr must be 0 (PR ankles)");
  c.hw_domain = integer(section(root, "hw", {"domain"})["domain"], "hw.domain");
  expect(c.hw_domain == 0, "hw.domain must be 0");

  const auto t = section(root, "timing",
                         {"physics_dt", "ctrl_dt", "decimation", "policy_dt", "state_timeout", "target_timeout",
                          "first_target_timeout"});
  c.timing.physics_dt = positive(t["physics_dt"], "timing.physics_dt");
  c.timing.ctrl_dt = positive(t["ctrl_dt"], "timing.ctrl_dt");
  c.timing.policy_dt = positive(t["policy_dt"], "timing.policy_dt");
  c.timing.decimation = integer(t["decimation"], "timing.decimation");
  c.timing.state_timeout = positive(t["state_timeout"], "timing.state_timeout");
  c.timing.target_timeout = positive(t["target_timeout"], "timing.target_timeout");
  c.timing.first_target_timeout = positive(t["first_target_timeout"], "timing.first_target_timeout");
  // fixed by the training environment and the human's decision (IMPL.md §4.4)
  expect(c.timing.physics_dt == 0.002, "timing.physics_dt must be 0.002");
  expect(c.timing.ctrl_dt == 0.002, "timing.ctrl_dt must be 0.002");
  expect(c.timing.decimation == 5, "timing.decimation must be 5");
  expect(c.timing.policy_dt == 0.01, "timing.policy_dt must be 0.01");

  const auto joints = root["joints"];
  expect(joints.IsSequence() && joints.size() == kJoints, "joints must have 23 entries");
  std::set<std::string> names;
  std::set<int> slots;
  int prev = -1;
  for (int i = 0; i < kJoints; ++i) {
    YAML::Node w;
    w["joint"] = joints[i];
    const auto n = section(w, "joint", {"name", "slot", "q_default", "kp", "kd", "armature", "effort", "vel",
                                        "pos_lim", "soft_pos_lim"});
    JointSpec& j = c.joints[i];
    j.name = text(n["name"], "joint.name");
    j.slot = integer(n["slot"], j.name + ".slot");
    expect(names.insert(j.name).second, "duplicate joint " + j.name);
    expect(j.slot >= 0 && j.slot < kSlots && slots.insert(j.slot).second, "bad or duplicate slot for " + j.name);
    expect(j.name == kSlotNames[j.slot], j.name + " is not the motor of slot " + std::to_string(j.slot));
    expect(j.slot > prev, "joints are not in SDK slot order at " + j.name);
    prev = j.slot;
    j.q_default = num(n["q_default"], j.name + ".q_default");
    j.kp = positive(n["kp"], j.name + ".kp");
    j.kd = positive(n["kd"], j.name + ".kd");
    j.armature = positive(n["armature"], j.name + ".armature");
    j.effort = positive(n["effort"], j.name + ".effort");
    j.vel = positive(n["vel"], j.name + ".vel");
    j.pos_lim = range(n["pos_lim"], j.name + ".pos_lim");
    j.soft_pos_lim = range(n["soft_pos_lim"], j.name + ".soft_pos_lim");
    expect(j.q_default >= j.pos_lim[0] && j.q_default <= j.pos_lim[1], j.name + ".q_default outside pos_lim");
  }

  const auto unused = root["unused_slots"];
  expect(unused.IsSequence() && unused.size() == kSlots - kJoints, "unused_slots must have 6 entries");
  for (const auto& u : unused) {
    const int s = integer(u, "unused_slots");
    expect(s >= 0 && s < kSlots && slots.insert(s).second, "unused slot out of range, duplicate or used by a joint");
    c.unused_slots.push_back(s);
  }
  expect(std::equal(kUnusedSlots.begin(), kUnusedSlots.end(), c.unused_slots.begin()), "unused slot list differs from D3");

  const auto p = section(root, "policy", {"onnx", "sha256", "checkpoint_sha256", "input", "output", "obs", "act",
                                          "order", "history", "history_init", "action_scale", "phase_period_s",
                                          "command"});
  PolicySpec& ps = c.policy;
  ps.onnx = text(p["onnx"], "policy.onnx");
  ps.sha256 = text(p["sha256"], "policy.sha256");
  expect(ps.sha256.size() == 64 && ps.sha256.find_first_not_of("0123456789abcdef") == std::string::npos,
         "policy.sha256 is not a lowercase sha256");
  ps.input = text(p["input"], "policy.input");
  ps.output = text(p["output"], "policy.output");
  const auto obs = section(p, "obs", {"arm", "leg"}), act = section(p, "act", {"arm", "leg"}),
             order = section(p, "order", {"arm", "leg"});
  ps.obs_arm = integer(obs["arm"], "policy.obs.arm");
  ps.obs_leg = integer(obs["leg"], "policy.obs.leg");
  ps.act_arm = integer(act["arm"], "policy.act.arm");
  ps.act_leg = integer(act["leg"], "policy.act.leg");
  std::set<int> used;
  const auto resolve = [&](const YAML::Node& list, const std::string& what) {
    expect(list.IsSequence(), what + " must be a list");
    std::vector<int> ids;
    for (const auto& n : list) {
      const auto name = n.as<std::string>();
      const auto it = std::find_if(c.joints.begin(), c.joints.end(), [&](const JointSpec& j) { return j.name == name; });
      expect(it != c.joints.end(), what + ": unknown joint " + name);
      const int id = static_cast<int>(it - c.joints.begin());
      expect(used.insert(id).second, what + ": joint listed twice: " + name);
      ids.push_back(id);
    }
    return ids;
  };
  ps.arm = resolve(order["arm"], "policy.order.arm");
  ps.leg = resolve(order["leg"], "policy.order.leg");
  expect(static_cast<int>(ps.arm.size()) == ps.act_arm && static_cast<int>(ps.leg.size()) == ps.act_leg &&
             ps.act_dim() == kJoints,
         "policy.order does not match policy.act");
  ps.history = integer(p["history"], "policy.history");
  expect(ps.history > 0, "policy.history must be > 0");
  expect(text(p["history_init"], "policy.history_init") == "zeros", "policy.history_init must be zeros");
  // frame = gyro 3, gravity 3, command 3, sin, cos, then q, dq, previous action per joint
  const auto frame = [](int n) { return 11 + 3 * n; };
  expect(ps.obs_arm == (1 + ps.history) * frame(ps.act_arm) && ps.obs_leg == (1 + ps.history) * frame(ps.act_leg),
         "policy.obs does not match joints and history");
  ps.action_scale = positive(p["action_scale"], "policy.action_scale");
  ps.phase_period_s = positive(p["phase_period_s"], "policy.phase_period_s");
  const auto cmd = section(p, "command", {"vx", "vy", "wz"});
  ps.vx = range(cmd["vx"], "policy.command.vx");
  ps.vy = range(cmd["vy"], "policy.command.vy");
  ps.wz = range(cmd["wz"], "policy.command.wz");

  const auto f = section(root, "fsm", {"passive", "fixstand", "bad_orientation_rad", "exit_damping_s"});
  c.fsm.passive_kd = positive(section(f, "passive", {"kd"})["kd"], "fsm.passive.kd");
  const auto fx = section(f, "fixstand", {"duration_s", "gains"});
  c.fsm.fixstand_duration_s = positive(fx["duration_s"], "fsm.fixstand.duration_s");
  expect(text(fx["gains"], "fsm.fixstand.gains") == "training", "fsm.fixstand.gains must be training (D2)");
  c.fsm.bad_orientation_rad = positive(f["bad_orientation_rad"], "fsm.bad_orientation_rad");
  c.fsm.exit_damping_s = positive(f["exit_damping_s"], "fsm.exit_damping_s");
  return c;
}

Config Config::load(const std::string& path) {
  std::ifstream in(path);
  if (!in) fail("cannot open " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  Config c = parse(ss.str());
  const std::filesystem::path onnx(c.policy.onnx);  // a relative policy path starts at the configuration file
  if (onnx.is_relative()) c.policy.onnx = (std::filesystem::path(path).parent_path() / onnx).string();
  return c;
}

}  // namespace g1
