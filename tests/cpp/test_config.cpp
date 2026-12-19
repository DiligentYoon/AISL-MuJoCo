// Config loader: the committed file loads, and each seeded defect is refused with the field named.
#include <fstream>
#include <sstream>

#include "check.h"
#include "common/config.h"

namespace {
std::string slurp(const std::string& p) {
  std::ifstream in(p);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}
std::string replaced(std::string s, const std::string& a, const std::string& b) {
  const auto i = s.find(a);
  if (i == std::string::npos) {
    std::printf("pattern not found: %s\n", a.c_str());
    ++g_failures;
    return s;
  }
  return s.replace(i, a.size(), b);
}
void refused(const std::string& yaml, const std::string& needle) {
  try {
    (void)g1::Config::parse(yaml);
    std::printf("accepted a bad config (%s)\n", needle.c_str());
    ++g_failures;
  } catch (const std::runtime_error& e) {
    const bool named = std::string(e.what()).find(needle) != std::string::npos;
    if (!named) std::printf("wrong reason: '%s' (wanted '%s')\n", e.what(), needle.c_str());
    CHECK(named);
  }
}
}  // namespace

int main() {
  const std::string y = slurp(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");
  const auto c = g1::Config::parse(y);
  CHECK(c.joints[0].name == "left_hip_pitch_joint" && c.joints[0].slot == 0 && c.joints[0].effort == 139.0);
  CHECK(c.joints[0].kp == 99.09842681884766 && c.joints[2].kp == 40.179237365722656);
  CHECK(c.joints[13].name == "left_shoulder_pitch_joint" && c.joints[13].slot == 15);
  CHECK(c.policy.obs_dim() == 546 && c.policy.act_dim() == 23 && c.policy.history == 5);
  CHECK(c.joints[c.policy.arm[0]].name == "waist_yaw_joint");
  CHECK(c.joints[c.policy.leg[1]].name == "right_hip_pitch_joint");
  CHECK((c.unused_slots == std::vector<int>{13, 14, 20, 21, 27, 28}));
  CHECK(c.timing.decimation == 5 && c.timing.policy_dt == 0.01);

  // policy path: relative to the configuration file, not to the working directory; an absolute path is kept
  const std::string abs = std::string(G1_SOURCE_DIR) + "/config/../policies/agent_92000.onnx", tmp = "test_config_abs.yaml";
  CHECK(g1::Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml").policy.onnx == abs);
  std::ofstream(tmp) << replaced(y, "onnx: ../policies/agent_92000.onnx", "onnx: /elsewhere/p.onnx");
  CHECK(g1::Config::load(tmp).policy.onnx == "/elsewhere/p.onnx");
  std::remove(tmp.c_str());

  refused(replaced(y, "mode_machine: 10", "mode_machine: 4"), "mode_machine");
  refused(replaced(y, "mode_pr: 0", "mode_pr: 1"), "mode_pr");
  refused(replaced(y, "decimation: 5", "decimation: 4"), "decimation");
  // a self-consistent change of all rates is still refused
  refused(replaced(replaced(y, "physics_dt: 0.002", "physics_dt: 0.001"), "policy_dt: 0.01", "policy_dt: 0.005"), "physics_dt");
  refused(replaced(y, "ctrl_dt: 0.002", "ctrl_dt: 0.004"), "ctrl_dt");
  // swapping two joints of identical actuators between correctly numbered rows
  refused(replaced(replaced(replaced(y, "name: left_hip_pitch_joint", "name: TMP"), "name: right_hip_pitch_joint",
                            "name: left_hip_pitch_joint"), "name: TMP", "name: right_hip_pitch_joint"), "slot 0");
  refused(replaced(y, "slot: 15,", "slot: 16,"), "slot");
  refused(replaced(y, "slot: 1,", "slot: 13,"), "slot");
  refused(replaced(y, "name: left_knee_joint", "name: left_hip_yaw_joint"), "duplicate joint");
  refused(replaced(y, "name: left_knee_joint", "name: knee"), "slot 3");
  refused(replaced(y, "kp: 40.179237365722656", "kp: .nan"), "not finite");
  refused(replaced(y, "kp: 40.179237365722656", "kp: -1"), "kp");
  refused(replaced(y, "kd: 2.557889699935913, ", ""), "missing key joint.kd");
  refused(replaced(y, "[waist_yaw_joint, left_shoulder_pitch_joint", "[waist_yaw_joint, waist_yaw_joint"), "twice");
  refused(replaced(y, "history: 5", "history: 4"), "policy.obs");
  refused(replaced(y, "unused_slots: [13,", "unused_slots: [12,"), "unused slot");
  refused(replaced(y, "exit_damping_s: 2.0", "exit_damping_s: 2.0, extra: 1"), "unknown key");
  refused(replaced(y, "gains: training", "gains: rl_lab"), "gains");
  // keys the controller does not have
  refused(replaced(y, "timing: {", "hw: {domain: 0}\ntiming: {"), "unknown key config.hw");
  refused(replaced(y, "exit_damping_s: 2.0", "exit_damping_s: 2.0, bad_orientation_rad: 1.0"), "unknown key fsm.bad_orientation_rad");
  refused(replaced(y, "state_timeout: 0.02", "state_timeout: 0.02, target_timeout: 0.03"), "unknown key timing.target_timeout");
  refused(replaced(y, "  input: observations", "  sha256: 0\n  input: observations"), "unknown key policy.sha256");
  refused("{", "YAML syntax");
  return test_result("test_config");
}
