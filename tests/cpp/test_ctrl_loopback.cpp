// DEP-006: the Controller threads against g1_sim over real DDS (domain 1, lo), with a test policy.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

#include "check.h"
#include "common/sim_network.h"
#include "ctrl/controller.h"
#include "sim_process.h"

using namespace g1;

namespace {
// Holds the default pose with a small marker on one joint; can be told to misbehave.
struct TestPolicy : Policy {
  std::atomic<int> mode{0}, resets{0}, calls{0}, bad_state{0};
  std::atomic<bool> release{false};
  std::atomic<unsigned> reset_us{0};
  void reset() override {
    ++resets;
    usleep(reset_us);
  }
  std::array<float, kJoints> act(const RobotState& s, const VelocityCommand& c) override {
    ++calls;
    if (s.mode_pr != 0 || s.mode_machine != 10 || s.tick > 4'000'000'000u) ++bad_state;
    if (mode == 1) throw std::runtime_error("test failure");
    if (mode == 2) usleep(60'000);
    if (mode == 4 || mode == 5) {  // an inference that ends long after its epoch; its result must never be used
      for (int i = 0; i < 6000 && !release; ++i) usleep(1000);
      std::array<float, kJoints> a{};
      a[7] = 8.f;
      return a;
    }
    std::array<float, kJoints> a{};
    a[7] = -0.4f - 0.0f * c.vx;  // policy index 7 = left elbow (arm order)
    if (mode == 3) a[0] = std::nanf("");
    return a;
  }
};
template <class F>
bool wait_until(F&& f, int ms) {
  for (int t = 0; t < ms; t += 2) {
    if (f()) return true;
    usleep(2000);
  }
  return f();
}
std::string events;
void collect(Controller& c) {
  for (const auto& e : c.take_events()) events += e + "\n", std::printf("  %s\n", e.c_str());
}
bool saw(Controller& c, const std::string& s) {
  return wait_until([&] { collect(c); return events.find(s) != std::string::npos; }, 1000);
}
}  // namespace

int main(int, char** argv) {
  const Config cfg = Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");
  init_sim_network();
  static std::atomic<uint32_t> commands{0};
  static CmdBuffer wire;  // what a robot would accept
  static std::atomic<float> max_elbow{0};
  static unitree::robot::ChannelSubscriber<LowCmdMsg> monitor(kLowCmdTopic);
  monitor.InitChannel([](const void* m) {
    const auto& cmd = *static_cast<const LowCmdMsg*>(m);
    ++commands;
    wire.admit(cmd);
    max_elbow = std::max(max_elbow.load(), cmd.motor_cmd()[18].q());
  });
  static unitree::robot::ChannelPublisher<LowCmdMsg> foreign(kLowCmdTopic);
  foreign.InitChannel();
  static unitree::robot::ChannelPublisher<LowStateMsg> fake_state(kLowStateTopic);
  fake_state.InitChannel();

  Process sim(argv[1], {"--band", "on"}, 100);
  auto policy = std::make_shared<TestPolicy>();
  ControllerOptions opt;
  opt.policy = policy;
  opt.command = std::make_shared<FixedCommand>(cfg.policy, "0,0,0");
  opt.record = true;
  auto& c = *new Controller(cfg, opt);
  c.start();
  CHECK(wait_until([&] { return c.states().accepted() > 100; }, 8000));
  usleep(300'000);
  CHECK(commands == 0);  // IDLE is silent on the wire

  c.requests().arm();
  CHECK(saw(c, "IDLE -> Passive"));
  usleep(200'000);
  CHECK(commands > 80 && wire.latest()->value.kd[3] == 3.f && wire.latest()->value.kp[3] == 0.f);
  const uint32_t n0 = commands;
  usleep(1'000'000);
  CHECK_NEAR(commands - n0, 500, 25);  // 500 Hz on the wire

  c.requests().fixstand();
  CHECK(saw(c, "Passive -> FixStand"));
  usleep(3'500'000);
  double worst = 0;
  for (const auto& j : cfg.joints) worst = std::fmax(worst, std::fabs(c.states().latest()->value.q[j.slot] - j.q_default));
  std::printf("FixStand hold error (hanging): %.3f rad\n", worst);
  CHECK(worst < 0.1);

  c.requests().rl();
  CHECK(saw(c, "FixStand -> RL"));
  usleep(2'000'000);
  CHECK(c.final_state() == State::kRl && policy->resets == 1);
  CHECK_NEAR(policy->calls, 200, 10);  // 100 Hz
  CHECK_NEAR(wire.latest()->value.q[18], 1.309 - 0.2, 1e-5);   // left elbow: default + 0.5 * a
  CHECK_NEAR(wire.latest()->value.q[25], 1.309, 1e-5);         // right elbow unchanged
  CHECK_NEAR(c.states().latest()->value.q[18], 1.309 - 0.2, 0.1);  // and the simulated joint follows

  // AB-mode samples with a valid CRC, interleaved with the valid stream over about 60 policy ticks: all dropped,
  // the policy never sees one, and single bad samples are no fault
  RobotState ab = c.states().latest()->value;
  ab.mode_pr = 1;
  ab.tick = 4'200'000'000u;
  const LowStateMsg ab_msg = encode(ab);
  for (int i = 0; i < 200; ++i) fake_state.Write(ab_msg), usleep(3000);
  usleep(50'000);
  // not exactly 200: the SDK reader keeps only the newest sample, so one of two simultaneous arrivals can be lost
  const uint32_t ab_seen = c.states().rejected(Reject::kBadModePr);
  std::printf("AB-mode samples seen and dropped: %u of 200\n", ab_seen);
  CHECK(ab_seen >= 180 && policy->bad_state == 0 && c.final_state() == State::kRl);

  // policy failures: error, non-finite action, stall; each ends in Passive and a new epoch works again
  const char* reason[] = {"", "RL -> Passive: policy error", "non-finite action", "stale policy target"};
  for (int mode : {1, 3, 2}) {
    if (c.final_state() != State::kRl) {
      c.requests().fixstand();
      usleep(3'100'000);
      events.clear();
      c.requests().rl();
      CHECK(saw(c, "FixStand -> RL"));
      usleep(200'000);
      CHECK(c.final_state() == State::kRl);
    }
    policy->mode = mode;
    CHECK(saw(c, reason[mode == 3 ? 2 : mode == 2 ? 3 : 1]));
    CHECK(wait_until([&] { return c.final_state() == State::kPassive; }, 500));
    policy->mode = 0;
    usleep(100'000);
    CHECK(wire.latest()->value.kp[0] == 0.f);
  }
  CHECK(policy->resets == 3);

  // an inference still running when RL is left and entered again; it ends within the first cycles of the new epoch.
  // Its result is never commanded, and the new epoch is served normally.
  c.requests().fixstand();
  usleep(3'100'000);
  c.requests().rl();
  usleep(200'000);
  CHECK(c.final_state() == State::kRl);
  events.clear();
  policy->mode = 4;
  CHECK(saw(c, "stale policy target"));
  policy->mode = 0;
  c.requests().fixstand();
  usleep(3'050'000);
  CHECK(c.final_state() == State::kFixStand);
  c.requests().rl();
  CHECK(wait_until([&] { return c.final_state() == State::kRl; }, 100));
  policy->reset_us = 5000;  // keeps whatever the old inference left visible for at least two control cycles
  policy->release = true;
  usleep(300'000);
  CHECK(c.final_state() == State::kRl && max_elbow < 2.f);
  CHECK(policy->resets == 5);
  policy->reset_us = 0;
  c.requests().stop();
  CHECK(saw(c, "RL -> Passive: user stop"));

  // LowState loss: the simulator is stopped while standing
  c.requests().fixstand();
  usleep(500'000);
  CHECK(c.final_state() == State::kFixStand);
  CHECK(sim.stop() == 0);
  CHECK(saw(c, "FixStand -> Passive: invalid or stale LowState"));

  // another controller appears: silence within a few cycles, for good
  CHECK(wait_until([&] { return commands > 0; }, 100));
  JointCommand other;
  other.mode[0] = 1;
  for (int i = 0; i < 5 && !c.finished(); ++i) foreign.Write(encode(other)), usleep(4000);
  CHECK(wait_until([&] { return c.finished(); }, 200));
  CHECK(saw(c, "Passive -> SILENT"));
  usleep(50'000);
  const uint32_t after = commands;
  usleep(300'000);
  CHECK(commands == after);
  CHECK(c.join());
  CHECK(c.final_state() == State::kSilent);
  std::printf("%s%s", c.timing_report().c_str(), sim.text.c_str());
  CHECK_NEAR(c.control_period().quantile_ms(0.5), 2.0, 0.05);
  CHECK_NEAR(c.policy_period().quantile_ms(0.5), 10.0, 0.1);
  CHECK(c.records().size() > 200);
  const std::string report = c.timing_report();
  CHECK(report.find("control period    n ") != std::string::npos && report.find("policy period     n ") != std::string::npos);

  // --entry rl with a policy that does not return: damping, normal exit sequence, and the process can still end
  static std::atomic<bool> feeding{true};
  RobotState still;
  still.quat_wxyz = {1, 0, 0, 0};
  still.mode_machine = 10;
  std::thread feeder([&] { while (feeding) fake_state.Write(encode(still)), usleep(2000); });
  opt.entry = Entry::kRl;
  policy->release = false;
  policy->mode = 5;
  auto& c2 = *new Controller(cfg, opt);
  c2.start();
  usleep(700'000);
  events.clear();
  c2.requests().arm();
  CHECK(saw(c2, "IDLE -> RL"));
  CHECK(saw(c2, "RL -> Passive: no first policy target"));
  c2.requests().exit();
  CHECK(wait_until([&] { return c2.finished(); }, 2500));
  CHECK(c2.final_state() == State::kPassive && !c2.join() && !c2.join());
  feeding = false;
  feeder.join();
  finish_process(test_result("test_ctrl_loopback"));
}
