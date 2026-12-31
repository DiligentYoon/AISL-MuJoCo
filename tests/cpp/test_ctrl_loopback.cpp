// The Controller threads against g1_sim over real DDS (domain 1, lo), with a test policy: start checks, the modes, the
// 500 Hz / 100 Hz timing with each policy target held for about 5 control cycles, faults and the exit.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <thread>
#include <vector>

#include "check.h"
#include "common/sim_network.h"
#include "ctrl/controller.h"
#include "sim_process.h"

using namespace g1;

namespace {
// Holds the default pose with a small marker on one joint that changes with every call; can be told to misbehave.
struct TestPolicy : Policy {
  std::atomic<int> mode{0}, resets{0}, calls{0}, bad_state{0};
  std::atomic<bool> release{false};
  std::atomic<unsigned> reset_us{0};
  std::atomic<int> late_throws{0}, resets_at_late_throw{0};
  void reset() override {
    ++resets;
    usleep(reset_us);
  }
  std::array<float, kJoints> act(const RobotState& s, const VelocityCommand& c) override {
    ++calls;
    if (s.tick > 4'000'000'000u) ++bad_state;
    if (mode == 1) throw std::runtime_error("test failure");
    const int m = mode;
    if (m == 4 || m == 5 || m == 6) {  // an inference that ends long after its episode; its result must never be used
      for (int i = 0; i < 6000 && !release; ++i) usleep(1000);
      if (m == 6) {
        resets_at_late_throw = resets.load();
        ++late_throws;
        throw std::runtime_error("late failure of an old episode");
      }
      std::array<float, kJoints> a{};
      a[7] = 8.f;
      return a;
    }
    std::array<float, kJoints> a{};
    a[7] = -0.4f - 0.0f * c.vx + 1e-4f * static_cast<float>(calls % 100);  // policy index 7 = left elbow (arm order)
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
  static CmdBuffer wire;  // what the simulator would accept
  static std::atomic<float> max_elbow{0};
  static std::mutex elbow_mutex;
  static std::vector<float> elbow;  // left elbow target of every command, while `recording`
  static std::atomic<bool> recording{false};
  static unitree::robot::ChannelSubscriber<LowCmdMsg> monitor(kLowCmdTopic);
  monitor.InitChannel([](const void* m) {
    const auto& cmd = *static_cast<const LowCmdMsg*>(m);
    ++commands;
    wire.admit(cmd);
    max_elbow = std::max(max_elbow.load(), cmd.motor_cmd()[18].q());
    if (recording) {
      const std::lock_guard<std::mutex> lock(elbow_mutex);
      elbow.push_back(cmd.motor_cmd()[18].q());
    }
  });
  static std::atomic<uint32_t> states{0};
  static unitree::robot::ChannelSubscriber<LowStateMsg> state_monitor(kLowStateTopic);
  state_monitor.InitChannel([](const void*) { ++states; });
  static unitree::robot::ChannelPublisher<LowCmdMsg> foreign(kLowCmdTopic);
  foreign.InitChannel();
  static unitree::robot::ChannelPublisher<LowStateMsg> fake_state(kLowStateTopic);
  fake_state.InitChannel();

  Process sim(argv[1], {"--band", "on"}, 100);
  CHECK(wait_until([&] { return states > 100; }, 8000));
  auto policy = std::make_shared<TestPolicy>();
  ControllerOptions opt;
  opt.policy = policy;
  opt.command = std::make_shared<FixedCommand>(cfg.policy, "0,0,0");
  opt.record = true;
  auto& c = *new Controller(cfg, opt);
  c.start();
  usleep(1'500'000);
  CHECK(commands == 0 && c.states().accepted() > 100);  // the start checks listen without sending

  // start: FixStand by itself, 500 Hz on the wire, the joints reach the default pose in 3 s
  CHECK(wait_until([&] { collect(c); return events.find("start checks passed, FixStand") != std::string::npos; }, 1500));
  usleep(200'000);
  CHECK(c.mode() == Mode::FixStand && wire.latest()->value.kp[3] == static_cast<float>(cfg.joints[3].kp));
  const uint32_t n0 = commands;
  usleep(1'000'000);
  CHECK_NEAR(commands - n0, 500, 25);
  usleep(2'300'000);
  double worst = 0;
  for (const auto& j : cfg.joints) worst = std::fmax(worst, std::fabs(c.states().latest()->value.q[j.slot] - j.q_default));
  std::printf("FixStand hold error (hanging): %.3f rad\n", worst);
  CHECK(worst < 0.1);

  // RL: 100 Hz policy, 500 Hz commands, each target applied in about 5 consecutive control cycles
  c.requests().rl();
  CHECK(saw(c, "FixStand -> RL: user"));
  usleep(500'000);
  recording = true;
  usleep(1'000'000);
  recording = false;
  usleep(500'000);
  CHECK(c.mode() == Mode::RL && policy->resets == 1);
  CHECK_NEAR(policy->calls, 200, 10);
  {
    const std::lock_guard<std::mutex> lock(elbow_mutex);
    std::vector<int> runs{1};
    for (size_t i = 1; i < elbow.size(); ++i) elbow[i] == elbow[i - 1] ? ++runs.back() : (runs.push_back(1), 0);
    const auto usual = std::count_if(runs.begin() + 1, runs.end() - 1, [](int n) { return n >= 4 && n <= 6; });
    const double mean = static_cast<double>(elbow.size()) / static_cast<double>(runs.size());
    std::printf("commands per policy target: mean %.2f over %zu targets, %ld of the inner ones held 4 to 6 cycles\n", mean,
                runs.size(), static_cast<long>(usual));
    CHECK(elbow.size() > 450);
    CHECK_NEAR(mean, 5.0, 0.2);
    CHECK(static_cast<double>(usual) >= 0.95 * static_cast<double>(runs.size() - 2));
  }
  CHECK_NEAR(wire.latest()->value.q[18], 1.309 - 0.2, 0.01);    // left elbow: default + 0.5 * a
  CHECK_NEAR(wire.latest()->value.q[25], 1.309, 1e-5);          // right elbow unchanged
  CHECK_NEAR(c.states().latest()->value.q[18], 1.309 - 0.2, 0.1);  // and the simulated joint follows

  // LowState samples with a bad CRC, interleaved with the valid stream: dropped, the policy never sees one, no fault
  RobotState bad = c.states().latest()->value;
  bad.tick = 4'200'000'000u;
  LowStateMsg bad_msg = encode(bad);
  bad_msg.crc(bad_msg.crc() + 1);
  for (int i = 0; i < 200; ++i) fake_state.Write(bad_msg), usleep(3000);
  usleep(50'000);
  // not exactly 200: the SDK reader keeps only the newest sample, so one of two simultaneous arrivals can be lost
  const uint32_t dropped = c.states().rejected(Reject::kCrc);
  std::printf("LowState with a bad CRC seen and dropped: %u of 200\n", dropped);
  CHECK(dropped >= 180 && policy->bad_state == 0 && c.mode() == Mode::RL);

  // a policy error: Passive in the next cycle; FixStand and RL again start a new episode
  policy->mode = 1;
  CHECK(saw(c, "RL -> Passive: policy fault: test failure"));
  CHECK(c.mode() == Mode::Passive);
  policy->mode = 0;
  usleep(100'000);
  CHECK(wire.latest()->value.kp[0] == 0.f && wire.latest()->value.kd[0] == 3.f);
  c.requests().rl();
  CHECK(saw(c, "refused: RL: only from FixStand"));
  c.requests().fixstand();
  CHECK(saw(c, "Passive -> FixStand: user"));
  c.requests().rl();  // during the ramp
  CHECK(saw(c, "FixStand -> RL: user"));
  usleep(200'000);
  CHECK(c.mode() == Mode::RL && policy->resets == 2);

  // f in RL: FixStand with the training gains, the policy episode ends; r again starts a new one
  c.requests().fixstand();
  CHECK(saw(c, "RL -> FixStand: user"));
  usleep(50'000);
  const int calls_in_fixstand = policy->calls;
  const uint32_t sent_in_fixstand = commands;
  usleep(200'000);
  CHECK(c.mode() == Mode::FixStand && policy->calls == calls_in_fixstand);
  CHECK_NEAR(commands - sent_in_fixstand, 100, 10);  // still 500 Hz on the wire
  CHECK(wire.latest()->value.kp[3] == static_cast<float>(cfg.joints[3].kp) &&
        wire.latest()->value.kd[0] == static_cast<float>(cfg.joints[0].kd));
  c.requests().rl();
  CHECK(saw(c, "FixStand -> RL: user"));
  usleep(200'000);
  CHECK(c.mode() == Mode::RL && policy->resets == 3);

  // LowState loss: the simulator is stopped while in RL
  CHECK(sim.stop() == 0);
  CHECK(saw(c, "RL -> Passive: LowState: no valid message for 20 ms"));

  // another controller appears: Terminated within a few cycles, nothing sent any more
  CHECK(wait_until([&] { return commands > 0; }, 100));
  JointCommand other;
  other.mode[0] = 1;
  for (int i = 0; i < 5 && !c.finished(); ++i) foreign.Write(encode(other, kModeMachine)), usleep(4000);
  CHECK(wait_until([&] { return c.finished(); }, 200));
  CHECK(saw(c, "Passive -> Terminated: authority lost; publishing stopped (another LowCmd publisher)"));
  usleep(50'000);
  uint32_t after = commands;
  usleep(300'000);
  CHECK(commands == after);
  CHECK(c.join() && c.lost_authority() && !c.failed());
  std::printf("%s%s", c.timing_report().c_str(), sim.text.c_str());
  CHECK_NEAR(c.control_period().quantile_ms(0.5), 2.0, 0.05);
  CHECK_NEAR(c.policy_period().quantile_ms(0.5), 10.0, 0.1);
  CHECK(c.records().size() > 200);

  // Synthetic LowState from here on, so that it can stop for a moment.
  static std::atomic<bool> feeding{true}, paused{false};
  RobotState still;
  still.quat_wxyz = {1, 0, 0, 0};
  still.mode_machine = 4;  // passed back in every LowCmd; the simulator would refuse it, `wire` counts it
  std::thread feeder([&] {
    while (feeding) {
      if (!paused) fake_state.Write(encode(still));
      usleep(2000);
    }
  });

  // An inference still running when RL is left and entered again ends within the first cycles of the new episode: its
  // result is never commanded, and the new episode is served normally. Then a policy that never returns: the exit
  // still ends the control loop, and join() reports the stuck policy.
  auto& c2 = *new Controller(cfg, opt);
  const uint32_t mode_4_before = wire.rejected(Reject::kBadModeMachine);
  c2.start();
  events.clear();
  usleep(1'800'000);
  c2.requests().rl();  // during the start checks: dropped
  CHECK(wait_until([&] { collect(c2); return events.find("start checks passed, FixStand") != std::string::npos; }, 1000));
  usleep(100'000);
  CHECK(c2.mode() == Mode::FixStand && wire.rejected(Reject::kBadModeMachine) - mode_4_before > 40);
  c2.requests().rl();
  CHECK(saw(c2, "FixStand -> RL: user"));
  usleep(100'000);
  policy->release = false;
  policy->mode = 4;
  usleep(100'000);
  max_elbow = 0;
  paused = true;
  CHECK(saw(c2, "RL -> Passive: LowState: no valid message for 20 ms"));
  paused = false;
  usleep(100'000);
  policy->mode = 0;
  c2.requests().fixstand();
  CHECK(saw(c2, "Passive -> FixStand: user"));
  c2.requests().rl();
  CHECK(wait_until([&] { return c2.mode() == Mode::RL; }, 100));
  policy->reset_us = 5000;  // keeps whatever the old inference left visible for at least two control cycles
  policy->release = true;
  usleep(300'000);
  CHECK(c2.mode() == Mode::RL && max_elbow < 2.f && policy->resets == 5);
  policy->reset_us = 0;
  // The same with an inference of the old episode that fails late: its fault belongs to that episode and is ignored.
  policy->release = false;
  policy->mode = 6;
  usleep(100'000);
  events.clear();
  paused = true;
  CHECK(saw(c2, "RL -> Passive: LowState: no valid message for 20 ms"));
  paused = false;
  usleep(100'000);
  policy->mode = 0;
  c2.requests().fixstand();
  CHECK(saw(c2, "Passive -> FixStand: user"));
  c2.requests().rl();
  CHECK(wait_until([&] { return c2.mode() == Mode::RL; }, 100));
  policy->reset_us = 5000;
  policy->release = true;
  usleep(300'000);
  collect(c2);
  CHECK(c2.mode() == Mode::RL && events.find("policy fault") == std::string::npos && policy->resets == 6);
  std::printf("  late throws %d, resets before the late throw %d\n", policy->late_throws.load(), policy->resets_at_late_throw.load());
  CHECK(policy->late_throws == 1 && policy->resets_at_late_throw == 5);  // it threw after the re-entry (release came later), in the old episode
  policy->reset_us = 0;
  policy->release = false;
  policy->mode = 5;
  usleep(100'000);
  c2.requests().exit();
  CHECK(saw(c2, "RL -> Passive: exit"));
  CHECK(wait_until([&] { return c2.finished(); }, 2500));
  CHECK(saw(c2, "exit sequence complete; publishing stopped"));
  CHECK(!c2.lost_authority() && !c2.failed() && !c2.join() && !c2.join());

  // start refusals: nothing is ever sent
  const auto refused = [&](const char* why, uint32_t foreign_writes, auto during_checks) {
    auto& r = *new Controller(cfg, opt);
    events.clear();
    after = commands;
    r.start();
    during_checks(r);
    CHECK(wait_until([&] { return r.finished(); }, 3000));
    collect(r);
    CHECK(events.find(std::string("start refused, nothing was sent: ") + why) != std::string::npos);
    CHECK(r.failed() && commands == after + foreign_writes);
  };
  refused("another LowCmd publisher", 1, [&](Controller&) {
    usleep(1'800'000);
    foreign.Write(encode(other, kModeMachine));
  });
  refused("exit requested", 0, [&](Controller& r) {
    usleep(200'000);  // pressed while the connection is made
    r.requests().exit();
  });
  feeding = false;
  feeder.join();
  refused("LowState: none received", 0, [&](Controller&) {});
  finish_process(test_result("test_ctrl_loopback"));
}
