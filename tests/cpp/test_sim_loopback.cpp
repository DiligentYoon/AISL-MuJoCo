// DEP-005: g1_sim over real DDS (domain 1, lo): rate, held start, refusal of bad commands, command effect,
// command gap, fixed network, virtual gamepad.
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "check.h"
#include "common/config.h"
#include "common/sim_network.h"
#include "common/state_io.h"
#include "sim_process.h"

using namespace g1;

namespace {
template <class F>
bool wait_until(F&& f, int ms) {
  for (int t = 0; t < ms; t += 5) {
    if (f()) return true;
    usleep(5000);
  }
  return f();
}
}  // namespace

int main(int, char** argv) {
  const std::string sim = argv[1];
  // no way to select another network
  for (const auto& args : std::vector<std::vector<std::string>>{{"--network", "eth0"}, {"--domain", "0"}, {"--interface", "eth0"}, {"eth0"}}) {
    Process p(sim, args, 5);
    CHECK(p.wait_exit(5000) == 2);
    CHECK(p.text.find("unknown option") != std::string::npos);
  }

  const Config cfg = Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");
  JointCommand cmd;
  for (const auto& j : cfg.joints) {
    cmd.mode[j.slot] = 1;
    cmd.q[j.slot] = static_cast<float>(j.q_default);
    cmd.kp[j.slot] = static_cast<float>(j.kp);
    cmd.kd[j.slot] = static_cast<float>(j.kd);
  }
  init_sim_network();
  static StateBuffer states;
  static unitree::robot::ChannelSubscriber<LowStateMsg> sub(kLowStateTopic);
  sub.InitChannel([](const void* m) { states.admit(*static_cast<const LowStateMsg*>(m)); });
  static unitree::robot::ChannelPublisher<LowCmdMsg> pub(kLowCmdTopic);
  pub.InitChannel();

  // virtual gamepad: keys become the packet of the remote in LowState, with a valid CRC
  {
    Process g(sim, {"--hold-until-cmd", "--gamepad"}, 30);
    CHECK(wait_until([&] { return states.accepted() > 50; }, 5000));
    const auto remote = [&] { return states.latest()->value.remote; };
    const auto stick = [&](size_t offset) {
      float v;
      std::memcpy(&v, remote().data() + offset, sizeof v);
      return v;
    };
    CHECK((remote() == std::array<uint8_t, 40>{}));
    struct Chord {
      const char* key;
      uint8_t byte2, byte3;
    };
    for (const Chord& c : {Chord{"f", 0x20, 0x10}, Chord{"r", 0x01, 0x04}, Chord{" ", 0x60, 0x02}, Chord{"q", 0x08, 0x00}}) {
      g.send(c.key);
      CHECK(wait_until([&] { return remote()[2] == c.byte2 && remote()[3] == c.byte3; }, 1000));
      const int64_t pressed = now_ns();
      CHECK(wait_until([&] { return remote()[2] == 0 && remote()[3] == 0; }, 1000));
      CHECK_NEAR(static_cast<double>(now_ns() - pressed) * 1e-9, 0.1, 0.03);
    }
    g.send(" r");  // both presses arrive, one after the other
    CHECK(wait_until([&] { return remote()[2] == 0x60 && remote()[3] == 0x02; }, 1000));
    CHECK(wait_until([&] { return remote()[2] == 0 && remote()[3] == 0; }, 1000));
    CHECK(wait_until([&] { return remote()[2] == 0x01 && remote()[3] == 0x04; }, 1000));
    CHECK(wait_until([&] { return remote()[2] == 0; }, 1000));
    g.send("frfrfrfr ");  // a stop does not wait for them, and they do not come after it
    CHECK(wait_until([&] { return remote()[2] == 0x60 && remote()[3] == 0x02; }, 50));
    usleep(130000);
    for (int i = 0; i < 60; ++i) {
      CHECK(remote()[2] == 0);
      usleep(5000);
    }
    g.send("wwwwwaaaaa");  // 5 of 15 forward, 5 of 10 to the left
    CHECK(wait_until([&] { return stick(8) == -0.5f; }, 1000));
    CHECK_NEAR(stick(20), 1.0 / 3, 1e-6);
    g.send(std::string(40, 'w') + std::string(40, 'd'));
    CHECK(wait_until([&] { return stick(8) == 1.f; }, 1000));
    CHECK(stick(20) == 1.f);  // ends at the full deflection
    for (size_t i : {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 24, 39}) CHECK(remote()[i] == 0);
    g.send("c7x");  // '7' belongs to the band, which is off; 'x' has no meaning
    CHECK(wait_until([&] { return remote() == std::array<uint8_t, 40>{}; }, 1000));
    CHECK(states.reject_total() == 0);  // every one of these messages had the right CRC
    CHECK(g.stop() == 0);
    CHECK(g.text.find("length") == std::string::npos);  // the line a band key prints
  }

  Process p(sim, {"--init", "training", "--hold-until-cmd", "--band", "on"}, 30);
  const uint32_t before = states.accepted();
  CHECK(wait_until([&] { return states.accepted() > before + 50; }, 5000));
  p.send("f");  // no gamepad without --gamepad

  // held: published at 500 Hz, physics not advancing
  const uint32_t n0 = states.accepted();
  const int64_t t0 = now_ns();
  usleep(2000000);
  const double hz = (states.accepted() - n0) / (static_cast<double>(now_ns() - t0) * 1e-9);
  std::printf("LowState rate while held: %.1f Hz\n", hz);
  CHECK(hz > 475 && hz < 525);
  CHECK(states.latest()->value.tick == 0 && states.reject_total() == 0);
  CHECK(states.latest()->value.mode_machine == 10);
  CHECK((states.latest()->value.remote == std::array<uint8_t, 40>{}));
  for (const auto& j : cfg.joints) CHECK_NEAR(states.latest()->value.q[j.slot], j.q_default, 1e-6);

  // refused commands do not start the physics
  LowCmdMsg bad = encode(cmd, kModeMachine);
  bad.motor_cmd()[3].q() += 0.5f;  // CRC no longer matches
  LowCmdMsg ab = encode(cmd, kModeMachine);
  ab.mode_pr(1);
  ab.crc(message_crc(ab));
  for (int i = 0; i < 10; ++i) pub.Write(bad), pub.Write(ab), usleep(2000);
  usleep(50000);
  CHECK(states.latest()->value.tick == 0);

  // a valid command starts it and moves the joint it names, through DDS and the slot mapping
  const int elbow = 18, r_elbow = 25;  // left_elbow_joint, right_elbow_joint
  cmd.q[elbow] = 0.8f;
  for (int i = 0; i < 1000; ++i) pub.Write(encode(cmd, kModeMachine)), usleep(2000);
  auto s = states.latest();
  std::printf("after 2 s: tick %u, left elbow %.3f, right elbow %.3f\n", s->value.tick, s->value.q[elbow], s->value.q[r_elbow]);
  CHECK(s->value.tick > 500);
  CHECK_NEAR(s->value.q[elbow], 0.8, 0.1);
  CHECK_NEAR(s->value.q[r_elbow], 1.309, 0.1);

  // command loss: the last valid command is held, the gap is logged, the state keeps coming
  const uint32_t tick = s->value.tick;
  CHECK(p.wait_for("LowCmd gap > 20 ms", 2000));
  usleep(500000);
  s = states.latest();
  CHECK(s->value.tick > tick + 200);
  CHECK_NEAR(s->value.q[elbow], 0.8, 0.1);

  // stopped while commands keep arriving: clean exit, summary printed
  std::atomic<bool> streaming{true};
  std::thread stream([&] { while (streaming) pub.Write(encode(cmd, kModeMachine)), usleep(200); });
  usleep(100000);
  CHECK(p.stop() == 0);
  streaming = false;
  stream.join();
  CHECK(p.wait_for("LowCmd gap of ", 0));
  std::printf("%s", p.text.c_str());
  CHECK(p.text.find("domain 1, interface lo") != std::string::npos);
  CHECK(p.text.find("20 rejected (crc 10, not finite 0, mode_machine 0, mode_pr 10)") != std::string::npos);
  finish_process(test_result("test_sim_loopback"));
}
