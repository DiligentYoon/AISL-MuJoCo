// DEP-005: g1_sim over real DDS (domain 1, lo): rate, held start, refusal of bad commands, command effect,
// command gap, fixed network, virtual gamepad, video.
#include <sys/stat.h>

#include <algorithm>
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

#ifdef G1_TEST_VIDEO
  // video: one frame per 1/30 s of simulation time from t = 0, read back by ffprobe; upright (the bright horizon in the
  // upper half of the first frame); a held start gives one frame; an exclusive option; a file ffmpeg cannot write.
  // Rendered by Mesa's llvmpipe on the CPU, so that the test needs no GPU and no display.
  {
    setenv("__EGL_VENDOR_LIBRARY_FILENAMES", G1_MESA_EGL_VENDOR, 1);
    setenv("LIBGL_ALWAYS_SOFTWARE", "1", 1);
    const std::string ffmpeg = G1_FFMPEG;  // g1_sim finds the ffmpeg that CMake checked first on PATH
    const char* path = getenv("PATH");
    setenv("PATH", (ffmpeg.substr(0, ffmpeg.rfind('/')) + ":" + (path ? path : "/usr/bin:/bin")).c_str(), 1);
    unsetenv("DISPLAY");
    unsetenv("WAYLAND_DISPLAY");
    const std::string video = "/tmp/g1_test_video_" + std::to_string(getpid()) + ".mp4";
    const auto frames = [](const std::string& text) {
      const auto at = text.find(".mp4: ");
      return at == std::string::npos ? -1 : std::stoi(text.substr(at + 6));
    };
    const auto output = [](const std::string& exe, const std::vector<std::string>& args) {  // without a shell
      Process p(exe, args, 20);
      return p.wait_exit(20000) == 0 ? p.text : std::string();
    };
    const auto probe = [&] {  // width,height,frame rate,frames as encoded
      return output(G1_FFPROBE, {"-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                 "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", video});
    };
    const auto brightest_row = [&] {  // of the first frame shrunk to 10 gray rows, 0 at the top
      const std::string rows = output(G1_FFMPEG, {"-loglevel", "error", "-i", video, "-frames:v", "1", "-vf",
                                                  "scale=1:10:flags=area,format=gray", "-f", "rawvideo", "-"});
      if (rows.size() != 10) return -1;
      const auto brighter = [](char a, char b) { return static_cast<unsigned char>(a) < static_cast<unsigned char>(b); };
      return static_cast<int>(std::max_element(rows.begin(), rows.end(), brighter) - rows.begin());
    };
    Process r(sim, {"--duration", "1", "--record", video}, 40);
    CHECK(r.wait_exit(35000) == 0);
    const auto steps_at = r.text.find(" physics steps");
    const auto steps_from = steps_at == std::string::npos ? 0 : r.text.rfind(' ', steps_at - 1) + 1;
    const long steps = steps_at == std::string::npos ? -1 : std::stol(r.text.substr(steps_from, steps_at - steps_from));
    const int expected = static_cast<int>(std::floor(static_cast<double>(steps) * 0.002 * 30 + 1e-9)) + 1;  // t = 0, 1/30, ... of sim time
    CHECK(steps > 450 && frames(r.text) == expected);
    CHECK(probe() == "1280,720,30/1," + std::to_string(expected) + "\n");
    CHECK(brightest_row() >= 0 && brightest_row() < 5);
    Process h(sim, {"--hold-until-cmd", "--duration", "0.5", "--record", video}, 40);
    CHECK(h.wait_exit(35000) == 0);
    CHECK(frames(h.text) == 1);
    CHECK(probe() == "1280,720,30/1,1\n");
    unlink(video.c_str());
    Process v(sim, {"--viewer", "--record", video}, 5);
    CHECK(v.wait_exit(5000) == 2);
    CHECK(v.text.find("--viewer and --record are exclusive") != std::string::npos);
    Process f(sim, {"--duration", "0.2", "--record", "/nonexistent_dir/video.mp4"}, 40);
    CHECK(f.wait_exit(35000) == 1);
    CHECK(f.text.find("video /nonexistent_dir/video.mp4 failed") != std::string::npos);
  }
#endif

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
