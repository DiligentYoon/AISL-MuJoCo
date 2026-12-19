// g1_sim: MuJoCo stand-in for the robot, headless by default. Subscribes rt/lowcmd and publishes rt/lowstate on DDS domain 1 / lo
// (compiled constants). One physics thread: step, publish, pace (IMPL.md §4.1, §4.4, §4.6).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <vector>

#include "common/config.h"
#include "common/sim_network.h"
#include "common/state_io.h"
#include "sim/band_keys.h"
#include "sim/physics.h"
#include "sim/virtual_gamepad.h"
#ifdef G1_WITH_VIEWER
#include "sim/viewer.h"
#endif
#ifdef G1_WITH_RECORDER
#include "sim/recorder.h"
#endif

#ifndef G1_WITH_VIEWER
namespace g1 {
class Viewer;
}
#endif

namespace {
std::atomic<bool> g_stop{false};  // set by signal handlers and by the viewer's thread
static_assert(std::atomic<bool>::is_always_lock_free);

struct BandEvent {
  double t;       // simulation time [s]
  bool release;
  double length;  // [m], when not released
};

struct Options {
  std::string config, scene, log, init_state, record;
  bool band = false, gamepad = false, hold = false, viewer = false;
  double duration = 0;  // wall seconds, 0 = until SIGINT/SIGTERM
  std::vector<BandEvent> band_schedule;
};

const char* kUsage =
    "g1_sim [--viewer] [--init training | --init-state FILE] [--band on|off] [--band-schedule FILE] [--gamepad]\n"
    "       [--hold-until-cmd] [--duration SECONDS] [--log FILE] [--record FILE.mp4] [--config FILE] [--scene FILE]\n"
    "  DDS: domain 1, interface lo (fixed). Starts from the training initial state by default.\n"
    "  --viewer         MuJoCo window (only if built with -DG1_VIEWER=ON); closing it ends the simulator\n"
    "  --init-state     one line 'qpos,qvel' (59 numbers, MuJoCo order) instead of the training initial state\n"
    "  --band on        virtual band holds the robot; terminal or window keys: 7 lift, 8 lower, 9 release/attach\n"
    "  --band-schedule  lines 't,length' or 't,release' (simulation time in s, band length in m); implies --band on\n"
    "  --gamepad        terminal keys operate a virtual wireless remote in LowState; without it the remote bytes are zero\n"
    "  --hold-until-cmd physics frozen, LowState published, until the first valid LowCmd\n"
    "  --record         video of the run, 1280x720 at 30 frames per simulated second, H.264 MP4 (needs ffmpeg)\n";

double to_double(const std::string& s, const std::string& what) {
  size_t n = 0;
  double v = 0;
  try {
    v = std::stod(s, &n);
  } catch (const std::exception&) {
    n = 0;
  }
  if (n == 0 || n != s.size() || !std::isfinite(v)) throw std::runtime_error("bad number for " + what + ": '" + s + "'");
  return v;
}

std::vector<double> read_init_state(const std::string& path) {
  std::ifstream in(path);
  std::string line, f;
  if (!in || !std::getline(in, line)) throw std::runtime_error("cannot read " + path);
  std::vector<double> v;
  for (std::stringstream ss(line); std::getline(ss, f, ',');) v.push_back(to_double(f, "initial state"));
  return v;
}

std::vector<BandEvent> read_schedule(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<BandEvent> out;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    const auto c = line.find(',');
    if (c == std::string::npos) throw std::runtime_error("band schedule: expected 't,length|release': " + line);
    BandEvent e{to_double(line.substr(0, c), "band time"), line.substr(c + 1) == "release", 0};
    if (!e.release) e.length = to_double(line.substr(c + 1), "band length");
    if (!out.empty() && e.t < out.back().t) throw std::runtime_error("band schedule: times must not decrease");
    out.push_back(e);
  }
  return out;
}

Options parse(int argc, char** argv) {
  Options o;
  o.config = G1_SOURCE_DIR "/config/g1_23dof_p01.yaml";
  o.scene = G1_SOURCE_DIR "/sim/model/scene.xml";
  bool init_training = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto value = [&] {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return std::string(argv[++i]);
    };
    if (a == "--band") {
      const auto v = value();
      if (v != "on" && v != "off") throw std::runtime_error("--band on|off");
      o.band = v == "on";
    } else if (a == "--band-schedule") {
      o.band_schedule = read_schedule(value());
      o.band = true;
    } else if (a == "--init") {
      if (value() != "training") throw std::runtime_error("--init training, or --init-state FILE");
      init_training = true;
    } else if (a == "--init-state") {
      o.init_state = value();
    } else if (a == "--viewer") {
      o.viewer = true;
    } else if (a == "--gamepad") {
      o.gamepad = true;
    } else if (a == "--hold-until-cmd") {
      o.hold = true;
    } else if (a == "--duration") {
      o.duration = to_double(value(), a);
      if (o.duration <= 0) throw std::runtime_error("--duration must be > 0");
    } else if (a == "--log") {
      o.log = value();
    } else if (a == "--record") {
      o.record = value();
    } else if (a == "--config") {
      o.config = value();
    } else if (a == "--scene") {
      o.scene = value();
    } else {
      throw std::runtime_error("unknown option " + a);
    }
  }
  if (init_training && !o.init_state.empty()) throw std::runtime_error("--init and --init-state are exclusive");
  if (o.viewer && !o.record.empty()) throw std::runtime_error("--viewer and --record are exclusive");
#ifndef G1_WITH_RECORDER
  if (!o.record.empty()) throw std::runtime_error("--record: this binary was built without recording (needs libEGL.so.1)");
#endif
#ifndef G1_WITH_VIEWER
  if (o.viewer) throw std::runtime_error("--viewer: this binary was built without the viewer (cmake -DG1_VIEWER=ON, needs GLFW)");
#endif
  return o;
}

// closed gaps, measured between receptions
void report_gaps(const std::vector<int64_t>& gaps_ns, double t) {
  for (const int64_t gap : gaps_ns) std::printf("g1_sim: LowCmd gap of %.1f ms ended before t %.3f\n", static_cast<double>(gap) * 1e-6, t);
  if (!gaps_ns.empty()) std::fflush(stdout);
}

// `viewer` is null in headless runs; it lives in the main thread and only ever sees copies.
[[noreturn]] void run(const Options& o, [[maybe_unused]] g1::Viewer* viewer) {
  using clock = std::chrono::steady_clock;
  const g1::Config cfg = g1::Config::load(o.config);
  g1::Physics phys(o.scene, cfg);
  if (!o.init_state.empty()) phys.reset_to(read_init_state(o.init_state));
  phys.band.enabled = o.band;
  std::ofstream log;
  if (!o.log.empty()) {
    log.open(o.log);
    if (!log) throw std::runtime_error("cannot write " + o.log);
    log.precision(9);
    log << "tick,t,x,y,z,qw,qx,qy,qz,vx_w,vy_w,vz_w,wx_b,wy_b,wz_b,band,band_length,cmd_age_ms,ncon,f_left,f_right,f_other";
    for (const char* p : {"q_", "dq_", "tau_", "qcmd_", "kp_"})
      for (const auto& j : cfg.joints) log << ',' << p << j.name;
    log << "\n";
  }

  static g1::CmdBuffer cmds;  // used by the DDS callback until the process ends
  g1::init_sim_network();
  static unitree::robot::ChannelPublisher<g1::LowStateMsg> pub(g1::kLowStateTopic);
  pub.InitChannel();
  static unitree::robot::ChannelSubscriber<g1::LowCmdMsg> sub(g1::kLowCmdTopic);
  sub.InitChannel([](const void* m) { cmds.admit(*static_cast<const g1::LowCmdMsg*>(m)); });
  std::printf("g1_sim: domain %d, interface %s, dt %.3f s, band %s%s\n", g1::kSimDomain, g1::kSimInterface,
              cfg.timing.physics_dt, o.band ? "on" : "off", o.hold ? ", physics held until the first LowCmd" : "");
  std::fflush(stdout);

  const auto dt = std::chrono::nanoseconds(2'000'000);  // = timing.physics_dt, checked by Config and Physics
  g1::KeyQueue keys;
  g1::VirtualGamepad gamepad;
  auto terminal = std::make_unique<g1::TerminalKeys>();
#ifdef G1_WITH_VIEWER
  if (viewer) viewer->load(phys.model());
#endif
#ifdef G1_WITH_RECORDER
  std::unique_ptr<g1::Recorder> recorder;
  if (!o.record.empty()) {
    recorder = std::make_unique<g1::Recorder>(phys.model(), o.record);
    recorder->offer(phys.data());  // frame 0: the state at t = 0, before the first step
  }
#endif
  if (o.band) std::printf("%s\n", g1::kBandKeyHelp), std::fflush(stdout);
  if (o.gamepad) std::printf("%s\n", g1::kGamepadKeyHelp), std::fflush(stdout);
  double f_other[3] = {0, 0, 0};  // of the last three completed steps, as the ContactSensor history of the P01 termination
  const auto start = clock::now();
  auto next = start;
  size_t next_event = 0;
  uint64_t cycles = 0, late = 0, resync = 0, write_errors = 0;
  bool open_gap = false;
  while (!g_stop && (o.duration == 0 || clock::now() - start < std::chrono::duration<double>(o.duration))) {
    while (next_event < o.band_schedule.size() && phys.data()->time >= o.band_schedule[next_event].t - 1e-9) {
      const BandEvent& e = o.band_schedule[next_event++];
      phys.band.enabled = !e.release;
      phys.band.length = e.length;
      std::printf("g1_sim: t %.3f band %s %.3f\n", phys.data()->time, e.release ? "released" : "length", e.length);
      std::fflush(stdout);
    }
    if (o.band || o.gamepad) {
      terminal->read_into(keys);
#ifdef G1_WITH_VIEWER
      if (viewer) viewer->take_keys(keys);
#endif
      for (char c : keys.take()) {
        if (o.band && g1::band_key(phys.band, c)) {
          std::printf("g1_sim: t %.3f band %s, length %.1f m\n", phys.data()->time, phys.band.enabled ? "attached" : "released", phys.band.length);
          std::fflush(stdout);
        }
        if (o.gamepad && gamepad.key(c)) {
          std::printf("g1_sim: t %.3f gamepad key '%c', left stick y %.2f, right stick x %.2f\n", phys.data()->time, c, gamepad.left_y(), gamepad.right_x());
          std::fflush(stdout);
        }
      }
    }
    const auto cmd = cmds.latest();
    int64_t age = -1;
    if (cmd) {
      // the last valid command is held for ever: the robot firmware's behaviour on command loss is unknown (O10)
      age = g1::now_ns() - cmd->rx_ns;
      report_gaps(cmds.take_new_gaps(), phys.data()->time);
      if (age > g1::CmdBuffer::kGapNs && !open_gap) {
        std::printf("g1_sim: LowCmd gap > 20 ms at t %.3f, holding the last command\n", phys.data()->time);
        std::fflush(stdout);
      }
      open_gap = age > g1::CmdBuffer::kGapNs;
    }
    if (log.is_open() && phys.steps() % 5 == 0 && (cmd || !o.hold)) {  // before the step: base state of state k
      const mjData* d = phys.data();
      log << phys.steps() << ',' << d->time;
      for (int i = 0; i < 7; ++i) log << ',' << d->qpos[i];
      for (int i = 0; i < 6; ++i) log << ',' << d->qvel[i];
      log << ',' << phys.band.enabled << ',' << phys.band.length << ',' << (age < 0 ? -1.0 : static_cast<double>(age) * 1e-6);
    }
    const bool held = o.hold && !cmd;
    const bool row = log.is_open() && phys.steps() % 5 == 0 && !held;
    g1::RobotState s = held ? phys.observe() : phys.step(cmd ? &cmd->value : nullptr);
    if (o.gamepad) s.remote = gamepad.next_packet();
    if (!pub.Write(g1::encode(s))) ++write_errors;
    if (log.is_open() && !held) {
      const auto c = phys.contacts();
      if (row) {
        log << ',' << phys.data()->ncon << ',' << c.left_foot << ',' << c.right_foot << ',' << std::max({f_other[0], f_other[1], f_other[2]});
        for (const auto& j : cfg.joints) log << ',' << s.q[j.slot];
        for (const auto& j : cfg.joints) log << ',' << s.dq[j.slot];
        for (const auto& j : cfg.joints) log << ',' << s.tau_est[j.slot];
        for (const auto& j : cfg.joints) log << ',' << (cmd ? cmd->value.q[j.slot] : 0);  // command applied to this state
        for (const auto& j : cfg.joints) log << ',' << (cmd ? cmd->value.kp[j.slot] : 0);
        log << '\n';
      }
      f_other[phys.steps() % 3] = c.other;  // after the row: state k came out of steps k-3, k-2 and k-1
    }
#ifdef G1_WITH_VIEWER
    if (viewer) viewer->show(phys.data());
#endif
#ifdef G1_WITH_RECORDER
    if (recorder) recorder->offer(phys.data());
#endif
    ++cycles;
    next += dt;
    const auto now = clock::now();
    if (now > next) {
      ++late;
      if (now - next > std::chrono::milliseconds(100)) ++resync, next = now;  // after a stall, do not race to catch up
    }
    std::this_thread::sleep_until(next);
  }
  terminal.reset();  // restores the terminal
  log.close();
#ifdef G1_WITH_RECORDER
  if (recorder) {  // the run is over: a further Ctrl-C or SIGTERM ends g1_sim at once, also while the video is rendered
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
  }
#endif
  const auto gaps = cmds.gap_summary();
  report_gaps(gaps.unreported, phys.data()->time);
  const double wall = std::chrono::duration<double>(clock::now() - start).count();
  std::printf(
      "g1_sim: %llu cycles in %.3f s (%.1f Hz), %llu physics steps, %llu late, %llu resync; LowCmd %u accepted, %u rejected"
      " (crc %u, not finite %u, mode_machine %u, mode_pr %u), %llu gaps > 20 ms, longest %.1f ms; %llu write errors; base z %.3f\n",
      static_cast<unsigned long long>(cycles), wall, static_cast<double>(cycles) / wall,
      static_cast<unsigned long long>(phys.steps()), static_cast<unsigned long long>(late),
      static_cast<unsigned long long>(resync), cmds.accepted(), cmds.reject_total(), cmds.rejected(g1::Reject::kCrc),
      cmds.rejected(g1::Reject::kNotFinite), cmds.rejected(g1::Reject::kBadModeMachine), cmds.rejected(g1::Reject::kBadModePr),
      static_cast<unsigned long long>(gaps.count),
      static_cast<double>(gaps.longest_ns) * 1e-6, static_cast<unsigned long long>(write_errors),
      phys.data()->qpos[2]);
#ifdef G1_WITH_RECORDER
  // after the summary: rendering takes time that is not part of the run
  if (recorder && !recorder->finish()) g1::finish_process(1);
#endif
  g1::finish_process(0);
}
}  // namespace

int main(int argc, char** argv) {
  mju_user_warning = [](const char* msg) { std::fprintf(stderr, "mujoco warning: %s\n", msg); };
  Options o;
  try {
    o = parse(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "g1_sim: %s\n%s", e.what(), kUsage);
    return 2;
  }
  std::signal(SIGINT, [](int) { g_stop = true; });
  std::signal(SIGTERM, [](int) { g_stop = true; });
  const auto simulate = [&](g1::Viewer* viewer) {
    try {
      run(o, viewer);
    } catch (const std::exception& e) {  // log and terminal are already restored by unwinding; DDS objects are static
      std::fprintf(stderr, "g1_sim: %s\n", e.what());
      g1::finish_process(1);
    }
  };
#ifdef G1_WITH_VIEWER
  if (o.viewer) {  // the window must live in the main thread; the physics thread ends the process
    g1::Viewer viewer;
    std::thread physics(simulate, &viewer);
    viewer.render_until_closed();
    g_stop = true;
    while (true) {  // until the physics thread ends the process; it must not wait for a window that is gone
      viewer.cancel_load();
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
#endif
  simulate(nullptr);
}
