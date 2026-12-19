// g1_ctrl: G1 controller for the simulator, DDS domain 1 on lo (compiled in). Exit codes: 0 finished as requested,
// 1 start refused or error, 2 bad command line, 3 another LowCmd publisher appeared.
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

#include "common/sim_network.h"
#include "ctrl/controller.h"
#include "ctrl/policy/onnx_policy.h"

namespace {
std::atomic<bool> g_exit{false};  // set by signal handlers, on whichever thread they run
static_assert(std::atomic<bool>::is_always_lock_free);

const char* kUsage =
    "g1_ctrl [--command VX,VY,WZ | --command-schedule FILE] [--config FILE] [--log FILE]\n"
    "  simulation only: DDS domain 1 on lo (fixed); start checks for 2 s, then FixStand\n"
    "  --log        policy ticks as CSV, written at exit\n";

struct Options {
  std::string config = G1_SOURCE_DIR "/config/g1_23dof_p01.yaml", log, command, schedule;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto value = [&] {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      const std::string v = argv[++i];
      if (v.empty()) throw std::runtime_error("empty value for " + a);
      return v;
    };
    if (a == "--config") o.config = value();
    else if (a == "--log") o.log = value();
    else if (a == "--command") o.command = value();
    else if (a == "--command-schedule") o.schedule = value();
    else throw std::runtime_error("unknown option " + a);
  }
  if (!o.command.empty() && !o.schedule.empty()) throw std::runtime_error("--command and --command-schedule are exclusive");
  return o;
}

void write_log(const std::string& path, const g1::Config& cfg, const std::deque<g1::PolicyRecord>& rows) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.precision(9);
  f << "t,epoch,vx,vy,wz,tick,qw,qx,qy,qz,gx,gy,gz";
  for (const char* p : {"q_", "dq_", "target_"})
    for (const auto& j : cfg.joints) f << ',' << p << j.name;
  for (int i = 0; i < g1::kJoints; ++i) f << ",action_" << i;
  f << ",mono_s,state_age_ms,step_ms\n";
  for (const auto& r : rows) {
    f << r.t << ',' << r.epoch << ',' << r.command.vx << ',' << r.command.vy << ',' << r.command.wz << ',' << r.state.tick;
    for (float v : r.state.quat_wxyz) f << ',' << v;
    for (float v : r.state.gyro) f << ',' << v;
    for (const auto& j : cfg.joints) f << ',' << r.state.q[j.slot];
    for (const auto& j : cfg.joints) f << ',' << r.state.dq[j.slot];
    for (float v : r.q_target) f << ',' << v;
    for (float v : r.action) f << ',' << v;
    f << ',' << std::to_string(r.mono_s) << ',' << r.state_age_ms << ',' << r.step_ms << '\n';
  }
}

int run(const Options& o) {
  const g1::Config cfg = g1::Config::load(o.config);
  g1::ControllerOptions opt;
  opt.record = !o.log.empty();
  opt.policy = std::make_shared<g1::OnnxPolicy>(cfg);  // names and dimensions are checked, and it runs once, before anything starts
  if (o.schedule.empty()) opt.command = std::make_shared<g1::FixedCommand>(cfg.policy, o.command.empty() ? "0,0,0" : o.command);
  else opt.command = std::make_shared<g1::ScheduleCommand>(cfg.policy, o.schedule);

  g1::init_sim_network();
  std::printf("g1_ctrl: simulation, domain %d, interface %s; start checks for 2 s, then FixStand\n%s\n", g1::kSimDomain,
              g1::kSimInterface, g1::kKeyHelp);
  std::fflush(stdout);

  auto& ctrl = *new g1::Controller(cfg, opt);  // never destroyed, see controller.h
  ctrl.start();
  g1::TerminalInput keys(ctrl.requests(), *opt.command);
  bool had_state = false;
  const auto print = [&] {
    for (const auto& e : ctrl.take_events()) std::printf("g1_ctrl: %s\n", e.c_str());
    if (const auto m = keys.take_message(); !m.empty()) std::printf("g1_ctrl: %s\n", m.c_str());
    if (!had_state && ctrl.states().latest()) had_state = true, std::printf("g1_ctrl: receiving LowState\n");
    std::fflush(stdout);
  };
  while (!ctrl.finished()) {
    if (g_exit.exchange(false)) ctrl.requests().exit();
    print();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  const bool joined = ctrl.join();
  keys.stop();
  print();
  if (!joined) {
    std::printf("g1_ctrl: the policy did not return; no timing report, no log\n");
    return 1;
  }
  std::printf("%s", ctrl.timing_report().c_str());
  if (!o.log.empty()) write_log(o.log, cfg, ctrl.records());
  if (ctrl.failed()) return 1;
  return ctrl.lost_authority() ? 3 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  Options o;
  try {
    o = parse(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "g1_ctrl: %s\n%s", e.what(), kUsage);
    return 2;
  }
  for (int s : {SIGINT, SIGTERM, SIGHUP}) std::signal(s, [](int) { g_exit = true; });  // request the exit sequence
  std::signal(SIGPIPE, SIG_IGN);  // a closed output pipe must not end the controller without its exit sequence
  int code = 1;
  try {
    code = run(o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "g1_ctrl: %s\n", e.what());
  }
  g1::finish_process(code);
}
