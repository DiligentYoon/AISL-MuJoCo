// g1_ctrl command line: refusals (all before any network is opened), the simulated procedure with keys on stdin, the
// terminal handling, and a log of the real policy for test_replay_log.
#include <pty.h>
#include <termios.h>

#include <cerrno>
#include <string>

#include "check.h"
#include "common/config.h"
#include "sim_process.h"

int main(int, char** argv) {
  const std::string ctrl = argv[1], sim = argv[2];
  using Args = std::vector<std::string>;
  const std::vector<std::pair<Args, std::string>> refused{
      {{"--mode", "sim"}, "unknown option --mode"},
      {{"--network", "eth0"}, "unknown option --network"},
      {{"--entry", "rl"}, "unknown option --entry"},
      {{"--domain", "0"}, "unknown option --domain"},
      {{"--command-schedule", "", "--command", "0,0,0"}, "empty value"},
      {{"--log"}, "missing value"},
      {{"--command", "0,0,0", "--command-schedule", "x"}, "exclusive"},
  };
  for (const auto& [args, why] : refused) {
    Process p(ctrl, args, 5);
    CHECK(p.wait_exit(5000) == 2);
    const bool named = p.text.find(why) != std::string::npos;
    if (!named) std::printf("wanted '%s', got: %s\n", why.c_str(), p.text.c_str());
    CHECK(named);
    CHECK(p.text.find("g1_ctrl: simulation, domain") == std::string::npos);  // ended before the network was opened
  }
  CHECK(unlink(argv[3]) == 0 || errno == ENOENT);  // no log of an earlier run for test_replay_log

  for (const std::vector<std::string>& args : std::vector<std::vector<std::string>>{
           {"--init", "training", "--init-state", "x"}, {"--init-state"}, {"--viewer", "--nonsense"}}) {
    Process p(sim, args, 5);
    CHECK(p.wait_exit(5000) == 2);
  }
  {
    Process p(sim, {"--init-state", "/nonexistent"}, 5);
    CHECK(p.wait_exit(5000) == 1 && p.text.find("cannot read") != std::string::npos);
  }

  need_file(g1::Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml").policy.onnx);
  {
    Process p(ctrl, {"--command", "9,0,0"}, 5);
    CHECK(p.wait_exit(5000) == 1 && p.text.find("training range") != std::string::npos);
  }

  Process s(sim, {"--band", "on"}, 60);
  CHECK(s.wait_for("domain 1", 5000));
  s.send("8");
  CHECK(s.wait_for("band attached, length 0.1 m", 1000));
  s.send("9");
  CHECK(s.wait_for("band released", 1000));
  s.send("9");
  Process c(ctrl, {}, 30);
  CHECK(c.wait_for("start checks passed, FixStand: moving to the default pose [t ", 8000));
  c.send("\x1b[A");  // an arrow key must not block the reader or mean anything
  c.send("a ");       // no arm key, no stop key
  c.send("w");
  CHECK(c.wait_for("command vx 0.10", 1000));
  c.send("r");
  CHECK(c.wait_for("FixStand -> RL: user", 1000));
  c.signal(SIGINT);  // like Ctrl-C: damping for 2 s, then exit
  CHECK(c.wait_for("RL -> Passive: exit", 1000));
  CHECK(c.wait_exit(1000) == -1);
  CHECK(c.wait_exit(5000) == 0);
  CHECK(c.text.find("exit sequence complete") != std::string::npos && c.text.find("refused") == std::string::npos);

  {  // terminal: unbuffered without echo while running, restored at exit, also after the reader of stdout has gone
    int master = -1, slave = -1;
    CHECK(openpty(&master, &slave, nullptr, nullptr, nullptr) == 0);
    termios before{}, during{}, after{};
    tcgetattr(slave, &before);
    Process t(ctrl, {}, 30, slave);
    CHECK(t.wait_for("start checks passed", 8000));
    tcgetattr(slave, &during);
    CHECK((before.c_lflag & ICANON) && (before.c_lflag & ECHO) && !(during.c_lflag & (ICANON | ECHO)));
    CHECK(write(master, "r", 1) == 1);
    CHECK(t.wait_for("FixStand -> RL", 1000));
    t.close_output();
    CHECK(write(master, "fw", 2) == 2);
    CHECK(t.wait_exit(500) == -1);  // printing into the closed pipe does not end the controller
    CHECK(write(master, "q", 1) == 1);
    CHECK(t.wait_exit(5000) == 0);
    tcgetattr(slave, &after);
    CHECK(after.c_lflag == before.c_lflag && after.c_cc[VMIN] == before.c_cc[VMIN]);
    close(master), close(slave);
  }
  {  // stdin closed: the controller keeps publishing and still ends on a signal
    Process e(ctrl, {}, 30);
    CHECK(e.wait_for("start checks passed", 8000));
    e.close_stdin();
    CHECK(e.wait_exit(500) == -1);
    CHECK(e.stop() == 0 && e.text.find("exit sequence complete") != std::string::npos);
  }
  CHECK(s.stop() == 0);
  std::printf("%s%s", c.text.c_str(), s.text.c_str());

  {  // DEP-008: the real policy over the real message path; the log is checked by an independent implementation.
     // Balance or tracking quality is not judged here (DEP-009).
     // (ctest test_replay_log reads the log). The command changes during the run, with stops (masked gait phase)
    // at the start and in between.
    const std::string log = argv[3], schedule = log + ".schedule";
    CHECK(access(log.c_str(), F_OK) != 0);
    FILE* f = std::fopen(schedule.c_str(), "w");
    CHECK(f != nullptr);
    std::fputs("0,0,0,0\n0.3,0.2,0,0\n0.5,0.5,0,0.2\n0.9,0,0,0\n1.1,0.8,0,-0.3\n", f);
    std::fclose(f);
    Process held(sim, {"--init", "training", "--hold-until-cmd"}, 30);
    CHECK(held.wait_for("held until", 5000));
    Process r(ctrl, {"--command-schedule", schedule, "--log", log}, 25);
    CHECK(r.wait_for("start checks passed", 8000));
    r.send("r");  // physics starts with the first FixStand command; RL a few milliseconds later
    CHECK(r.wait_for("FixStand -> RL", 1000));
    CHECK(!r.wait_for("RL -> Passive", 2500));
    r.send("q");
    CHECK(r.wait_exit(5000) == 0 && r.text.find("RL -> Passive: exit") != std::string::npos);
    held.stop();
    CHECK(access(log.c_str(), R_OK) == 0);
  }
  return test_result("test_ctrl_cli");
}
