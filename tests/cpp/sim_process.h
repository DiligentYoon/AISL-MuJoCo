// Starts a program under `timeout -k 5`, captures stdout+stderr, stops it. Test code only.
#pragma once
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>
#include <vector>

class Process {
 public:
  Process(const std::string& exe, const std::vector<std::string>& args, int limit_s, int stdin_fd = -1) {
    int out[2], in[2];
    if (pipe(out) || pipe(in)) _exit(9);
    pid_ = fork();
    if (pid_ == 0) {
      dup2(out[1], 1), dup2(out[1], 2), dup2(stdin_fd >= 0 ? stdin_fd : in[0], 0);
      for (int fd : {out[0], out[1], in[0], in[1]}) close(fd);
      std::vector<std::string> a{"timeout", "--foreground", "-k", "5", std::to_string(limit_s), exe};
      a.insert(a.end(), args.begin(), args.end());
      std::vector<char*> v;
      for (auto& s : a) v.push_back(s.data());
      v.push_back(nullptr);
      execvp("timeout", v.data());
      _exit(127);
    }
    close(out[1]), close(in[0]);
    out_ = out[0], in_ = in[1];
  }
  ~Process() {
    if (pid_ > 0) stop();
    close(out_), close(in_);
  }
  void send(const std::string& s) { [[maybe_unused]] const auto n = write(in_, s.data(), s.size()); }
  void close_stdin() { close(in_), in_ = -1; }
  void close_output() { close(out_), out_ = -1; }  // the program gets EPIPE from now on
  void signal(int sig) { if (pid_ > 0) kill(pid_, sig); }
  // Reads output until `needle` appears (true) or the time is over (false).
  bool wait_for(const std::string& needle, int ms) {
    for (int t = 0; t <= ms; t += 10) {
      drain(10);
      if (text.find(needle) != std::string::npos) return true;
    }
    return false;
  }
  // Waits for the exit by itself; returns the exit code, or -1 when still running.
  int wait_exit(int ms) {
    for (int t = 0; t <= ms && pid_ > 0; t += 10) {
      drain(10);
      int st = 0;
      if (waitpid(pid_, &st, WNOHANG) == pid_) {
        pid_ = -1;
        drain(0);
        code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
      }
    }
    return pid_ > 0 ? -1 : code;
  }
  int stop() {
    signal(SIGTERM);  // `timeout` forwards it to the program
    return wait_exit(8000);
  }
  std::string text;
  int code = -1;

 private:
  void drain(int ms) {
    pollfd p{out_, POLLIN, 0};
    while (poll(&p, 1, ms) > 0 && (p.revents & (POLLIN | POLLHUP))) {
      char buf[4096];
      const auto n = read(out_, buf, sizeof buf);
      if (n <= 0) {
        if (ms) usleep(static_cast<useconds_t>(ms) * 1000);
        return;
      }
      text.append(buf, static_cast<size_t>(n));
      ms = 0;
    }
  }
  pid_t pid_ = -1;
  int out_ = -1, in_ = -1;
};
