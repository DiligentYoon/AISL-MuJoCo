// Velocity command sources (IMPL.md §4.6, D1). Commands outside the training ranges are refused.
#pragma once
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/config.h"
#include "ctrl/policy/policy.h"

namespace g1 {

class CommandSource {
 public:
  virtual ~CommandSource() = default;
  virtual VelocityCommand at(double t) = 0;                   // t: seconds since RL entry
  virtual bool nudge(double /*dvx*/, double /*dwz*/) { return false; }  // terminal keys; false = not supported
};

// Fixed command "vx,vy,wz", adjustable from the terminal within the training ranges.
class FixedCommand : public CommandSource {
 public:
  FixedCommand(const PolicySpec& p, const std::string& text);
  VelocityCommand at(double) override;
  bool nudge(double dvx, double dwz) override;

 private:
  std::mutex mutex_;
  double vx_, vy_, wz_;
  std::array<double, 2> vx_range_, wz_range_;
};

// CSV lines "t,vx,vy,wz" with increasing t, starting at t = 0; each value holds until the next line.
class ScheduleCommand : public CommandSource {
 public:
  ScheduleCommand(const PolicySpec& p, const std::string& path);
  VelocityCommand at(double t) override;

 private:
  struct Row {
    double t;
    VelocityCommand c;
  };
  std::vector<Row> rows_;
};

}  // namespace g1
