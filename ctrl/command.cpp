#include "ctrl/command.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace g1 {
namespace {
std::vector<double> numbers(const std::string& line, size_t n) {
  std::vector<double> v;
  std::stringstream ss(line);
  for (std::string f; std::getline(ss, f, ',');) {
    size_t used = 0;
    double x = 0;
    try {
      x = std::stod(f, &used);
    } catch (const std::exception&) {
      used = 0;
    }
    if (used == 0 || f.find_first_not_of(" \r", used) != std::string::npos || !std::isfinite(x))
      throw std::runtime_error("command: bad number in '" + line + "'");
    v.push_back(x);
  }
  if (v.size() != n) throw std::runtime_error("command: expected " + std::to_string(n) + " values in '" + line + "'");
  return v;
}
void check(double v, const std::array<double, 2>& r, const char* what) {
  if (v < r[0] || v > r[1])
    throw std::runtime_error(std::string("command: ") + what + " outside the training range [" + std::to_string(r[0]) + ", " +
                             std::to_string(r[1]) + "]");
}
}  // namespace

FixedCommand::FixedCommand(const PolicySpec& p, const std::string& text) : vx_range_(p.vx), wz_range_(p.wz) {
  const auto v = numbers(text, 3);
  check(v[0], p.vx, "vx"), check(v[1], p.vy, "vy"), check(v[2], p.wz, "wz");
  vx_ = v[0], vy_ = v[1], wz_ = v[2];
}

VelocityCommand FixedCommand::at(double) {
  const std::lock_guard<std::mutex> lock(mutex_);
  return {static_cast<float>(vx_), static_cast<float>(vy_), static_cast<float>(wz_)};
}

bool FixedCommand::nudge(double dvx, double dwz) {
  const std::lock_guard<std::mutex> lock(mutex_);
  // Steps of 0.1 do not add up exactly in binary: back at zero, the remainder (e.g. 2.8e-17) is dropped, so that a stop
  // reaches the policy as exactly 0 (its gait phase is masked only then).
  const auto exact_zero = [](double v) { return std::fabs(v) < 1e-9 ? 0.0 : v; };
  vx_ = exact_zero(std::clamp(vx_ + dvx, vx_range_[0], vx_range_[1]));
  wz_ = exact_zero(std::clamp(wz_ + dwz, wz_range_[0], wz_range_[1]));
  return true;
}

ScheduleCommand::ScheduleCommand(const PolicySpec& p, const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("command: cannot open " + path);
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    const auto v = numbers(line, 4);
    check(v[1], p.vx, "vx"), check(v[2], p.vy, "vy"), check(v[3], p.wz, "wz");
    if (rows_.empty() ? v[0] != 0 : v[0] <= rows_.back().t) throw std::runtime_error("command: times must start at 0 and increase");
    rows_.push_back({v[0], {static_cast<float>(v[1]), static_cast<float>(v[2]), static_cast<float>(v[3])}});
  }
  if (rows_.empty()) throw std::runtime_error("command: empty schedule " + path);
}

VelocityCommand ScheduleCommand::at(double t) {
  const auto it = std::upper_bound(rows_.begin(), rows_.end(), t + 1e-9, [](double x, const Row& r) { return x < r.t; });
  return it == rows_.begin() ? rows_.front().c : std::prev(it)->c;
}

}  // namespace g1
