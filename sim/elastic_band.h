// Virtual spring-damper holding the robot, adapted from unitree_mujoco simulate/src/main.cc:53-85 @ 1eb6642e3f3f
// (BSD-3-Clause, Unitree Robotics; see THIRD_PARTY.md). Law, anchor, stiffness and damping unchanged.
// Local changes: plain arrays; zero force when the distance is < 1e-9 (no division by zero).
#pragma once
#include <array>
#include <cmath>

namespace g1 {

struct ElasticBand {
  double stiffness = 200, damping = 100;
  std::array<double, 3> point{0, 0, 3};
  double length = 0.0;
  bool enabled = false;

  // x, v: world position and linear velocity of the floating base.
  std::array<double, 3> force(const std::array<double, 3>& x, const std::array<double, 3>& v) const {
    const std::array<double, 3> d{point[0] - x[0], point[1] - x[1], point[2] - x[2]};
    const double dist = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (!enabled || dist < 1e-9) return {0, 0, 0};
    const std::array<double, 3> u{d[0] / dist, d[1] / dist, d[2] / dist};
    const double along = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
    const double f = stiffness * (dist - length) - damping * along;
    return {f * u[0], f * u[1], f * u[2]};
  }
};

}  // namespace g1
