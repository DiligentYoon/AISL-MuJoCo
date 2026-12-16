// Base orientation helpers (IMPL.md §4.3 "Orientation"). Quaternions are (w, x, y, z), world from body.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace g1 {

// R(q)^T * (0, 0, -1) with q normalized first. Precondition: |q| > 0 (admission guarantees 0.9..1.1).
inline std::array<double, 3> projected_gravity(const std::array<float, 4>& q) {
  double w = q[0], x = q[1], y = q[2], z = q[3];
  const double n = std::sqrt(w * w + x * x + y * y + z * z);
  w /= n, x /= n, y /= n, z /= n;
  return {-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))};
}

// Angle between the body z axis and the vertical, in [0, pi].
inline double tilt(const std::array<float, 4>& q) { return std::acos(std::clamp(-projected_gravity(q)[2], -1.0, 1.0)); }

}  // namespace g1
