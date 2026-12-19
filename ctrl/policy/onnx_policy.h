// The trained policy: observation builder + ONNX actor (deterministic mean action, as in Play).
#pragma once
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "ctrl/policy/obs_builder.h"
#include "ctrl/policy/ort_runner.h"

namespace g1 {

class OnnxPolicy : public Policy {
 public:
  // Checks the ONNX file (names, types, dimensions) and runs it once, so that the first real step is not slower.
  explicit OnnxPolicy(const Config& cfg) : runner_(cfg.policy), obs_(cfg) {
    runner_.run(std::vector<float>(static_cast<size_t>(cfg.policy.obs_dim()), 0.f), raw_);
  }
  void reset() override { obs_.reset(); }
  std::array<float, kJoints> act(const RobotState& s, const VelocityCommand& c) override {
    runner_.run(obs_.step(s, c), raw_);
    std::array<float, kJoints> a{};
    if (raw_.size() != a.size()) throw std::runtime_error("policy: wrong action size");
    std::copy(raw_.begin(), raw_.end(), a.begin());
    obs_.set_action(a);
    return a;
  }

 private:
  OrtRunner runner_;
  ObsBuilder obs_;
  std::vector<float> raw_;
};

}  // namespace g1
