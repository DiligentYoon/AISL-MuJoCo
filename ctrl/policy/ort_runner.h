// ONNX Runtime CPU policy runner: one float32 tensor [1, obs] -> [1, act] (IMPL.md §4.2; session setup after
// unitree_rl_lab OrtRunner, with concrete shapes instead of the symbolic batch dimension).
#pragma once
#include <onnxruntime_cxx_api.h>

#include <string>
#include <vector>

#include "common/config.h"

namespace g1 {

class OrtRunner {
 public:
  // Throws if the file cannot be loaded or its tensor names, types or dimensions differ from the configuration.
  explicit OrtRunner(const PolicySpec& spec);
  // Not thread-safe: called from the policy thread only. Throws on a size mismatch or an ORT error.
  void run(const std::vector<float>& obs, std::vector<float>& action);

 private:
  std::string input_, output_;
  int64_t obs_dim_, act_dim_;
  Ort::Env env_;
  Ort::Session session_{nullptr};
  Ort::MemoryInfo memory_;
};

}  // namespace g1
