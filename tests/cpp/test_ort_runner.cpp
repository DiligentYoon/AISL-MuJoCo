// ONNX Runtime runner: the contract of the file (tensor names, float32, [batch, 546] -> [batch, 23]) and a real run.
#include <algorithm>
#include <chrono>
#include <cmath>

#include "check.h"
#include "common/config.h"
#include "ctrl/policy/ort_runner.h"

namespace {
template <class F>
void refused(F&& f, const std::string& needle) {
  try {
    f();
    std::printf("not refused: %s\n", needle.c_str());
    ++g_failures;
  } catch (const std::exception& e) {
    const bool named = std::string(e.what()).find(needle) != std::string::npos;
    if (!named) std::printf("wrong reason: '%s' (wanted '%s')\n", e.what(), needle.c_str());
    CHECK(named);
  }
}
}  // namespace

int main() {
  const auto cfg = g1::Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");
  need_file(cfg.policy.onnx);
  auto bad = cfg.policy;
  bad.obs_leg += 1;
  refused([&] { g1::OrtRunner r(bad); }, "input shape");
  bad = cfg.policy;
  bad.act_leg -= 1;
  refused([&] { g1::OrtRunner r(bad); }, "output shape");
  bad = cfg.policy;
  bad.input = "obs";
  refused([&] { g1::OrtRunner r(bad); }, "input name");
  bad = cfg.policy;
  bad.output = "act";
  refused([&] { g1::OrtRunner r(bad); }, "output name");
  bad = cfg.policy;
  bad.onnx = "/nonexistent.onnx";
  refused([&] { g1::OrtRunner r(bad); }, "nonexistent.onnx");

  g1::OrtRunner run(cfg.policy);
  std::vector<float> a;
  std::vector<double> us;
  double amax = 0;
  for (int k = 0; k < 300; ++k) {
    std::vector<float> obs(546);
    for (size_t i = 0; i < obs.size(); ++i) obs[i] = 0.3f * std::sin(0.01f * static_cast<float>(k * 546 + static_cast<int>(i)));
    const auto t0 = std::chrono::steady_clock::now();
    run.run(obs, a);
    us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    CHECK(a.size() == 23);
    for (float v : a) amax = std::isfinite(v) ? std::max(amax, std::fabs(static_cast<double>(v))) : INFINITY;
  }
  std::sort(us.begin(), us.end());
  std::printf("300 runs: max |a| %.3f, run p50 %.1f us p99 %.1f us\n", amax, us[us.size() / 2], us[us.size() * 99 / 100]);
  CHECK(amax > 0.01 && std::isfinite(amax));
  refused([&] { run.run(std::vector<float>(545), a); }, "size mismatch");
  return test_result("test_ort_runner");
}
