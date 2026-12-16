// DEP-007: C++ ONNX Runtime 1.22.0 vs the actions recorded with Python ONNX Runtime 1.31.1 and torch (O2 E006).
#include <algorithm>
#include <chrono>
#include <fstream>

#include "check.h"
#include "common/config.h"
#include "ctrl/policy/ort_runner.h"
#include "ctrl/policy/sha256.h"
#include "o2_samples.h"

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
  // FIPS 180-4 vectors, including the 55/56 byte padding boundary
  CHECK(g1::sha256_bytes("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(g1::sha256_bytes("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(g1::sha256_bytes("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

  const auto cfg = g1::Config::load(G1_SOURCE_DIR "/config/g1_23dof_p01.yaml");
  need_file(cfg.policy.onnx);
  auto bad = cfg.policy;
  bad.sha256[0] = bad.sha256[0] == '0' ? '1' : '0';
  refused([&] { g1::OrtRunner r(bad); }, "sha256");
  bad = cfg.policy;
  bad.obs_leg += 1;
  refused([&] { g1::OrtRunner r(bad); }, "input shape");
  bad = cfg.policy;
  bad.act_leg -= 1;
  refused([&] { g1::OrtRunner r(bad); }, "output shape");
  bad = cfg.policy;
  bad.input = "obs";
  refused([&] { g1::OrtRunner r(bad); }, "input name");
  bad = cfg.policy;
  bad.onnx = "/nonexistent.onnx";
  refused([&] { g1::OrtRunner r(bad); }, "cannot read");

  need_file(G1_SOURCE_DIR "/tests/data/o2_samples.bin");
  const auto s = O2Samples::load(G1_SOURCE_DIR "/tests/data/o2_samples.bin");
  g1::OrtRunner run(cfg.policy);
  double d_onnx = 0, d_torch = 0, amax = 0;
  std::vector<float> a;
  std::vector<double> us;
  for (int k = 0; k < s.rows; ++k) {
    const float* o = s["obs"].row(k);
    const std::vector<float> obs(o, o + 546);
    const auto t0 = std::chrono::steady_clock::now();
    run.run(obs, a);
    us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    for (int i = 0; i < 23; ++i) {
      d_onnx = std::max(d_onnx, std::fabs(static_cast<double>(a[i]) - s["action_onnx"].row(k)[i]));
      d_torch = std::max(d_torch, std::fabs(static_cast<double>(a[i]) - s["action_torch"].row(k)[i]));
      amax = std::max(amax, std::fabs(static_cast<double>(a[i])));
    }
  }
  std::sort(us.begin(), us.end());
  std::printf("rows %d  max|C++ - Python ORT| %.3g  max|C++ - torch| %.3g  max|a| %.3f  run p50 %.1f us p99 %.1f us\n",
              s.rows, d_onnx, d_torch, amax, us[us.size() / 2], us[us.size() * 99 / 100]);
  CHECK(s.rows == 300);
  CHECK(amax > 1.0);  // the comparison is not against zeros
  CHECK(d_onnx <= 1e-5);
  CHECK(d_torch <= 1e-5);

  refused([&] { run.run(std::vector<float>(545), a); }, "size mismatch");
  return test_result("test_ort_runner");
}
