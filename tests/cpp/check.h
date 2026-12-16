// Minimal test helper: CHECK records a failure and continues; TEST_MAIN_RESULT() is the exit code.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

inline int g_failures = 0;
inline int g_checks = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_failures;                                                            \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
    }                                                                          \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
  do {                                                                         \
    ++g_checks;                                                                \
    const double va = static_cast<double>(a), vb = static_cast<double>(b);     \
    if (!(std::fabs(va - vb) <= (tol))) {                                      \
      ++g_failures;                                                            \
      std::printf("FAIL %s:%d: |%s - %s| = |%.9g - %.9g| > %g\n", __FILE__,    \
                  __LINE__, #a, #b, va, vb, static_cast<double>(tol));         \
    }                                                                          \
  } while (0)

// The policy and the recorded samples are not in the repository. Without them ctest reports "Skipped", never "Passed".
inline void need_file(const std::string& path) {
  if (std::filesystem::exists(path)) return;  // an unreadable file is a failure of the test, not a reason to skip
  std::printf("NOT RUN: %s is missing (README section 4)\n", path.c_str());
  std::exit(g_failures ? 1 : 77);
}

inline int test_result(const char* name) {
  std::printf("%s: %d checks, %d failures\n", name, g_checks, g_failures);
  return (g_failures == 0 && g_checks > 0) ? 0 : 1;
}
