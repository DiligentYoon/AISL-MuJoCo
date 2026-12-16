// DEP-003: the pinned libraries link, load and report the pinned versions.
#include <mujoco/mujoco.h>
#include <onnxruntime_cxx_api.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Core>
#include <string>
#include <type_traits>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>

#include "check.h"

int main() {
  const std::string ort = OrtGetApiBase()->GetVersionString();
  const std::string eigen = std::to_string(EIGEN_WORLD_VERSION) + "." + std::to_string(EIGEN_MAJOR_VERSION) + "." +
                            std::to_string(EIGEN_MINOR_VERSION);
  std::printf("mujoco %s\nonnxruntime %s\neigen %s\nyaml-cpp 0.8.0 (find_package EXACT)\n", mj_versionString(),
              ort.c_str(), eigen.c_str());
  CHECK(mj_version() == 336 && mjVERSION_HEADER == 336);
  CHECK(ort == "1.22.0");
  CHECK(eigen == "3.4.0");
  CHECK(YAML::Load("{a: 4}")["a"].as<int>() == 4);

  // SDK: message layout used by the CRC, and the static library links (no DDS participant is created here).
  unitree_hg::msg::dds_::LowCmd_ cmd;
  unitree_hg::msg::dds_::LowState_ state;
  CHECK(cmd.motor_cmd().size() == 35 && state.motor_state().size() == 35);
  auto init = static_cast<void (unitree::robot::ChannelFactory::*)(int32_t, const std::string&)>(
      &unitree::robot::ChannelFactory::Init);
  CHECK(init != nullptr);
  return test_result("test_versions");
}
