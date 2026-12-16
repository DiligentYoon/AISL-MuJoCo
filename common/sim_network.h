// The simulator's DDS network. Compiled constants: no option, file or environment variable changes them (IMPL.md §4.8).
#pragma once
#include <cstdlib>
#include <unitree/robot/channel/channel_factory.hpp>

namespace g1 {
inline constexpr int kSimDomain = 1;
inline constexpr const char* kSimInterface = "lo";

inline void init_sim_network() {
  unsetenv("CYCLONEDDS_URI");  // CycloneDDS would otherwise read extra configuration from it
  unitree::robot::ChannelFactory::Instance()->Init(kSimDomain, kSimInterface);
}
}  // namespace g1
