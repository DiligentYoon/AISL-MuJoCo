// Optional MuJoCo window for g1_sim (-DG1_VIEWER=ON). Shows copies of model and state with MuJoCo's own `simulate` UI, as
// unitree_mujoco does, so nothing done in the window (pause, reset, dragging, options) can change the physics. The only
// input that reaches the simulation is the band keys 7/8/9 (and up/down, as in unitree_mujoco).
#pragma once
#include <mujoco/mujoco.h>

#include <chrono>
#include <memory>

#include "sim/band_keys.h"

namespace mujoco {
class Simulate;
}

namespace g1 {

class Viewer {
 public:
  Viewer();  // main thread; opens the window
  ~Viewer();
  Viewer(const Viewer&) = delete;

  void render_until_closed();  // main thread
  void cancel_load();          // main thread, after render_until_closed(): ends a load() that is still waiting

  // physics thread
  void load(const mjModel* m);
  void show(const mjData* d);  // at most 60 times per second; never waits for the window
  void take_keys(KeyQueue& out);

 private:
  struct ModelDeleter {
    void operator()(mjModel* m) const { mj_deleteModel(m); }
  };
  struct DataDeleter {
    void operator()(mjData* d) const { mj_deleteData(d); }
  };
  mjvCamera cam_;
  mjvOption opt_;
  mjvPerturb pert_;
  std::unique_ptr<mjModel, ModelDeleter> m_;
  std::unique_ptr<mjData, DataDeleter> d_;
  std::unique_ptr<mujoco::Simulate> ui_;
  std::chrono::steady_clock::time_point next_{};
};

}  // namespace g1
