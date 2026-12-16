// Copyright 2021 DeepMind Technologies Limited (MuJoCo simulate/main.cc, Apache-2.0, licenses/mujoco.LICENSE)
// Modified: reduced to a window on copies of the state, with the elastic-band keys; changes listed in THIRD_PARTY.md.
// Window set-up and key callback follow unitree_mujoco simulate/src/main.cc:625-700 @ 1eb6642e3f3f (BSD-3-Clause, based
// on MuJoCo's simulate/main.cc, Apache-2.0); see THIRD_PARTY.md.
#include "sim/viewer.h"

#include "glfw_adapter.h"
#include "simulate.h"

namespace g1 {
namespace {
KeyQueue g_keys;                       // GLFW callbacks carry no user pointer of ours
GLFWkeyfun g_simulate_keys = nullptr;  // all other keys keep their meaning in the MuJoCo UI

void on_key(GLFWwindow* w, int key, int scancode, int act, int mods) {
  char c = 0;
  if (key == GLFW_KEY_7 || key == GLFW_KEY_UP) c = '7';
  if (key == GLFW_KEY_8 || key == GLFW_KEY_DOWN) c = '8';
  if (key == GLFW_KEY_9) c = '9';
  if (!c) {
    if (g_simulate_keys) g_simulate_keys(w, key, scancode, act, mods);
  } else if (act == GLFW_PRESS) {
    g_keys.push(c);
  }
}
}  // namespace

Viewer::Viewer() {
  mjv_defaultCamera(&cam_);
  mjv_defaultOption(&opt_);
  mjv_defaultPerturb(&pert_);
  ui_ = std::make_unique<mujoco::Simulate>(std::make_unique<mujoco::GlfwAdapter>(), &cam_, &opt_, &pert_, /*is_passive=*/false);
  g_simulate_keys = glfwSetKeyCallback(glfwGetCurrentContext(), on_key);  // the adapter made its window current
  // `simulate` loads a model file dropped on its window and waits, inside the event callback, for the previous drop to be
  // consumed. Nothing consumes drops here, so a second one would freeze the window.
  glfwSetDropCallback(glfwGetCurrentContext(), nullptr);
}

Viewer::~Viewer() = default;

void Viewer::render_until_closed() { ui_->RenderLoop(); }

void Viewer::cancel_load() {
  const std::lock_guard<std::recursive_mutex> lock(ui_->mtx);
  ui_->loadrequest = 0;
  ui_->cond_loadrequest.notify_all();
}

void Viewer::load(const mjModel* m) {
  m_.reset(mj_copyModel(nullptr, m));
  d_.reset(mj_makeData(m_.get()));
  mj_resetDataKeyframe(m_.get(), d_.get(), 0);
  mj_forward(m_.get(), d_.get());
  ui_->Load(m_.get(), d_.get(), "g1_sim");  // returns when the render thread has taken them
  const std::lock_guard<std::recursive_mutex> lock(ui_->mtx);
  ui_->cam.type = mjCAMERA_TRACKING;
  ui_->cam.trackbodyid = mj_name2id(m, mjOBJ_BODY, "pelvis");
}

void Viewer::show(const mjData* d) {
  const auto now = std::chrono::steady_clock::now();
  if (now < next_) return;
  const std::unique_lock<std::recursive_mutex> lock(ui_->mtx, std::try_to_lock);
  if (!lock || ui_->exitrequest.load()) return;
  next_ = now + std::chrono::microseconds(16'667);
  mjv_copyData(d_.get(), m_.get(), d);
}

void Viewer::take_keys(KeyQueue& out) {
  for (char c : g_keys.take()) out.push(c);
}

}  // namespace g1
