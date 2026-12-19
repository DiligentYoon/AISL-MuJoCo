// Video of g1_sim (--record FILE): offscreen MuJoCo rendering through EGL, no window, encoded to H.264 MP4 by ffmpeg.
// During the run the physics thread only keeps the joint positions of each frame (30 per simulated second, memory for
// 10 minutes reserved up front); the frames are rendered and encoded after the run, so that no frame is lost and the
// physics loop does no rendering.
#pragma once
#include <mujoco/mujoco.h>

#include <memory>
#include <string>
#include <vector>

namespace g1 {

class Recorder {
 public:
  static constexpr int kWidth = 1280, kHeight = 720, kFps = 30;

  // Makes the offscreen OpenGL context current on the calling thread and checks that ffmpeg can be found; throws if
  // either fails. finish() must run on the same thread.
  Recorder(const mjModel* m, const std::string& file);
  ~Recorder();  // renders nothing: a run that failed leaves no video
  Recorder(const Recorder&) = delete;

  void offer(const mjData* d);  // keeps the state if a frame is due at d->time
  // Starts ffmpeg, renders and encodes the kept frames, prints a summary; false if the video failed. Only the first
  // call does the work.
  bool finish();

 private:
  struct ModelDeleter {
    void operator()(mjModel* m) const { mj_deleteModel(m); }
  };
  struct DataDeleter {
    void operator()(mjData* d) const { mj_deleteData(d); }
  };
  struct Gl;  // EGL display and context

  int start_ffmpeg(int* pipe_out, std::string* error) const;  // the pid, or -1 with *error set

  std::string file_, ffmpeg_;  // the video, the ffmpeg executable
  std::unique_ptr<mjModel, ModelDeleter> m_;
  std::unique_ptr<mjData, DataDeleter> d_;
  std::unique_ptr<Gl> gl_;
  std::vector<double> qpos_;  // nq values per frame
  size_t frames_ = 0;
  bool ok_ = true, finished_ = false;
};

}  // namespace g1
