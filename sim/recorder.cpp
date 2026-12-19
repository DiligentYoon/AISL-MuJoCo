#include "sim/recorder.h"

#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// The few EGL 1.5 functions and constants used here, as the EGL specification defines them (the EGL headers are not
// needed; the program links the system's libEGL.so.1).
extern "C" {
using EGLDisplay = void*;
using EGLConfig = void*;
using EGLContext = void*;
using EGLSurface = void*;
using EGLint = int32_t;
using EGLBoolean = unsigned;
EGLDisplay eglGetPlatformDisplay(unsigned platform, void* native_display, const intptr_t* attributes);
EGLBoolean eglInitialize(EGLDisplay, EGLint* major, EGLint* minor);
EGLBoolean eglChooseConfig(EGLDisplay, const EGLint* attributes, EGLConfig* configs, EGLint size, EGLint* count);
EGLBoolean eglBindAPI(unsigned api);
EGLContext eglCreateContext(EGLDisplay, EGLConfig, EGLContext share, const EGLint* attributes);
EGLBoolean eglMakeCurrent(EGLDisplay, EGLSurface draw, EGLSurface read, EGLContext);
EGLBoolean eglDestroyContext(EGLDisplay, EGLContext);
EGLBoolean eglTerminate(EGLDisplay);
EGLint eglGetError();
}

namespace g1 {
namespace {
constexpr EGLint kEglNone = 0x3038, kEglSurfaceType = 0x3033, kEglPbufferBit = 0x0001, kEglRedSize = 0x3024,
                 kEglGreenSize = 0x3023, kEglBlueSize = 0x3022, kEglAlphaSize = 0x3021, kEglDepthSize = 0x3025,
                 kEglRenderableType = 0x3040, kEglOpenGlBit = 0x0008;
constexpr unsigned kEglOpenGlApi = 0x30A2;
constexpr unsigned kEglPlatformSurfaceless = 0x31DD;  // EGL_PLATFORM_SURFACELESS_MESA: no window system needed
constexpr int kReservedMinutes = 10;                   // poses kept without reallocating during the run

std::string egl_error(const char* what) {
  char buf[80];
  std::snprintf(buf, sizeof buf, "--record: %s failed (EGL error 0x%x)", what, static_cast<unsigned>(eglGetError()));
  return buf;
}

std::string find_on_path(const std::string& program) {  // the first executable file of that name, "" if none
  const char* path = std::getenv("PATH");
  for (std::string rest = path ? path : ""; !rest.empty();) {
    const auto colon = rest.find(':');
    const std::string dir = rest.substr(0, colon);
    const std::string file = dir + "/" + program;
    struct stat st {};
    if (!dir.empty() && stat(file.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(file.c_str(), X_OK) == 0) return file;
    rest = colon == std::string::npos ? "" : rest.substr(colon + 1);
  }
  return "";
}
}  // namespace

struct Recorder::Gl {
  EGLDisplay display = nullptr;
  EGLContext context = nullptr;
  ~Gl() {
    if (!display) return;
    eglMakeCurrent(display, nullptr, nullptr, nullptr);
    if (context) eglDestroyContext(display, context);
    eglTerminate(display);
  }
};

Recorder::Recorder(const mjModel* m, const std::string& file)
    : file_(file), m_(mj_copyModel(nullptr, m)), d_(mj_makeData(m_.get())), gl_(std::make_unique<Gl>()) {
  m_->vis.global.offwidth = kWidth;
  m_->vis.global.offheight = kHeight;
  if (mj_name2id(m_.get(), mjOBJ_BODY, "pelvis") < 0) throw std::runtime_error("--record: the model has no body 'pelvis'");

  ffmpeg_ = find_on_path("ffmpeg");
  if (ffmpeg_.empty()) throw std::runtime_error("--record: ffmpeg not found");
  gl_->display = eglGetPlatformDisplay(kEglPlatformSurfaceless, nullptr, nullptr);
  EGLint major = 0, minor = 0;
  if (!gl_->display || !eglInitialize(gl_->display, &major, &minor)) throw std::runtime_error(egl_error("eglInitialize"));
  const EGLint config_attributes[] = {kEglSurfaceType, kEglPbufferBit, kEglRedSize, 8, kEglGreenSize, 8, kEglBlueSize, 8,
                                      kEglAlphaSize, 8, kEglDepthSize, 24, kEglRenderableType, kEglOpenGlBit, kEglNone};
  EGLConfig config = nullptr;
  EGLint count = 0;
  if (!eglChooseConfig(gl_->display, config_attributes, &config, 1, &count) || count < 1)
    throw std::runtime_error(egl_error("eglChooseConfig"));
  eglBindAPI(kEglOpenGlApi);
  // a context without a surface: MuJoCo renders into its own offscreen framebuffer
  gl_->context = eglCreateContext(gl_->display, config, nullptr, nullptr);
  if (!gl_->context || !eglMakeCurrent(gl_->display, nullptr, nullptr, gl_->context))
    throw std::runtime_error(egl_error("EGL context"));

  qpos_.reserve(static_cast<size_t>(kReservedMinutes) * 60 * kFps * m_->nq);
}

Recorder::~Recorder() = default;

void Recorder::offer(const mjData* d) {
  if (finished_ || d->time + 1e-9 < static_cast<double>(frames_) / kFps) return;  // frame k is due at k / kFps
  qpos_.insert(qpos_.end(), d->qpos, d->qpos + m_->nq);
  ++frames_;
}

// ffmpeg starts only now, after the run. It dies with g1_sim, whatever ends g1_sim (parent-death signal), and sees
// only the pipe as stdin and /dev/null as stdout besides stderr (both pipe ends are close-on-exec, so that the writer
// never stays open in ffmpeg). Between fork and exec the child makes only async-signal-safe calls.
int Recorder::start_ffmpeg(int* pipe_out, std::string* error) const {
  const std::string size = std::to_string(kWidth) + "x" + std::to_string(kHeight), fps = std::to_string(kFps);
  std::vector<std::string> args = {"ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", size, "-r", fps, "-i", "-", "-vf", "vflip", "-c:v", "libx264",
                                   "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", file_};
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  int fds[2];
  if (pipe2(fds, O_CLOEXEC) != 0) {
    *error = std::string("pipe: ") + std::strerror(errno);
    return -1;
  }
  const pid_t parent = getpid();
  const pid_t pid = fork();
  if (pid == 0) {
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) _exit(127);
    if (fds[0] == STDIN_FILENO ? fcntl(STDIN_FILENO, F_SETFD, 0) != 0 : dup2(fds[0], STDIN_FILENO) < 0) _exit(127);
    const int null = open("/dev/null", O_WRONLY);
    if (null < 0 || (null != STDOUT_FILENO && dup2(null, STDOUT_FILENO) < 0)) _exit(127);
    if (close_range(STDERR_FILENO + 1, ~0U, 0) != 0) _exit(127);
    execv(ffmpeg_.c_str(), argv.data());
    _exit(127);
  }
  close(fds[0]);
  if (pid < 0) {
    close(fds[1]);
    *error = std::string("cannot start ffmpeg: ") + std::strerror(errno);
    return -1;
  }
  *pipe_out = fds[1];
  return pid;
}

bool Recorder::finish() {
  if (finished_) return ok_;
  finished_ = true;
  std::printf("g1_sim: rendering %zu video frames\n", frames_);
  std::fflush(stdout);
  mjvScene scene;
  mjrContext gl;
  mjvOption opt;
  mjvCamera cam;
  mjv_defaultScene(&scene);
  mjr_defaultContext(&gl);
  mjv_defaultOption(&opt);
  mjv_defaultCamera(&cam);
  mjv_makeScene(m_.get(), &scene, 2000);
  mjr_makeContext(m_.get(), &gl, mjFONTSCALE_100);
  mjr_setBuffer(mjFB_OFFSCREEN, &gl);
  // a camera that follows the pelvis at a fixed height, from the front left
  const int pelvis = mj_name2id(m_.get(), mjOBJ_BODY, "pelvis");
  cam.type = mjCAMERA_FREE;
  cam.distance = 3.0;
  cam.azimuth = 150;
  cam.elevation = -12;
  const mjrRect viewport{0, 0, kWidth, kHeight};
  std::vector<unsigned char> rgb(static_cast<size_t>(kWidth) * kHeight * 3);
  std::string error;
  int to_ffmpeg = -1;
  const int ffmpeg = start_ffmpeg(&to_ffmpeg, &error);
  std::signal(SIGPIPE, SIG_IGN);  // an ffmpeg that ended early shows up as a failed write
  for (size_t k = 0; k < frames_ && error.empty(); ++k) {
    mju_copy(d_->qpos, qpos_.data() + k * static_cast<size_t>(m_->nq), m_->nq);
    mj_forward(m_.get(), d_.get());
    cam.lookat[0] = d_->xpos[3 * pelvis];
    cam.lookat[1] = d_->xpos[3 * pelvis + 1];
    cam.lookat[2] = 0.7;
    mjv_updateScene(m_.get(), d_.get(), &opt, nullptr, &cam, mjCAT_ALL, &scene);
    for (int i = 0; i < scene.nlight; ++i) {  // the model's lights go along, so that the shadows stay with the robot
      if (scene.lights[i].headlight) continue;  // already placed at the camera
      scene.lights[i].pos[0] += static_cast<float>(cam.lookat[0]);
      scene.lights[i].pos[1] += static_cast<float>(cam.lookat[1]);
    }
    mjr_render(viewport, &scene, &gl);
    mjr_readPixels(rgb.data(), nullptr, viewport, &gl);
    for (size_t done = 0; done < rgb.size();) {
      const ssize_t n = write(to_ffmpeg, rgb.data() + done, rgb.size() - done);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        error = std::string("writing to ffmpeg: ") + std::strerror(errno);
        break;
      }
      done += static_cast<size_t>(n);
    }
  }
  mjr_freeContext(&gl);
  mjv_freeScene(&scene);
  if (ffmpeg > 0) {
    close(to_ffmpeg);
    int status = 0;
    pid_t waited;
    while ((waited = waitpid(ffmpeg, &status, 0)) < 0 && errno == EINTR) {
    }
    const bool encoded = waited == ffmpeg && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (error.empty() && !encoded) error = "ffmpeg reported an error";
  }
  if (error.empty())
    std::printf("g1_sim: video %s: %zu frames, %.1f s at %d fps\n", file_.c_str(), frames_, static_cast<double>(frames_) / kFps, kFps);
  else
    std::printf("g1_sim: video %s failed: %s\n", file_.c_str(), error.c_str());
  std::fflush(stdout);
  ok_ = error.empty();
  return ok_;
}

}  // namespace g1
