cmake_minimum_required(VERSION 3.22)
project(g1_deployment CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Pinned dependencies, installed by tools/deps/install_deps.sh (DEP-003). Nothing is downloaded here.
set(G1_DEPS "$ENV{HOME}/.local/g1-deps" CACHE PATH "Prefix of tools/deps/install_deps.sh")
foreach(d mujoco-3.3.6 onnxruntime-linux-x64-1.22.0 eigen-3.4.0 yaml-cpp-0.8.0 unitree_sdk2)
  if(NOT EXISTS "${G1_DEPS}/${d}")
    message(FATAL_ERROR "missing ${G1_DEPS}/${d}: run tools/deps/install_deps.sh")
  endif()
endforeach()

find_package(Threads REQUIRED)
find_package(yaml-cpp 0.8.0 EXACT REQUIRED PATHS "${G1_DEPS}/yaml-cpp-0.8.0" NO_DEFAULT_PATH)
find_package(unitree_sdk2 2.0.0 EXACT REQUIRED PATHS "${G1_DEPS}/unitree_sdk2" NO_DEFAULT_PATH)

add_library(mujoco SHARED IMPORTED)
set_target_properties(mujoco PROPERTIES
  IMPORTED_LOCATION "${G1_DEPS}/mujoco-3.3.6/lib/libmujoco.so.3.3.6"
  INTERFACE_INCLUDE_DIRECTORIES "${G1_DEPS}/mujoco-3.3.6/include")
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
  IMPORTED_LOCATION "${G1_DEPS}/onnxruntime-linux-x64-1.22.0/lib/libonnxruntime.so.1.22.0"
  INTERFACE_INCLUDE_DIRECTORIES "${G1_DEPS}/onnxruntime-linux-x64-1.22.0/include")
add_library(eigen INTERFACE)
target_include_directories(eigen SYSTEM INTERFACE "${G1_DEPS}/eigen-3.4.0/include")

add_library(g1_warnings INTERFACE)
target_compile_options(g1_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)

add_library(g1_common STATIC common/config.cpp)
target_include_directories(g1_common PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(g1_common PRIVATE g1_warnings yaml-cpp::yaml-cpp)

add_library(g1_policy STATIC ctrl/policy/ort_runner.cpp ctrl/policy/obs_builder.cpp)
target_link_libraries(g1_policy PUBLIC g1_common onnxruntime PRIVATE g1_warnings)

add_library(g1_physics STATIC sim/physics.cpp)
target_link_libraries(g1_physics PUBLIC g1_common mujoco PRIVATE g1_warnings)

add_library(g1_io STATIC common/state_io.cpp)
target_link_libraries(g1_io PUBLIC g1_common unitree_sdk2 PRIVATE g1_warnings)

add_executable(g1_sim sim/main.cpp)
target_link_libraries(g1_sim PRIVATE g1_physics g1_io g1_warnings)

# Optional window (g1_sim --viewer): MuJoCo's own `simulate` UI from the release archive, as unitree_mujoco uses it.
option(G1_VIEWER "Build g1_sim with the MuJoCo viewer (needs tools/deps/install_glfw.sh)" OFF)
if(G1_VIEWER)
  set(GLFW_ROOT "${G1_DEPS}/glfw-3.3.10/usr")
  if(NOT EXISTS "${GLFW_ROOT}/include/GLFW/glfw3.h")
    message(FATAL_ERROR "missing ${GLFW_ROOT}: run tools/deps/install_glfw.sh, or configure with -DG1_VIEWER=OFF")
  endif()
  set(MJ_SIMULATE "${G1_DEPS}/mujoco-3.3.6/simulate")
  add_library(mj_simulate STATIC ${MJ_SIMULATE}/simulate.cc ${MJ_SIMULATE}/glfw_adapter.cc ${MJ_SIMULATE}/glfw_dispatch.cc
    ${MJ_SIMULATE}/platform_ui_adapter.cc third_party/lodepng/lodepng.cpp)
  target_include_directories(mj_simulate SYSTEM PUBLIC ${MJ_SIMULATE} third_party/lodepng "${GLFW_ROOT}/include")
  target_compile_definitions(mj_simulate PUBLIC GLFW_INCLUDE_NONE)
  target_link_libraries(mj_simulate PUBLIC mujoco "${GLFW_ROOT}/lib/x86_64-linux-gnu/libglfw.so.3" Threads::Threads)
  target_sources(g1_sim PRIVATE sim/viewer.cpp)
  target_compile_definitions(g1_sim PRIVATE G1_WITH_VIEWER)
  target_link_libraries(g1_sim PRIVATE mj_simulate)
endif()

# Video recording (g1_sim --record): offscreen rendering through the system's EGL; ffmpeg encodes at run time.
find_library(G1_EGL_LIBRARY NAMES EGL libEGL.so.1)
if(G1_EGL_LIBRARY)
  target_sources(g1_sim PRIVATE sim/recorder.cpp)
  target_compile_definitions(g1_sim PRIVATE G1_WITH_RECORDER)
  target_link_libraries(g1_sim PRIVATE ${G1_EGL_LIBRARY})
else()
  message(STATUS "libEGL not found: g1_sim is built without --record")
endif()

add_library(g1_ctrl_core STATIC ctrl/fsm.cpp ctrl/command.cpp ctrl/input.cpp ctrl/controller.cpp)
target_link_libraries(g1_ctrl_core PUBLIC g1_io PRIVATE g1_warnings)

add_executable(g1_ctrl ctrl/main.cpp)
target_link_libraries(g1_ctrl PRIVATE g1_ctrl_core g1_policy g1_warnings)

enable_testing()
add_compile_definitions(G1_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# every test is a plain executable with its own hard time limit
function(g1_test name timeout_s)
  cmake_parse_arguments(T "" "" "SRC;LIBS;ARGS" ${ARGN})
  add_executable(${name} ${T_SRC})
  target_link_libraries(${name} PRIVATE g1_warnings ${T_LIBS})
  add_test(NAME ${name} COMMAND timeout -k 5 ${timeout_s} $<TARGET_FILE:${name}> ${T_ARGS})
endfunction()

g1_test(test_versions 20 SRC tests/cpp/test_versions.cpp LIBS mujoco onnxruntime eigen yaml-cpp::yaml-cpp unitree_sdk2)

g1_test(test_config 20 SRC tests/cpp/test_config.cpp LIBS g1_common)
g1_test(test_ort_runner 60 SRC tests/cpp/test_ort_runner.cpp LIBS g1_policy)

g1_test(test_physics 60 SRC tests/cpp/test_physics.cpp LIBS g1_physics)

g1_test(test_policy 60 SRC tests/cpp/test_policy.cpp LIBS g1_ctrl_core g1_policy)
g1_test(test_fsm 20 SRC tests/cpp/test_fsm.cpp LIBS g1_ctrl_core)
set_target_properties(test_fsm PROPERTIES CXX_STANDARD 20)  # designated initializers
g1_test(test_state_io 20 SRC tests/cpp/test_state_io.cpp LIBS g1_io)
# real DDS on domain 1 / lo: one such test at a time
g1_test(test_sim_loopback 60 SRC tests/cpp/test_sim_loopback.cpp LIBS g1_io ARGS $<TARGET_FILE:g1_sim>)
# the video checks need ffmpeg with libx264, ffprobe to read the result back, and Mesa's EGL vendor for rendering on the
# CPU; without them test_sim_loopback runs without the video checks
find_program(G1_FFMPEG ffmpeg)
find_program(G1_FFPROBE ffprobe)
get_filename_component(G1_FFMPEG_NAME "${G1_FFMPEG}" NAME)
if(G1_FFMPEG_NAME STREQUAL "ffmpeg")  # g1_sim runs the program named ffmpeg on PATH
  execute_process(COMMAND ${G1_FFMPEG} -hide_banner -encoders OUTPUT_VARIABLE G1_FFMPEG_ENCODERS ERROR_QUIET)
endif()
set(G1_MESA_EGL_VENDOR /usr/share/glvnd/egl_vendor.d/50_mesa.json)
if(G1_EGL_LIBRARY AND G1_FFPROBE AND EXISTS ${G1_MESA_EGL_VENDOR}
   AND G1_FFMPEG_ENCODERS MATCHES "\n V[A-Z.]+ libx264 ")  # the encoder row, not libx264rgb
  target_compile_definitions(test_sim_loopback PRIVATE G1_TEST_VIDEO G1_FFMPEG="${G1_FFMPEG}" G1_FFPROBE="${G1_FFPROBE}"
                             G1_MESA_EGL_VENDOR="${G1_MESA_EGL_VENDOR}")
endif()
g1_test(test_ctrl_loopback 110 SRC tests/cpp/test_ctrl_loopback.cpp LIBS g1_ctrl_core ARGS $<TARGET_FILE:g1_sim>)
set(CTRL_LOG ${CMAKE_BINARY_DIR}/test_ctrl_cli_log.csv)
g1_test(test_ctrl_cli 90 SRC tests/cpp/test_ctrl_cli.cpp LIBS g1_common ARGS $<TARGET_FILE:g1_ctrl> $<TARGET_FILE:g1_sim> ${CTRL_LOG})
# These need the policy file: skipped without it, see docs/user-guide.md, section 2.
set_tests_properties(test_ort_runner test_policy test_ctrl_cli PROPERTIES SKIP_RETURN_CODE 77)
# Independent check of the log written by test_ctrl_cli. Needs numpy, PyYAML and onnxruntime for Python; without them
# the test is reported as "Skipped", never as passed.
set(G1_REPLAY_PYTHON python3 CACHE STRING "Python with numpy, PyYAML and onnxruntime, for tools/replay_log.py")
add_test(NAME test_replay_log COMMAND timeout -k 5 60 ${G1_REPLAY_PYTHON} -I -B ${CMAKE_SOURCE_DIR}/tools/replay_log.py ${CTRL_LOG})
set_tests_properties(test_replay_log PROPERTIES SKIP_RETURN_CODE 77 FIXTURES_REQUIRED ctrl_log)
set_tests_properties(test_ctrl_cli PROPERTIES FIXTURES_SETUP ctrl_log)
set_tests_properties(test_sim_loopback test_ctrl_loopback test_ctrl_cli PROPERTIES RESOURCE_LOCK dds_domain_1)

# The DEP-009 metrics on synthetic logs with known answers; also skipped without numpy and matplotlib.
add_test(NAME test_validation_metrics COMMAND timeout -k 5 120 ${G1_REPLAY_PYTHON} -I -B ${CMAKE_SOURCE_DIR}/tests/validation_metrics.py)
set_tests_properties(test_validation_metrics PROPERTIES SKIP_RETURN_CODE 77)

set(G1_TEST_PYTHON "${G1_DEPS}/venv/bin/python" CACHE FILEPATH "Python with mujoco==3.3.6 (tools/deps/requirements-test.txt)")
add_test(NAME test_dep002_python
  COMMAND timeout -k 5 120 ${G1_TEST_PYTHON} -I -B -m unittest discover -s tests/python -v
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
