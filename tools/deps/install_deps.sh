#!/usr/bin/env bash
# DEP-003: install pinned third-party dependencies into a user prefix (no sudo).
# Every archive is checked against the sha256 below before it is unpacked; the SDK is checked by commit.
# Usage: tools/deps/install_deps.sh [prefix]      (default ~/.local/g1-deps; needs network)
set -euo pipefail
P=${1:-$HOME/.local/g1-deps}
SDK_COMMIT=b7fec6020eb93d4c059a6edf19905e12a75a8d3d
mkdir -p "$P"/{downloads,src,build}

fetch() { # name url sha256
  local f="$P/downloads/$1"
  [ -f "$f" ] || curl -fsSL --retry 2 -o "$f" "$2"
  echo "$3  $f" | sha256sum -c --quiet - || { echo "hash mismatch: $1" >&2; exit 1; }
  echo "verified $1"
}
fetch mujoco-3.3.6-linux-x86_64.tar.gz \
  https://github.com/google-deepmind/mujoco/releases/download/3.3.6/mujoco-3.3.6-linux-x86_64.tar.gz \
  049204172901afad251070385a6badf46d795ebe47403d093f8469557eeeab5a
fetch onnxruntime-linux-x64-1.22.0.tgz \
  https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz \
  8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3
fetch eigen-3.4.0.tar.gz \
  https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz \
  8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
fetch yaml-cpp-0.8.0.tar.gz \
  https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz \
  fbe74bbdcee21d656715688706da3c8becfd946d92cd44705cc6098bb23b3a16

[ -d "$P/mujoco-3.3.6" ] || tar -xzf "$P/downloads/mujoco-3.3.6-linux-x86_64.tar.gz" -C "$P" --no-same-owner
[ -d "$P/onnxruntime-linux-x64-1.22.0" ] || tar -xzf "$P/downloads/onnxruntime-linux-x64-1.22.0.tgz" -C "$P" --no-same-owner
[ -d "$P/src/eigen-3.4.0" ] || tar -xzf "$P/downloads/eigen-3.4.0.tar.gz" -C "$P/src" --no-same-owner
[ -d "$P/src/yaml-cpp-0.8.0" ] || tar -xzf "$P/downloads/yaml-cpp-0.8.0.tar.gz" -C "$P/src" --no-same-owner

# Eigen: header-only, copied (its CMake is not run)
mkdir -p "$P/eigen-3.4.0/include"
cp -r "$P/src/eigen-3.4.0/Eigen" "$P/src/eigen-3.4.0/COPYING.MPL2" "$P/eigen-3.4.0/include/"

# yaml-cpp: static library
cmake -S "$P/src/yaml-cpp-0.8.0" -B "$P/build/yaml-cpp" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P/yaml-cpp-0.8.0" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF -DYAML_BUILD_SHARED_LIBS=OFF >/dev/null
cmake --build "$P/build/yaml-cpp" -j 8 >/dev/null
cmake --install "$P/build/yaml-cpp" >/dev/null

# unitree_sdk2: prebuilt static library + CycloneDDS; its CMake install only copies files (examples off)
S="$P/src/unitree_sdk2"
[ -d "$S/.git" ] || git clone -q https://github.com/unitreerobotics/unitree_sdk2.git "$S"
git -C "$S" -c advice.detachedHead=false checkout -q "$SDK_COMMIT"
[ "$(git -C "$S" rev-parse HEAD)" = "$SDK_COMMIT" ] && [ -z "$(git -C "$S" status --porcelain)" ] || { echo "SDK checkout not clean at pin" >&2; exit 1; }
cmake -S "$S" -B "$P/build/unitree_sdk2" -DBUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX="$P/unitree_sdk2" >/dev/null
cmake --install "$P/build/unitree_sdk2" >/dev/null
echo "installed into $P"
