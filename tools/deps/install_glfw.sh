#!/usr/bin/env bash
# DEP-009: GLFW 3.3.10 for the optional viewer, unpacked from the official Ubuntu 24.04 packages into the user prefix.
# No sudo, nothing is installed into the system, no package script runs (dpkg-deb -x only unpacks).
# The sha256 values are those of the signed Ubuntu package index (apt-cache show libglfw3 libglfw3-dev).
# Usage: tools/deps/install_glfw.sh [prefix]      (default ~/.local/g1-deps; needs network)
set -euo pipefail
P=${1:-$HOME/.local/g1-deps}
U=http://archive.ubuntu.com/ubuntu/pool/universe/g/glfw3
mkdir -p "$P/downloads" "$P/glfw-3.3.10"
while read -r sha name; do
  f="$P/downloads/$name"
  [ -f "$f" ] || curl -fsSL --retry 2 -o "$f" "$U/$name"
  echo "$sha  $f" | sha256sum -c --quiet - || { echo "hash mismatch: $name" >&2; exit 1; }
  dpkg-deb -x "$f" "$P/glfw-3.3.10"
  echo "verified and unpacked $name"
done <<'LIST'
40b75a7cf3c6afa6dcc9732f84dd4c044228e449a09bfcca169ab1631baaf096 libglfw3_3.3.10-1build1_amd64.deb
f443edfb2a591c81e13292eebf177c08b8a1cc98be5c877cb7e088ab6e6b6377 libglfw3-dev_3.3.10-1build1_amd64.deb
LIST
echo "installed into $P/glfw-3.3.10"
