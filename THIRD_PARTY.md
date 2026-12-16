# Third-party code and data in this repository
| File here | Source (repository @ commit, path) | License | Local changes |
|---|---|---|---|
| `sim/elastic_band.h` | github.com/unitreerobotics/unitree_mujoco @ `1eb6642e3f3f`, `simulate/src/main.cc:53-85` | BSD-3-Clause, © Unitree Robotics | plain arrays; zero force at distance < 1e-9; off by default |
| `sim/physics.cpp` (PD law, field mapping) | same, `simulate/src/unitree_sdk2_bridge.h:168-225` | BSD-3-Clause, © Unitree Robotics | runs inside the physics thread on one state; torque clamp; mode 0 = zero torque |
| `sim/band_keys.h` (key meaning), `sim/viewer.cpp` (window set-up, key callback) | same, `simulate/src/main.cc:589-700` (based on MuJoCo `simulate/main.cc`) | BSD-3-Clause, © Unitree Robotics; Apache-2.0, © DeepMind | shows copies only; no model loading, no reset key; other keys passed on to the MuJoCo UI |
| `third_party/lodepng/` | same, `simulate/src/lodepng/` (LodePNG 20250506) | zlib, © Lode Vandevenne | none (byte-identical); used by the viewer only |
| `assets/g1_23dof/meshes/` | github.com/unitreerobotics/unitree_ros @ `42af079`, `robots/g1_description/meshes/` | BSD-3-Clause, © Unitree Robotics | none (byte-identical) |
| `assets/g1_23dof/urdf/G1_23dof.urdf` | same, `robots/g1_description/g1_23dof_mode_10.urdf`, by way of github.com/DiligentYoon/AISL-RL @ `19f6cf2` | BSD-3-Clause, © Unitree Robotics | collision geometry added to the pelvis; line endings |
| `sim/model/g1_23dof.xml` | generated from that URDF by `tools/mjcf/gen_mjcf.py`; structure as unitree_mujoco `unitree_robots/g1/g1_23dof.xml` | BSD-3-Clause, © Unitree Robotics | see the header of the generator |
| `sim/model/scene.xml` | floor and lighting of unitree_mujoco @ `1eb6642e3f3f`, `unitree_robots/g1/scene_23dof.xml` | BSD-3-Clause, © Unitree Robotics | written by `tools/mjcf/gen_mjcf.py`; includes our robot model |

License texts: `licenses/`, and `third_party/lodepng/LICENSE`. Compiled from the MuJoCo 3.3.6 release archive for the viewer, not copied: `simulate/*.cc` (Apache-2.0). Linked, not copied: see `tools/deps/install_deps.sh`.
