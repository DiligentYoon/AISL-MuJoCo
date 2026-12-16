# G1 23-DoF assets
- `meshes/`: byte-identical to github.com/unitreerobotics/unitree_ros @ `42af079` (`robots/g1_description/meshes/`), BSD-3-Clause, `licenses/unitree_ros.LICENSE`.
- `urdf/G1_23dof.urdf`: the robot model of the training environment, github.com/DiligentYoon/AISL-RL @ `e0d07e1` (`src/lib/assets/robots/G1/urdf/`), byte-identical (the file is the same as at `19f6cf2`). It is Unitree's `g1_23dof_mode_10.urdf` (same folder of unitree_ros) with collision geometry added to the pelvis.
- Hashes: `SHA256SUMS`.
- `config/source/o2_E008_spec.json` is an excerpt of the export of the training environment: joint order, actuators, body properties, policy interface. It is the source of the actuator and policy values in `config/g1_23dof_p01.yaml` and `sim/model/`. Exported with AISL-RL @ `e0d07e1`.
- `config/source/o2_E006_spec.json`: the same for AISL-RL @ `19f6cf2`, the robot and the policy of `v0.1.0-sim2sim`; kept for comparison, not used by the generators. The two differ only in the hip-pitch actuators and in the policy hashes.
