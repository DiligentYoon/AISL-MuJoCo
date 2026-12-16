"""Writes config/validation/dep009_init.csv: the perturbed initial states of DEP-009 phase A, one row per seed.
Ranges: "phase_a"."perturbation" of config/validation/dep009_protocol.json. The base height puts the lowest foot sphere
2 mm above the floor. Usage: ~/.local/g1-deps/venv/bin/python -I tools/validation/make_init_states.py"""
import json, os
import mujoco, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
proto = json.load(open(ROOT + "/config/validation/dep009_protocol.json"))["phase_a"]
p = proto["perturbation"]
m = mujoco.MjModel.from_xml_path(ROOT + "/sim/model/scene.xml")
d = mujoco.MjData(m)
feet = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
assert len(feet) == 8
names = ["x", "y", "z", "qw", "qx", "qy", "qz"] + [m.joint(j).name for j in range(1, m.njnt)]
with open(ROOT + "/config/validation/dep009_init.csv", "w") as f:
    f.write(",".join(["seed"] + names + ["v_" + n for n in ["x", "y", "z", "wx", "wy", "wz"] + names[7:]]) + "\n")
    for seed in range(proto["repeats"]):
        rng = np.random.default_rng(p["first_seed"] + seed)
        u = lambda r, n: rng.uniform(-r, r, n)
        q = m.key_qpos[0].copy()
        v = np.zeros(m.nv)
        q[7:] = q[7:] * rng.uniform(*p["joint_scale"], 23) + u(p["joint_offset_rad"], 23)
        roll, pitch = u(p["roll_pitch_rad"], 2)
        yaw = u(p["yaw_rad"], 1)[0]
        cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (np.cos, np.sin))
        q[3:7] = [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
        q[3:7] /= np.linalg.norm(q[3:7])
        v[0:2], v[3:6] = u(p["base_velocity_mps"], 2), u(p["base_angular_velocity_radps"], 3)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        q[2] += 0.002 - min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in feet)
        f.write(",".join([str(seed)] + [repr(float(x)) for x in (*q, *v)]) + "\n")
