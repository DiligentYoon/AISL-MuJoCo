"""DEP-002 acceptance tests (stdlib unittest): MJCF and robot config vs training URDF and the export
of the training environment (O2 E008: AISL-RL @ e0d07e1, mode-10 hip pitch).

Run: python3 -m unittest discover -s tests/python -v      (from the repo root)
MuJoCo compile checks are skipped (reported NOT RUN) when the `mujoco` module is not importable.
"""
import copy, hashlib, json, math, os, re, struct, sys, unittest
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "mjcf"))
sys.path.insert(0, os.path.join(ROOT, "tools", "config"))
import gen_mjcf, gen_config  # noqa: E402

URDF = os.path.join(ROOT, "assets/g1_23dof/urdf/G1_23dof.urdf")
SPEC = os.path.join(ROOT, "config/source/o2_E008_spec.json")
SPEC_E006 = os.path.join(ROOT, "config/source/o2_E006_spec.json")  # previous robot and policy, used by v0.1.0-sim2sim
MJCF = os.path.join(ROOT, "sim/model/g1_23dof.xml")
CONFIG = os.path.join(ROOT, "config/g1_23dof_p01.yaml")
# optional, for the owner of the training environment: its robot folder and the complete export
TRAIN_ASSETS = os.environ.get("G1_TRAINING_ASSETS", "")
FULL_SPEC = os.environ.get("G1_O2_SPEC", "")
REF_MJCF = os.path.join(ROOT, "refs/unitree_mujoco/unitree_robots/g1/g1_23dof.xml")
REF_RL_LAB = os.path.join(ROOT, "refs/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py")
UNUSED = [13, 14, 20, 21, 27, 28]


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _read(p):
    with open(p) as fh:
        return fh.read()


def nums(s):
    return [float(v) for v in s.split()]


def rot_rpy(r, p, y):
    """Independent check: URDF R = Rz(y) Ry(p) Rx(r) as a 3x3 matrix."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def rot_quat(w, x, y, z):
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def link_matrix(m, c, fi):
    """(mass, com, 3x3 inertia about the com) from MuJoCo fullinertia order."""
    ixx, iyy, izz, ixy, ixz, iyz = fi
    return m, c, [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]


def link_inertial(l, off):
    i, t = l.find("inertial"), l.find("inertial/inertia").attrib
    return link_matrix(float(i.find("mass").get("value")), [a + b for a, b in zip(nums(i.find("origin").get("xyz")), off)],
                       [float(t[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")])


def composite(ps):
    """Rigid composite through the inertia about the body origin (a different route than the generator)."""
    M = sum(p[0] for p in ps)
    C = [sum(p[0] * p[1][k] for p in ps) / M for k in range(3)]
    def steiner(m, c, a, k): return m * ((sum(v * v for v in c) if a == k else 0.0) - c[a] * c[k])
    Io = [[sum(I[a][k] + steiner(m, c, a, k) for m, c, I in ps) for k in range(3)] for a in range(3)]
    return M, C, [[Io[a][k] - steiner(M, C, a, k) for k in range(3)] for a in range(3)]


def flat(x):
    return [x[0], *x[1], *(v for row in x[2] for v in row)]


def compare_mjcf(mj, urdf, spec):
    """Return a list of mismatches between an MJCF tree and the URDF/spec (empty = parity)."""
    bad = []
    bodies = {b.get("name"): b for b in mj.iter("body")}
    links = {l.get("name"): l for l in urdf.findall("link")}
    names = spec["joints"]["articulation_names"]
    arm = dict(zip(names, spec["actuator"]["armature"]))
    eff = dict(zip(names, spec["actuator"]["effort_limit"]))
    # massive links behind a fixed joint belong to their parent body (training: merge_fixed_joints)
    merged = {}
    for j in urdf.findall("joint"):
        if j.find("child") is not None and j.get("type") == "fixed" and links[j.find("child").get("link")].find("inertial/mass") is not None:
            assert nums(j.find("origin").get("rpy", "0 0 0")) == [0.0, 0.0, 0.0]
            merged[j.find("child").get("link")] = (j.find("parent").get("link"), nums(j.find("origin").get("xyz")))
    # inertials and collision geoms of every body
    for ln, l in links.items():
        i = l.find("inertial")
        if i is None or i.find("mass") is None:
            if ln not in {s.get("name") for s in mj.iter("site")}:
                bad.append(f"massless frame {ln} has no site")
            continue
        if ln in merged:
            if ln in bodies:
                bad.append(f"merged link {ln} is a separate body")
            continue
        b = bodies.get(ln)
        if b is None:
            bad.append(f"no body {ln}"); continue
        group = [(l, [0.0, 0.0, 0.0])] + [(links[c], off) for c, (par, off) in merged.items() if par == ln]
        bi = b.find("inertial")
        want = composite([link_inertial(gl, off) for gl, off in group])
        got = None if bi is None else link_matrix(float(bi.get("mass")), nums(bi.get("pos")), nums(bi.get("fullinertia")))
        if got is None or max(abs(x - y) for x, y in zip(flat(got), flat(want))) > 1e-12:
            bad.append(f"inertial {ln}")
        # collision geoms: count and types
        ucol = [(c, off) for gl, off in group for c in gl.findall("collision")]
        mcol = [g for g in b.findall("geom") if g.get("class") == "collision"]
        if [c.find("geometry")[0].tag for c, _ in ucol] != [g.get("type") for g in mcol]:
            bad.append(f"collision types {ln}")
        else:
            for (c, off), g in zip(ucol, mcol):
                geo = c.find("geometry")[0]
                o = c.find("origin")
                cxyz = nums(o.get("xyz", "0 0 0")) if o is not None else [0.0, 0.0, 0.0]
                crpy = nums(o.get("rpy", "0 0 0")) if o is not None else [0.0, 0.0, 0.0]
                want = {"sphere": [float(geo.get("radius", 0))],
                        "cylinder": [float(geo.get("radius", 0)), float(geo.get("length", 0)) / 2]}.get(geo.tag)
                if want is not None and nums(g.get("size")) != want:
                    bad.append(f"collision size {ln}")
                if geo.tag == "mesh" and g.get("mesh") != os.path.splitext(os.path.basename(geo.get("filename")))[0]:
                    bad.append(f"collision mesh {ln}")
                gq = nums(g.get("quat")) if g.get("quat") else [1.0, 0.0, 0.0, 0.0]
                R, Q = rot_rpy(*crpy), rot_quat(*gq)
                if max(abs(a - b - o) for a, b, o in zip(nums(g.get("pos")), cxyz, off)) > 1e-12 or max(abs(R[a][k] - Q[a][k]) for a in range(3) for k in range(3)) > 1e-12:
                    bad.append(f"collision pose {ln}")
    # joints: placement, axis, range, armature, actuator
    motors = {m.get("joint"): m for m in mj.iter("motor")}
    parent_of = {}
    for pb in mj.iter("body"):
        for ch in list(pb.findall("body")) + list(pb.findall("site")):
            parent_of[ch.get("name")] = pb.get("name")
    for j in urdf.findall("joint"):
        if j.find("child") is None:
            continue
        cn = j.find("child").get("link")
        if cn in merged:
            continue
        o = j.find("origin"); xyz = nums(o.get("xyz")); rpy = nums(o.get("rpy", "0 0 0"))
        el = bodies.get(cn)
        if el is None:
            el = next((s for s in mj.iter("site") if s.get("name") == cn), None)
        if el is None:
            bad.append(f"no element for {cn}"); continue
        if nums(el.get("pos")) != xyz:
            bad.append(f"pos {cn}")
        if parent_of.get(cn) != j.find("parent").get("link"):
            bad.append(f"parent {cn}")
        q = nums(el.get("quat")) if el.get("quat") else [1.0, 0.0, 0.0, 0.0]
        R, Q = rot_rpy(*rpy), rot_quat(*q)
        if max(abs(R[a][c] - Q[a][c]) for a in range(3) for c in range(3)) > 1e-12:
            bad.append(f"orientation {cn}")
        if j.get("type") == "revolute":
            jn = j.get("name")
            mjj = el.find("joint")
            if mjj is None or mjj.get("name") != jn or mjj.get("type") != "hinge":
                bad.append(f"joint {jn} missing"); continue
            if nums(mjj.get("axis")) != nums(j.find("axis").get("xyz")):
                bad.append(f"axis {jn}")
            lim = j.find("limit")
            if nums(mjj.get("range")) != [float(lim.get("lower")), float(lim.get("upper"))]:
                bad.append(f"range {jn}")
            if float(mjj.get("armature")) != arm[jn]:
                bad.append(f"armature {jn}")
            m = motors.get(jn)
            if m is None or nums(m.get("ctrlrange")) != [-eff[jn], eff[jn]]:
                bad.append(f"motor {jn}")
    want_sensor_site = {"imu_quat": "imu_in_pelvis", "imu_gyro": "imu_in_pelvis", "imu_acc": "imu_in_pelvis",
                        "secondary_imu_quat": "imu_in_torso", "secondary_imu_gyro": "imu_in_torso",
                        "secondary_imu_acc": "imu_in_torso"}
    for sn in (mj.find("sensor") if mj.find("sensor") is not None else []):
        if sn.get("name") in want_sensor_site and (sn.get("site") or sn.get("objname")) != want_sensor_site[sn.get("name")]:
            bad.append(f"sensor site {sn.get('name')}")
    for n in names:
        for kind, suffix in (("jointpos", "_pos"), ("jointvel", "_vel"), ("jointactuatorfrc", "_tau")):
            if not any(x.tag == kind and x.get("joint") == n and x.get("name") == n + suffix for x in mj.iter(kind)):
                bad.append(f"sensor {kind} {n}")
    return bad


# Independent slot table (HG motor index per 23-DoF joint; IMPL §3.2, R2 g1_23dof.xml motor order)
SLOT_TABLE = {
    "left_hip_pitch_joint": 0, "left_hip_roll_joint": 1, "left_hip_yaw_joint": 2, "left_knee_joint": 3,
    "left_ankle_pitch_joint": 4, "left_ankle_roll_joint": 5, "right_hip_pitch_joint": 6, "right_hip_roll_joint": 7,
    "right_hip_yaw_joint": 8, "right_knee_joint": 9, "right_ankle_pitch_joint": 10, "right_ankle_roll_joint": 11,
    "waist_yaw_joint": 12, "left_shoulder_pitch_joint": 15, "left_shoulder_roll_joint": 16,
    "left_shoulder_yaw_joint": 17, "left_elbow_joint": 18, "left_wrist_roll_joint": 19,
    "right_shoulder_pitch_joint": 22, "right_shoulder_roll_joint": 23, "right_shoulder_yaw_joint": 24,
    "right_elbow_joint": 25, "right_wrist_roll_joint": 26,
}


def config_pairs(text):
    return [(n, int(k)) for n, k in re.findall(r"- \{name: ([a-z_]+_joint), slot: (\d+),", text)]


class TestDEP002(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.urdf = ET.parse(URDF).getroot()
        cls.spec = json.load(open(SPEC))
        cls.mj = ET.parse(MJCF).getroot()
        cls.names = cls.spec["joints"]["articulation_names"]

    # --- provenance
    def test_generated_files_up_to_date(self):
        robot, scene = gen_mjcf.render()
        self.assertEqual(_read(MJCF), robot)
        self.assertEqual(_read(os.path.join(ROOT, "sim/model/scene.xml")), scene)
        sc = ET.parse(os.path.join(ROOT, "sim/model/scene.xml")).getroot()
        self.assertEqual(sc.find("include").get("file"), "g1_23dof.xml")
        floor = [g for g in sc.iter("geom") if g.get("type") == "plane"]
        self.assertEqual(len(floor), 1)
        self.assertEqual(_read(CONFIG), gen_config.build(self.spec))

    def test_assets_match_sha256sums(self):
        base = os.path.join(ROOT, "assets/g1_23dof")
        for line in _read(os.path.join(base, "SHA256SUMS")).splitlines():
            h, p = line.split()
            self.assertEqual(sha(os.path.join(base, p)), h, p)

    def test_assets_identical_to_training_env(self):
        if not TRAIN_ASSETS:
            self.skipTest("G1_TRAINING_ASSETS not set")
        for p in ["urdf/G1_23dof.urdf"] + ["meshes/" + m for m in os.listdir(os.path.join(ROOT, "assets/g1_23dof/meshes"))]:
            self.assertEqual(sha(os.path.join(ROOT, "assets/g1_23dof", p)), sha(os.path.join(TRAIN_ASSETS, p)), p)

    def test_spec_identical_to_export(self):
        if not FULL_SPEC:
            self.skipTest("G1_O2_SPEC not set")
        with open(FULL_SPEC) as fh:
            full = json.load(fh)
        full["onnx"]["path"] = os.path.basename(full["onnx"]["path"])

        def part_of(a, b, at):  # the committed spec is an excerpt: every value in it equals the export
            if isinstance(a, dict):
                for k in a:
                    part_of(a[k], b[k], f"{at}/{k}")
            else:
                self.assertEqual(a, b, at)
        part_of(self.spec, full, "")

    # --- joint mapping
    def test_slot_map(self):
        slots = [gen_config.SDK_SLOTS.index(n) for n in self.names]
        self.assertEqual(len(set(slots)), 23)
        self.assertEqual(sorted(set(range(29)) - set(slots)), UNUSED)
        cfg_slots = [int(m) for m in re.findall(r"slot: (\d+)", _read(CONFIG))]
        self.assertEqual(cfg_slots, sorted(slots))
        self.assertIn("unused_slots: [13, 14, 20, 21, 27, 28]", _read(CONFIG))

    def test_slot_map_matches_official_sources(self):
        if not (os.path.exists(REF_MJCF) and os.path.exists(REF_RL_LAB)):
            self.skipTest("refs/ not present")
        r2 = [m.get("joint") for m in ET.parse(REF_MJCF).getroot().iter("motor")]
        self.assertEqual(r2, gen_config.SDK_SLOTS)
        with open(REF_RL_LAB) as fh:
            txt = fh.read()
        blk = txt[txt.index("UNITREE_G1_23DOF_CFG"):]
        blk = blk[blk.index("joint_sdk_names=["):]
        r3 = re.findall(r'"([a-z_]*)"', blk[:blk.index("]")])
        used = {n for n in r3 if n}
        self.assertEqual(r3, [n if n in used else "" for n in gen_config.SDK_SLOTS][:len(r3)])  # "" = unused slot
        self.assertEqual(used, set(self.names))

    def test_slot_pairing_per_joint(self):
        pairs = config_pairs(_read(CONFIG))
        self.assertEqual(len(pairs), 23)
        self.assertEqual(dict(pairs), SLOT_TABLE)
        self.assertEqual({n: gen_config.SDK_SLOTS.index(n) for n in self.names}, SLOT_TABLE)
        swapped = _read(CONFIG).replace("name: left_shoulder_pitch_joint,", "name: TMP,").replace(
            "name: right_shoulder_pitch_joint,", "name: left_shoulder_pitch_joint,").replace("name: TMP,", "name: right_shoulder_pitch_joint,")
        self.assertNotEqual(dict(config_pairs(swapped)), SLOT_TABLE)  # a name swap between rows is detected

    def test_three_orderings(self):
        """Policy order, MJCF actuator order and SDK slots are distinct orderings joined only by name."""
        j = self.spec["joints"]
        policy = j["arm_names"] + j["leg_names"]           # ONNX action index
        mj_act = [m.get("joint") for m in self.mj.iter("motor")]  # MJCF actuator index
        for n in self.names:
            self.assertIn(n, mj_act)
            self.assertEqual(self.mj.findall(".//motor")[mj_act.index(n)].get("name"), n)
        self.assertNotEqual(policy, mj_act)
        # same sequence as the SDK slots but different indices (6 slot gaps): never use one index for the other
        self.assertNotEqual([mj_act.index(n) for n in self.names], [SLOT_TABLE[n] for n in self.names])
        # example from IMPL: left shoulder pitch = policy 1, SDK 15, MJCF actuator 13
        self.assertEqual((policy.index("left_shoulder_pitch_joint"), SLOT_TABLE["left_shoulder_pitch_joint"],
                          mj_act.index("left_shoulder_pitch_joint")), (1, 15, 13))

    def test_policy_order(self):
        j = self.spec["joints"]
        self.assertEqual(len(j["arm_names"]), 11); self.assertEqual(len(j["leg_names"]), 12)
        self.assertEqual(sorted(j["arm_names"] + j["leg_names"]), sorted(self.names))
        self.assertEqual([self.names[i] for i in j["arm_ids"]], j["arm_names"])
        self.assertEqual([self.names[i] for i in j["leg_ids"]], j["leg_names"])
        cfg = _read(CONFIG)
        self.assertIn(f"arm: [{', '.join(j['arm_names'])}]", cfg)
        self.assertIn(f"leg: [{', '.join(j['leg_names'])}]", cfg)
        self.assertEqual(self.spec["policy_cfg"]["obs_flatten_order"], ["arm", "leg"])

    def test_every_joint_in_urdf_mjcf_config(self):
        urdf_j = {j.get("name") for j in self.urdf.findall("joint") if j.get("type") == "revolute"}
        mj_j = {j.get("name") for j in self.mj.iter("joint") if j.get("type") == "hinge"}
        cfg_j = set(re.findall(r"name: ([a-z_]+_joint)", _read(CONFIG)))
        self.assertEqual(urdf_j, set(self.names)); self.assertEqual(mj_j, set(self.names)); self.assertEqual(cfg_j, set(self.names))

    # --- MJCF parity
    def test_mjcf_matches_urdf_and_spec(self):
        self.assertEqual(compare_mjcf(self.mj, self.urdf, self.spec), [])

    def test_comparator_detects_defects(self):
        """Each seeded defect must be reported (the comparator is not vacuous)."""
        def mutated(fn):
            m = copy.deepcopy(self.mj); fn(m); return compare_mjcf(m, self.urdf, self.spec)
        def joint(m, n): return next(j for j in m.iter("joint") if j.get("name") == n)
        def body(m, n): return next(b for b in m.iter("body") if b.get("name") == n)
        cases = {
            "axis": lambda m: joint(m, "left_knee_joint").set("axis", "1 0 0"),
            "range": lambda m: joint(m, "left_ankle_pitch_joint").set("range", "-0.8 0.5"),
            "armature": lambda m: joint(m, "left_hip_pitch_joint").set("armature", "0.010177520103752613"),
            "mass": lambda m: body(m, "torso_link").find("inertial").set("mass", "6.0"),
            "pos": lambda m: body(m, "left_hip_roll_link").set("pos", "0 0.052 -0.03"),
            "quat sign": lambda m: body(m, "left_hip_roll_link").set("quat", "0.996177 0 0.087358 0"),
            "effort": lambda m: next(x for x in m.iter("motor") if x.get("joint") == "left_hip_pitch_joint").set("ctrlrange", "-88.0 88.0"),
            "foot radius": lambda m: [g for g in body(m, "left_ankle_roll_link").findall("geom") if g.get("type") == "sphere"][0].set("size", "0.01"),
            "imu parent": lambda m: (body(m, "pelvis").remove(next(x for x in body(m, "pelvis").findall("site") if x.get("name") == "imu_in_pelvis")),
                                     body(m, "torso_link").append(ET.Element("site", name="imu_in_pelvis", pos="0.04525 0.0 -0.08339"))),
            "gyro site": lambda m: next(x for x in m.iter("gyro") if x.get("name") == "imu_gyro").set("site", "imu_in_torso"),
            "torso without head": lambda m: (body(m, "torso_link").find("inertial").set("mass", "6.78"),
                                             body(m, "torso_link").find("inertial").set("pos", "0.000931 0.000346 0.15082")),
            "head collision offset": lambda m: next(g for g in body(m, "torso_link").findall("geom") if g.get("class") == "collision"
                                                    and g.get("mesh") == "head_link").set("pos", "0.0 0.0 0.0"),
            "collision": lambda m: body(m, "left_ankle_roll_link").remove(
                [g for g in body(m, "left_ankle_roll_link").findall("geom") if g.get("class") == "collision"][0]),
        }
        for name, fn in cases.items():
            self.assertNotEqual(mutated(fn), [], f"defect not detected: {name}")

    def test_mass_total(self):
        urdf_m = sum(float(l.find("inertial/mass").get("value")) for l in self.urdf.findall("link")
                     if l.find("inertial/mass") is not None)
        mj_m = sum(float(i.get("mass")) for i in self.mj.iter("inertial"))
        self.assertAlmostEqual(urdf_m, mj_m, places=12)

    def test_body_inertials_match_physx(self):
        """Every training (PhysX) body equals the MJCF body:
        mass, COM, and every inertia tensor component in the body frame (orientation included)."""
        b = self.spec["bodies"]
        bodies = {x.get("name"): x for x in self.mj.iter("body")}

        self.assertEqual(sorted(b["names"]), sorted(bodies))
        for i, n in enumerate(b["names"]):
            bi = bodies[n].find("inertial")
            M, C, I = link_matrix(float(bi.get("mass")), nums(bi.get("pos")), nums(bi.get("fullinertia")))
            self.assertAlmostEqual(M, b["default_mass"][i], delta=1e-6 * max(1.0, M), msg=n)
            for k in range(3):
                self.assertAlmostEqual(C[k], b["physx_com_pose"][i][k], delta=1e-6, msg=(n, "com"))
            Ip = b["default_inertia"][i]
            Ip = [Ip[0:3], Ip[3:6], Ip[6:9]]
            for a in range(3):
                for k in range(3):
                    self.assertAlmostEqual(I[a][k], Ip[a][k], delta=1e-7, msg=(n, "inertia", a, k))

    def test_timestep_keyframe_sensors(self):
        self.assertEqual(float(self.mj.find("option").get("timestep")), 0.002)
        self.assertEqual(self.spec["timing"]["physics_dt"], 0.002)
        hinge = [j.get("name") for j in self.mj.iter("joint") if j.get("type") == "hinge"]
        q = nums(self.mj.find("keyframe/key").get("qpos"))
        qdef = dict(zip(self.names, self.spec["actuator"]["default_joint_pos"]))
        self.assertEqual(q[:7], [0.0, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(q[7:], [qdef[n] for n in hinge])
        sensors = {s.get("name") for s in self.mj.find("sensor")}
        for n in ("imu_quat", "imu_gyro", "imu_acc"):
            self.assertIn(n, sensors)
        imu = next(s for s in self.mj.iter("site") if s.get("name") == "imu_in_pelvis")
        self.assertIsNone(imu.get("quat"))  # IMU frame aligned with pelvis (training root frame)

    def test_config_values_equal_spec(self):
        cfg = _read(CONFIG)
        a = self.spec["actuator"]
        for i, n in enumerate(self.names):
            line = next(l for l in cfg.splitlines() if f"name: {n}," in l)
            for key, val in (("q_default", a["default_joint_pos"][i]), ("kp", a["stiffness"][i]), ("kd", a["damping"][i]),
                             ("armature", a["armature"][i]), ("effort", a["effort_limit"][i]), ("vel", a["velocity_limit"][i])):
                self.assertIn(f"{key}: {repr(float(val))},", line, (n, key))

    def test_actuators_follow_the_motor_table(self):
        """Every joint, independent of the export: motor type -> armature, limits, and the gains of the training design
        (kp = armature * w^2, kd = 2 * 2 * armature * w, w = 2 pi 10 Hz), as float32. Hip pitch is mode 10 (7520-22)."""
        def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
        m5020, m14, m22 = 0.003609725, 0.010177520, 0.025101925
        motors = {"hip_pitch": (m22, 139, 20), "hip_roll": (m22, 139, 20), "hip_yaw": (m14, 88, 32), "knee": (m22, 139, 20),
                  "ankle_pitch": (2 * m5020, 35, 30), "ankle_roll": (2 * m5020, 35, 30), "waist_yaw": (m14, 88, 32),
                  "shoulder_pitch": (m5020, 25, 37), "shoulder_roll": (m5020, 25, 37), "shoulder_yaw": (m5020, 25, 37),
                  "elbow": (m5020, 25, 37), "wrist_roll": (m5020, 25, 37)}
        a, w = self.spec["actuator"], 2 * math.pi * 10
        urdf = {j.get("name"): j.find("limit") for j in self.urdf.findall("joint") if j.get("type") == "revolute"}
        for i, n in enumerate(self.names):
            arm, effort, vel = motors[re.sub(r"^(left|right)_|_joint$", "", n)]
            got = (a["armature"][i], a["stiffness"][i], a["damping"][i], a["effort_limit"][i], a["velocity_limit"][i])
            self.assertEqual(got, (f32(arm), f32(arm * w ** 2), f32(4 * arm * w), effort, vel), n)
            self.assertEqual((float(urdf[n].get("effort")), float(urdf[n].get("velocity"))), (effort, vel), n)
            for k, side in enumerate(("lower", "upper")):
                self.assertAlmostEqual(a["pos_limits"][i][k], float(urdf[n].get(side)), delta=1e-6, msg=n)

    def test_only_hip_pitch_changed_since_e006(self):
        """The policy interface, the bodies and the other 21 joints are those of the robot validated before."""
        with open(SPEC_E006) as fh:
            old = json.load(fh)
        new = copy.deepcopy(self.spec)
        for n in ("left_hip_pitch_joint", "right_hip_pitch_joint"):
            i = self.names.index(n)
            for k in ("stiffness", "damping", "armature", "effort_limit", "velocity_limit"):
                self.assertNotEqual(new["actuator"][k][i], old["actuator"][k][i], (n, k))
                new["actuator"][k][i] = old["actuator"][k][i]
        for k in ("path", "sha256", "checkpoint_sha256"):  # another policy with the same interface
            self.assertNotEqual(new["onnx"][k], old["onnx"][k], k)
            new["onnx"][k] = old["onnx"][k]
        self.assertEqual(new, old)

    # --- MuJoCo compile (needs the mujoco module; DEP-003)
    def test_mujoco_compile(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest("NOT RUN: mujoco not installed (DEP-003)")
        m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "sim/model/scene.xml"))
        self.assertEqual(m.nu, 23); self.assertEqual(m.njnt, 24); self.assertAlmostEqual(m.opt.timestep, 0.002)
        self.assertEqual(mujoco.__version__, "3.3.6")  # pinned (DEP-003)
        self.assertEqual(m.nbody, 1 + len(self.spec["bodies"]["names"]))  # world + 24, as in PhysX
        urdf_m = sum(float(l.find("inertial/mass").get("value")) for l in self.urdf.findall("link")
                     if l.find("inertial/mass") is not None)
        self.assertAlmostEqual(float(sum(m.body_mass)), urdf_m, places=9)

    def test_compiled_inertials_match_physx(self):
        """The *compiled* model (not only the XML) equals the PhysX bodies."""
        try:
            import mujoco
            import numpy as np
        except ImportError:
            self.skipTest("NOT RUN: mujoco not installed (DEP-003)")
        m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "sim/model/scene.xml"))
        b = self.spec["bodies"]
        for i, n in enumerate(b["names"]):
            k = m.body(n).id
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.body_iquat[k])
            R = R.reshape(3, 3)
            M, C, I = m.body_mass[k], m.body_ipos[k], R @ np.diag(m.body_inertia[k]) @ R.T
            self.assertAlmostEqual(M, b["default_mass"][i], delta=1e-5, msg=n)
            self.assertLess(np.abs(C - np.array(b["physx_com_pose"][i][:3])).max(), 1e-6, n)
            self.assertLess(np.abs(I - np.array(b["default_inertia"][i]).reshape(3, 3)).max(), 1e-7, n)


if __name__ == "__main__":
    unittest.main()
