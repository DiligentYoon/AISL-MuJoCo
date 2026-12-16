"""DEP-002: generate the G1 23-DoF MJCF from the training URDF and the O2 E008 spec (stdlib only).

Source of truth:
  - kinematics, inertials, collision/visual geometry, joint axes and position limits: the training URDF
    (assets/g1_23dof/urdf/G1_23dof.urdf, identical to AISL-RL @ e0d07e1);
  - armature and effort limits: config/source/o2_E008_spec.json (training actuators; hip pitch as in mode 10).
Structure follows unitree_mujoco `unitree_robots/g1/g1_23dof.xml` (motor actuators, visual geoms with
contype 0, joint/IMU sensors). No PhysX-vs-MuJoCo compensation (O3): no passive joint damping or
friction (the training URDF and drive gains have none), MuJoCo default contact parameters.

Fixed URDF joints: links with mass (head_link, logo_link) are merged into their parent body here: geoms are
moved by the joint offset and the inertial is the parallel-axis sum, as the training converter does
(merge_fixed_joints=True; equal to the exported PhysX torso). Not left to MuJoCo: 3.3.6 `fusestatic` yields a
wrong torso COM/inertia (0.7 mm, 1.2e-3 kg m^2 off), and welded child bodies change the contact weights.
Massless frames (imu_in_pelvis, imu_in_torso, d435_link, mid360_link) become sites.

Usage: python3 tools/mjcf/gen_mjcf.py [--check]   (--check: exit 1 if the committed files differ)
"""
import json, math, os, sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URDF = os.path.join(ROOT, "assets/g1_23dof/urdf/G1_23dof.urdf")
SPEC = os.path.join(ROOT, "config/source/o2_E008_spec.json")
OUT_ROBOT = os.path.join(ROOT, "sim/model/g1_23dof.xml")
OUT_SCENE = os.path.join(ROOT, "sim/model/scene.xml")
PHYSICS_DT = 0.002


def f(x):
    return repr(float(x))


def vec(s):
    return [float(v) for v in s.split()]


def rpy_to_quat(r, p, y):
    """URDF rpy (fixed-axis X, then Y, then Z) -> MuJoCo quaternion (w x y z) = qz * qy * qx."""
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return [cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr]


def origin(el):
    o = el.find("origin")
    xyz = vec(o.get("xyz", "0 0 0")) if o is not None else [0.0, 0.0, 0.0]
    rpy = vec(o.get("rpy", "0 0 0")) if o is not None else [0.0, 0.0, 0.0]
    return xyz, rpy


def pose_attrs(xyz, rpy):
    a = {"pos": " ".join(f(v) for v in xyz)}
    if any(abs(v) > 0 for v in rpy):
        a["quat"] = " ".join(f(v) for v in rpy_to_quat(*rpy))
    return a


def add3(a, b):
    return [x + y for x, y in zip(a, b)]


def is_frame(link):
    """Massless link without geometry (sensor frame)."""
    return link.find("inertial/mass") is None and not link.findall("visual") and not link.findall("collision")


def merge_inertials(parts):
    """Parallel-axis sum of [(mass, com, fullinertia[ixx iyy izz ixy ixz iyz about com])]; a single part is returned as is."""
    if len(parts) == 1:
        return parts[0]
    mass = sum(p[0] for p in parts)
    com = [sum(p[0] * p[1][k] for p in parts) / mass for k in range(3)]
    full = [0.0] * 6
    for m, c, fi in parts:
        x, y, z = (c[k] - com[k] for k in range(3))
        shift = (y * y + z * z, x * x + z * z, x * x + y * y, -x * y, -x * z, -y * z)
        full = [a + b + m * d for a, b, d in zip(full, fi, shift)]
    return mass, com, full


def load():
    urdf = ET.parse(URDF).getroot()
    with open(SPEC) as fh:
        spec = json.load(fh)
    return urdf, spec


def build(urdf, spec):
    links = {l.get("name"): l for l in urdf.findall("link")}
    joints = [j for j in urdf.findall("joint") if j.find("parent") is not None]
    children = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)
    names = spec["joints"]["articulation_names"]
    act = spec["actuator"]
    armature = dict(zip(names, act["armature"]))
    effort = dict(zip(names, act["effort_limit"]))

    mj = ET.Element("mujoco", model="g1_23dof_p01")
    ET.SubElement(mj, "compiler", angle="radian", meshdir="../../assets/g1_23dof", autolimits="true",
                  inertiafromgeom="false", fusestatic="false", discardvisual="false")
    ET.SubElement(mj, "option", timestep=f(PHYSICS_DT))
    default = ET.SubElement(mj, "default")
    dcls = ET.SubElement(default, "default", **{"class": "g1"})
    ET.SubElement(dcls, "joint", damping="0", frictionloss="0")
    vis = ET.SubElement(dcls, "default", **{"class": "visual"})
    ET.SubElement(vis, "geom", contype="0", conaffinity="0", group="1", density="0")
    col = ET.SubElement(dcls, "default", **{"class": "collision"})
    ET.SubElement(col, "geom", group="3")

    asset = ET.SubElement(mj, "asset")
    meshes = sorted({g.find("geometry/mesh").get("filename")
                     for l in links.values() for g in l.findall("visual") + l.findall("collision")
                     if g.find("geometry/mesh") is not None})
    mesh_name = {}
    for fn in meshes:
        n = os.path.splitext(os.path.basename(fn))[0]
        mesh_name[fn] = n
        ET.SubElement(asset, "mesh", name=n, file=fn)

    world = ET.SubElement(mj, "worldbody")

    def add_geoms(body, link, offset):
        for v in link.findall("visual"):
            xyz, rpy = origin(v)
            xyz = add3(xyz, offset)
            m = v.find("geometry/mesh")
            if m is not None:
                ET.SubElement(body, "geom", **{"class": "visual", "type": "mesh", "mesh": mesh_name[m.get("filename")]},
                              **pose_attrs(xyz, rpy))
        for c in link.findall("collision"):
            xyz, rpy = origin(c)
            xyz = add3(xyz, offset)
            g = c.find("geometry")[0]
            a = {"class": "collision", **pose_attrs(xyz, rpy)}
            if g.tag == "mesh":
                a.update(type="mesh", mesh=mesh_name[g.get("filename")])
            elif g.tag == "sphere":
                a.update(type="sphere", size=f(g.get("radius")))
            elif g.tag == "cylinder":
                a.update(type="cylinder", size=f"{f(g.get('radius'))} {f(float(g.get('length')) / 2)}")
            elif g.tag == "box":
                a.update(type="box", size=" ".join(f(float(v) / 2) for v in g.get("size").split()))
            else:
                raise ValueError(f"unsupported collision geometry {g.tag} in {link.get('name')}")
            ET.SubElement(body, "geom", **a)

    def inertial_of(link, offset):
        i = link.find("inertial")
        xyz, rpy = origin(i)
        assert not any(rpy), f"inertial rpy unsupported: {link.get('name')}"
        t = i.find("inertia").attrib
        return (float(i.find("mass").get("value")), add3(xyz, offset),
                [float(t[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")])

    def rigid_group(link_name, offset=(0.0, 0.0, 0.0)):
        """(link, offset) of a link and of every massive link fixed to it."""
        out = [(links[link_name], list(offset))]
        for cj in children.get(link_name, []):
            child = cj.find("child").get("link")
            if cj.get("type") == "fixed" and not is_frame(links[child]):
                xyz, rpy = origin(cj)
                assert not any(rpy), f"rotated fixed joint unsupported: {child}"
                assert not children.get(child), f"children of a merged link unsupported: {child}"
                out += rigid_group(child, add3(offset, xyz))
        return out

    def add_body(parent_el, link_name, joint):
        if joint is None:
            body = ET.SubElement(parent_el, "body", name=link_name, pos="0 0 0.78", childclass="g1")
            ET.SubElement(body, "freejoint", name="floating_base_joint")
        else:
            xyz, rpy = origin(joint)
            body = ET.SubElement(parent_el, "body", name=link_name, **pose_attrs(xyz, rpy))
            if joint.get("type") == "revolute":
                lim = joint.find("limit")
                jn = joint.get("name")
                ET.SubElement(body, "joint", name=jn, type="hinge", axis=joint.find("axis").get("xyz"),
                              range=f"{f(lim.get('lower'))} {f(lim.get('upper'))}", armature=f(armature[jn]))
            else:
                raise ValueError(f"unsupported joint type {joint.get('type')}")
        group = rigid_group(link_name)
        mass, com, full = merge_inertials([inertial_of(l, off) for l, off in group])
        ET.SubElement(body, "inertial", pos=" ".join(f(v) for v in com), mass=f(mass),
                      fullinertia=" ".join(f(v) for v in full))
        for l, off in group:
            add_geoms(body, l, off)
        for cj in children.get(link_name, []):
            child = links[cj.find("child").get("link")]
            if cj.get("type") != "fixed":
                add_body(body, child.get("name"), cj)
            elif is_frame(child):
                xyz, rpy = origin(cj)
                ET.SubElement(body, "site", name=child.get("name"), **pose_attrs(xyz, rpy))
        return body

    add_body(world, "pelvis", None)

    # keyframe: training init state (pelvis z 0.78, identity orientation, default joint positions)
    hinge_order = [j.get("name") for j in mj.iter("joint") if j.get("type") == "hinge"]
    qdef = dict(zip(names, act["default_joint_pos"]))
    init = spec["init_state"]
    key = ET.SubElement(mj, "keyframe")
    ET.SubElement(key, "key", name="training_init",
                  qpos=" ".join(f(v) for v in list(init["pos"]) + list(init["rot_wxyz"]) + [qdef[n] for n in hinge_order]))

    acts = ET.SubElement(mj, "actuator")
    for n in hinge_order:
        ET.SubElement(acts, "motor", name=n, joint=n, ctrlrange=f"{f(-effort[n])} {f(effort[n])}")

    sens = ET.SubElement(mj, "sensor")
    for n in hinge_order:
        ET.SubElement(sens, "jointpos", name=f"{n}_pos", joint=n)
    for n in hinge_order:
        ET.SubElement(sens, "jointvel", name=f"{n}_vel", joint=n)
    for n in hinge_order:
        ET.SubElement(sens, "jointactuatorfrc", name=f"{n}_tau", joint=n)
    ET.SubElement(sens, "framequat", name="imu_quat", objtype="site", objname="imu_in_pelvis")
    ET.SubElement(sens, "gyro", name="imu_gyro", site="imu_in_pelvis")
    ET.SubElement(sens, "accelerometer", name="imu_acc", site="imu_in_pelvis")
    ET.SubElement(sens, "framequat", name="secondary_imu_quat", objtype="site", objname="imu_in_torso")
    ET.SubElement(sens, "gyro", name="secondary_imu_gyro", site="imu_in_torso")
    ET.SubElement(sens, "accelerometer", name="secondary_imu_acc", site="imu_in_torso")
    return mj


SCENE = """<mujoco model="g1_23dof_p01 scene">
  <!-- generated by tools/mjcf/gen_mjcf.py; floor and lighting as unitree_mujoco scene_23dof.xml -->
  <include file="g1_23dof.xml"/>
  <statistic center="0 0 0.5" extent="2.0"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
"""


def render():
    urdf, spec = load()
    mj = build(urdf, spec)
    ET.indent(mj, space="  ")
    head = f"<!-- generated by tools/mjcf/gen_mjcf.py from assets/g1_23dof/urdf/G1_23dof.urdf and config/source/{os.path.basename(SPEC)}; do not edit -->\n"
    return head + ET.tostring(mj, encoding="unicode") + "\n", SCENE


def main():
    robot, scene = render()
    if "--check" in sys.argv:
        ok = open(OUT_ROBOT).read() == robot and open(OUT_SCENE).read() == scene
        print("mjcf up to date" if ok else "mjcf STALE")
        sys.exit(0 if ok else 1)
    os.makedirs(os.path.dirname(OUT_ROBOT), exist_ok=True)
    open(OUT_ROBOT, "w").write(robot)
    open(OUT_SCENE, "w").write(scene)
    print("wrote", OUT_ROBOT, OUT_SCENE)


if __name__ == "__main__":
    main()
