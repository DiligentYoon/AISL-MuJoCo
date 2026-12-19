"""Checks tools/validation/analyze_sim2sim.py on synthetic phase-B logs with known answers (ctest test_validation_metrics).
Run: python3 -I tests/validation_metrics.py      (numpy, matplotlib; exit 77 without them)"""
import csv, gzip, hashlib, json, os, re, subprocess, sys, tempfile
try:
    import matplotlib, numpy as np  # noqa: F401
except ImportError as e:
    print(f"NOT RUN: {e}")
    sys.exit(77)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = ROOT + "/tools/validation/analyze_sim2sim.py"
JOINTS = re.findall(r"- \{name: (\w+), slot", open(ROOT + "/config/g1_23dof_p01.yaml").read())
PROTO = json.load(open(ROOT + "/config/validation/dep009_protocol.json"))
PROTO["phase_b"].update(commands=[[0.5, 0.0, 0.5]], repeats=1)
SHA = {f: hashlib.sha256(open(f"{ROOT}/{f}", "rb").read()).hexdigest()
       for f in ("config/g1_23dof_p01.yaml", "sim/model/g1_23dof.xml", "sim/model/scene.xml")}
COM_Z = -0.07605  # pelvis centre of mass in the pelvis frame (sim/model/g1_23dof.xml)
# The procedure in simulated seconds: start checks, FixStand, 12 band steps of 0.5 s, contact, RL on the band, release,
# settle, half the command for 1 s, the full command for 11 s, half for 1 s, zero, settle, exit, 2 s damping.
STARTED, RL, RELEASE, T0, T1, STOP, END = 2.0, 13.5, 15.5, 19.5, 30.5, 34.5, 36.5
LOWER = [6.0 + 0.5 * i for i in range(12)]
tick = lambda t: round(t / 0.002)
EVENTS = [("start checks passed, FixStand: moving to the default pose", tick(STARTED)), ("FixStand -> RL: user", tick(RL)),
          ("exit requested: damping, then stop", tick(STOP)), ("RL -> Passive: exit", tick(STOP)),
          ("exit sequence complete; publishing stopped", tick(END))]


def commanded(t, command):
    if t < T0 - 1 or t >= T1 + 1:
        return np.zeros(3)
    return np.array(command) * (1.0 if T0 <= t <= T1 + 1e-9 else 0.5)


def rotation(yaw, pitch):  # Rz(yaw) Ry(pitch) and its quaternion
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0, cp]])
    a, b, c, d = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    return R, [a * c, -b * d, a * d, b * c]


def run(events=EVENTS, pitch_deg=5.0, edit=lambda k, t, row: None, ctrl_exit=0, last_tick=tick(END), skip=(), ctrl_skip=(), command=(0.5, 0, 0.5),
        tail="", dirty=False, sim_errors=0, ctrl_tick=lambda k: k, hold=(), before=lambda d: None, release=RELEASE):
    """One episode. In RL: body velocity = command + (0.1 sin, 0.05, 0), yaw rate = command + 0.2 (first 3 s of the full
    command: 1.0 worse), known tilt."""
    with tempfile.TemporaryDirectory() as tmp:
        d = tmp + "/run/c00_s00"
        os.makedirs(d)
        names = "tick,t,x,y,z,qw,qx,qy,qz,vx_w,vy_w,vz_w,wx_b,wy_b,wz_b,band,band_length,ncon,cmd_age_ms,f_left,f_right,f_other".split(",")
        names += [p + j for p in ("q_", "dq_", "tau_", "qcmd_", "kp_") for j in JOINTS]
        with gzip.open(d + "/sim.csv.gz", "wt") as f:
            w = csv.writer(f)
            w.writerow(names)
            for k in range(0, last_tick + 1, 5):
                t = k * 0.002
                if k in skip:
                    continue
                R, q = rotation(0.7 * t, np.radians(pitch_deg))
                c = commanded(t, command) if RL <= t <= STOP else np.zeros(3)
                omega = np.array([0.3, 0, c[2] + 0.2 + (1.0 if T0 <= t < T0 + 3 else 0)])
                com = np.array([c[0] + 0.1 * np.sqrt(2) * np.sin(2 * np.pi * t), 0.05, 0])
                v = R @ (com - np.cross(omega, [0, 0, COM_Z]))
                band_length = round(0.1 * sum(t >= x - 1e-9 for x in LOWER), 9)
                row = dict(zip(names, [k, t, 0, 0, 0.77, *q, *v, *omega, int(t < release - 1e-9), band_length, 4, 1, 150, 150, 0] + [0.0] * (5 * 23)))
                edit(k, t, row)
                w.writerow([row[n] for n in names])
            f.write(tail)
        with gzip.open(d + "/ctrl.csv.gz", "wt") as f:
            w = csv.writer(f)
            w.writerow("t,epoch,vx,vy,wz,tick".split(",") + ["target_" + j for j in JOINTS] + ["mono_s", "state_age_ms", "step_ms"])
            for k in range(tick(RL), tick(STOP) + 1, 5):
                if k in ctrl_skip:
                    continue
                w.writerow([(k - tick(RL)) * 0.002, 1, *commanded(k * 0.002, command), ctrl_tick(k)]
                           + [1e-3 * ((k - 9995) // 5) if k in hold else 0.0] * 23 + [100 + k * 0.002, 1, 0.1])
        text = "".join(f"g1_ctrl: {n} [t 1.0 s, LowState tick {k}]\n" for n, k in events)
        for n in ("control period   ", "LowState age     ", "policy period    ", "policy step      ", "target state age "):
            text += f"{n} n 5 mean 2.000 p50 2.00 p99 2.01 p99.9 2.02 max 2.030 ms, late 0\n"
        open(d + "/ctrl.txt", "w").write(text + "LowState accepted 1, rejected 0, write errors 0\n")
        open(d + "/sim.txt", "w").write(f"g1_sim: 18250 cycles in 36.500 s (500.0 Hz), 1 physics steps, 0 late, 0 resync; LowCmd 1 accepted, 0 rejected (crc 0), 0 gaps; {sim_errors} write errors; base z 0.1\n")
        json.dump({"command": [0.5, 0.0, 0.5], "seed": 0, "ctrl_exit": ctrl_exit, "sim_exit": 0}, open(d + "/episode.json", "w"))
        json.dump({"phase": "B", "commit": "0" * 40, "dirty": dirty, "started": "-", "protocol": PROTO, "sha256": SHA}, open(tmp + "/run/run.json", "w"))
        json.dump(PROTO, open(tmp + "/protocol.json", "w"))
        before(d)
        p = subprocess.run([sys.executable, "-I", TOOL, tmp + "/run", tmp + "/out", tmp + "/protocol.json"], capture_output=True, text=True)
        if not os.path.exists(tmp + "/out/episodes.csv"):
            sys.exit(p.stderr)
        if "Traceback" in p.stderr:
            sys.exit(p.stderr)
        return p.returncode, next(csv.DictReader(open(tmp + "/out/episodes.csv")))


failures = 0


def check(name, ok):
    global failures
    failures += not ok
    print(("ok   " if ok else "FAIL ") + name)


near = lambda r, k, v, tol: abs(float(r[k]) - v) <= tol
code, r = run()
check("good episode passes", code == 0 and r["success"] == "True")
check("vx RMSE 0.1", near(r, "rmse_vx", 0.1, 1e-3))
check("vy RMSE 0.05", near(r, "rmse_vy", 0.05, 1e-3))
check("wz RMSE 0.2 from 3 s after the full command", near(r, "rmse_wz", 0.2, 1e-3))
check("wz RMSE over the whole full command", near(r, "rmse_wz_full", np.sqrt((3 * 1.2**2 + 8 * 0.2**2) / 11), 2e-3))
check("tilt 5 deg", near(r, "max_tilt_deg", 5, 1e-3))
code, r = run(pitch_deg=30.5)
check("tilt above 30 deg fails", code == 1 and near(r, "max_tilt_deg", 30.5, 1e-3))


def at(second, **values):
    return lambda k, t, row: row.update(values) if k == tick(second) else None


code, r = run(edit=at(14.0, z=0.29, f_other=5.0))
check("fall in RL is found", code == 1 and r["fall"] == "True" and near(r, "fall_time_s", 14.0, 1e-9))
check("low base without body contact is no P01 termination", run(edit=at(14.0, z=0.29))[1]["fall"] == "False")
check("after the exit nothing is judged", run(edit=at(35.5, z=0.1, f_other=99.0))[0] == 0)
code, r = run(edit=at(25.0, tau_left_knee_joint=float("nan")))
check("NaN is found", code == 1 and int(r["non_finite"]) == 1)
code, r = run(events=[*EVENTS[:2], ("RL -> Passive: policy fault: test", tick(STOP)), *EVENTS[2:3], EVENTS[4]])
check("fault transition is found", code == 1 and int(r["controller_faults"]) == 1 and r["unexpected_transitions"] == "1")
bad = lambda why, **kw: (lambda c, r: c == 1 and r["success"] == "False" and why in r["evidence"])(*run(**kw))
early = [*EVENTS[:2], *[(n, tick(28.0)) for n, _ in EVENTS[2:4]], (EVENTS[4][0], tick(30.0))]
check("exit during the drive fails", bad("no return to zero velocity", events=early))
check("truncated log fails", bad("simulator log", last_tick=tick(30.0)))
check("missing interior simulator row fails", bad("simulator log", skip=(tick(25.0),)))
check("missing start fails", bad("simulator log", skip=(0,)))
check("missing policy steps fail", bad("controller log", ctrl_skip=(tick(25.0),)))
check("policy steps 22 ms apart are no missing evidence", run(ctrl_tick=lambda k: k + 1 if k == tick(25.0) else k)[0] == 0)
check("two policy steps on the same LowState are no missing evidence", run(ctrl_tick=lambda k: k - 5 if k == tick(25.0) else k)[0] == 0)
check("missing first policy step fails", bad("controller log", ctrl_skip=(tick(RL),)))
check("command held for 20 policy steps is matched", run(hold=range(10000, 10100))[0] == 0)
check("simulator write error fails", run(sim_errors=1)[0] == 1)
check("ragged row fails", bad("damaged", tail="1,2,3\n"))
check("another command fails", bad("", command=(0.5, 0, 0.4)))  # no step with the planned command
check("applied command that is not logged fails", bad("match no logged", edit=at(25.0, qcmd_left_knee_joint=0.1)))
check("band released too early fails", bad("band released at the wrong time", release=RL + 1.0))
check("exit damping too short fails", bad("exit damping too short", events=[*EVENTS[:4], (EVENTS[4][0], tick(STOP + 1.0))], last_tick=tick(STOP + 1.0)))
check("simulator log ending before the exit fails", bad("ends before the exit", last_tick=tick(END) - 5))
check("FixStand too short fails", bad("FixStand too short", events=[(EVENTS[0][0], tick(9.0)), *EVENTS[1:]]))
check("foot off the floor before RL fails", bad("a foot was not on the floor", edit=at(RL - 0.01, f_left=0.0)))
check("missing episode fails", bad("FileNotFound", before=lambda d: os.rename(d, os.path.dirname(d) + "/gone")))
check("damaged gzip fails", bad("", before=lambda d: open(d + "/ctrl.csv.gz", "r+b").truncate(5000)))
check("uncommitted run is never a pass", run(dirty=True)[0] == 1)
check("bad exit code fails", run(ctrl_exit=1)[0] == 1)
code, r = run(edit=lambda k, t, row: row.update(vx_w=row["vx_w"] + 0.3 * np.cos(0.7 * t), vy_w=row["vy_w"] + 0.3 * np.sin(0.7 * t)))
check("vx error above the limit fails", code == 1 and near(r, "rmse_vx", np.hypot(0.1, 0.3), 5e-3))
sys.exit(1 if failures else 0)
