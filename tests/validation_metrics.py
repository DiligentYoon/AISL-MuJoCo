"""Checks tools/validation/analyze_sim2sim.py on synthetic phase-A logs with known answers (ctest test_validation_metrics).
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
PROTO["phase_a"].update(commands=[[0.5, 0.0, 0.5]], repeats=1)
EVENTS = [("IDLE -> RL: armed (entry rl)", 0), ("exit requested: damping, then stop", 10300), ("RL -> Passive: exit", 10300),
          ("exit sequence complete; publishing stopped", 11300)]
INIT_FILE = "config/validation/dep009_init.csv"
INIT = [float(x) for x in list(csv.reader(open(f"{ROOT}/{INIT_FILE}")))[1][1:]]
MODEL_ORDER = list(csv.reader(open(f"{ROOT}/{INIT_FILE}")))[0][8:31]
SHA = {f: hashlib.sha256(open(f"{ROOT}/{f}", "rb").read()).hexdigest()
       for f in (INIT_FILE, "config/g1_23dof_p01.yaml", "sim/model/g1_23dof.xml", "sim/model/scene.xml")}
COM_Z = -0.07605  # pelvis centre of mass in the pelvis frame (sim/model/g1_23dof.xml)


def rotation(yaw, pitch):  # Rz(yaw) Ry(pitch) and its quaternion
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0, cp]])
    a, b, c, d = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    return R, [a * c, -b * d, a * d, b * c]


def run(events=EVENTS, pitch_deg=5.0, edit=lambda k, t, row: None, ctrl_exit=0, last_tick=10300, skip=(), ctrl_skip=(), command=(0.5, 0, 0.5),
        tail="", dirty=False, sim_errors=0, ctrl_tick=lambda k: k, hold=(), before=lambda d: None):
    """One episode: body velocity = (0.5 + 0.1 sin, 0.05, 0), yaw rate 0.5 + 0.2 (first 3 s: 1.0 worse), known tilt."""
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
                omega = np.array([0.3, 0, 0.7 + (1.0 if t < 3 else 0)])
                com = np.array([0.5 + 0.1 * np.sqrt(2) * np.sin(2 * np.pi * t), 0.05, 0])
                v = R @ (com - np.cross(omega, [0, 0, COM_Z]))
                dof = {j: INIT[7 + i] if k == 0 else 0.0 for i, j in enumerate(MODEL_ORDER)}
                dof_v = {j: INIT[36 + i] if k == 0 else 0.0 for i, j in enumerate(MODEL_ORDER)}
                if k == 0:  # the simulator starts from the table's state
                    q, v, omega = INIT[3:7], np.array(INIT[30:33]), np.array(INIT[33:36])
                row = dict(zip(names, [k, t, 0, 0, 0.77 if k else INIT[2], *q, *v, *omega, 0, 0, 4, 1, 150, 150, 0] + [0.0] * (5 * 23)))
                row.update({"q_" + j: x for j, x in dof.items()}, **{"dq_" + j: x for j, x in dof_v.items()})
                edit(k, t, row)
                w.writerow([row[n] for n in names])
            f.write(tail)
        with gzip.open(d + "/ctrl.csv.gz", "wt") as f:
            w = csv.writer(f)
            w.writerow("t,epoch,vx,vy,wz,tick".split(",") + ["target_" + j for j in JOINTS] + ["mono_s", "state_age_ms", "step_ms"])
            for k in range(0, last_tick + 1, 5):
                if k in ctrl_skip:
                    continue
                w.writerow([k * 0.002, 1, *command, ctrl_tick(k)] + [1e-3 * ((k - 4995) // 5) if k in hold else 0.0] * 23 + [100 + k * 0.002, 1, 0.1])
        text = "".join(f"g1_ctrl: {n} [t 1.0 s, LowState tick {k}]\n" for n, k in events)
        for n in ("control period   ", "LowState age     ", "policy period    ", "policy step      ", "target state age "):
            text += f"{n} n 5 mean 2.000 p50 2.00 p99 2.01 p99.9 2.02 max 2.030 ms, late 0\n"
        open(d + "/ctrl.txt", "w").write(text + "LowState accepted 1, rejected 0, write errors 0\n")
        open(d + "/sim.txt", "w").write(f"g1_sim: 10300 cycles in 20.600 s (500.0 Hz), 1 physics steps, 0 late, 0 resync; LowCmd 1 accepted, 0 rejected (crc 0), 0 gaps; {sim_errors} write errors; base z 0.1\n")
        json.dump({"command": [0.5, 0.0, 0.5], "seed": 0, "ctrl_exit": ctrl_exit, "sim_exit": 0}, open(d + "/episode.json", "w"))
        open(d + "/init.csv", "w").write(",".join(map(repr, INIT)) + "\n")
        json.dump({"phase": "A", "commit": "0" * 40, "dirty": dirty, "started": "-", "protocol": PROTO, "sha256": SHA}, open(tmp + "/run/run.json", "w"))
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
check("wz RMSE 0.2 from 3 s", near(r, "rmse_wz", 0.2, 1e-3))
check("wz RMSE whole episode", near(r, "rmse_wz_full", np.sqrt(0.15 * 1.2**2 + 0.85 * 0.2**2), 2e-3))
check("tilt 5 deg", near(r, "max_tilt_deg", 5, 1e-3))
code, r = run(pitch_deg=30.5)
check("tilt above 30 deg fails", code == 1 and near(r, "max_tilt_deg", 30.5, 1e-3))


def at(second, **values):
    return lambda k, t, row: row.update(values) if k == round(second / 0.002) else None


code, r = run(edit=at(1.0, z=0.29, f_other=5.0))
check("fall in the first 3 s is found", code == 1 and r["fall"] == "True" and near(r, "fall_time_s", 1.0, 1e-9))
check("low base without body contact is no P01 termination", run(edit=at(1.0, z=0.29))[1]["fall"] == "False")
check("after 20 s nothing is judged", run(edit=at(20.2, z=0.1, f_other=99.0))[0] == 0)
code, r = run(edit=at(5.0, tau_left_knee_joint=float("nan")))
check("NaN is found", code == 1 and int(r["non_finite"]) == 1)
code, r = run(events=[EVENTS[0], ("RL -> Passive: stale policy target", 10290), *EVENTS[1:2], EVENTS[3]])
check("fault transition is found", code == 1 and int(r["controller_faults"]) == 1 and r["unexpected_transitions"] == "1")
code, r = run(events=[EVENTS[0], *[(n, 9000) for n, _ in EVENTS[1:3]], EVENTS[3]])
check("episode ended before 20 s fails", code == 1 and "ended early" in r["evidence"])
bad = lambda why, **kw: (lambda c, r: c == 1 and r["success"] == "False" and why in r["evidence"])(*run(**kw))
check("truncated log fails", bad("simulator log", last_tick=9000))
check("missing interior simulator row fails", bad("simulator log", skip=(5000,)))
check("missing start fails", bad("simulator log", skip=(0,)))
check("missing policy steps fail", bad("controller log", ctrl_skip=(5000,)))
check("policy steps 22 ms apart are no missing evidence", run(ctrl_tick=lambda k: k + 1 if k == 5000 else k)[0] == 0)
check("two policy steps on the same LowState are no missing evidence", run(ctrl_tick=lambda k: k - 5 if k == 5000 else k)[0] == 0)
check("missing first policy step fails", bad("controller log", ctrl_skip=(0,)))
check("command held for 20 policy steps is matched", run(hold=range(5000, 5100))[0] == 0)
check("simulator write error fails", run(sim_errors=1)[0] == 1)
check("other joint start fails", bad("planned joints", edit=lambda k, t, row: row.update(q_left_knee_joint=0.5) if k == 0 else None))
check("ragged row fails", bad("damaged", tail="1,2,3\n"))
check("another command fails", bad("command differs", command=(0.5, 0, 0.4)))
check("another initial state fails", bad("initial state", edit=lambda k, t, row: row.update(z=0.8) if k == 0 else None))
check("applied command that is not logged fails", bad("match no logged", edit=at(5.0, qcmd_left_knee_joint=0.1)))
check("missing episode fails", bad("FileNotFound", before=lambda d: os.rename(d, os.path.dirname(d) + "/gone")))
check("damaged gzip fails", bad("", before=lambda d: open(d + "/ctrl.csv.gz", "r+b").truncate(5000)))
check("uncommitted run is never a pass", run(dirty=True)[0] == 1)
check("bad exit code fails", run(ctrl_exit=1)[0] == 1)
code, r = run(edit=lambda k, t, row: row.update(vx_w=row["vx_w"] + 0.3 * np.cos(0.7 * t), vy_w=row["vy_w"] + 0.3 * np.sin(0.7 * t)))
check("vx error above the limit fails", code == 1 and near(r, "rmse_vx", np.hypot(0.1, 0.3), 5e-3))
sys.exit(1 if failures else 0)
