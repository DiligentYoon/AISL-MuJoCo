"""DEP-009 runner: starts g1_sim and g1_ctrl as an operator would (command line and keys) and stores every episode.
It judges nothing; tools/validation/analyze_sim2sim.py does. Simulation only: `g1_ctrl --mode sim` (DDS domain 1, lo).
Usage: python3 -I tools/validation/run_sim2sim.py --phase A|B --out NEW_DIR [--commands 0,1] [--seeds 0,1] [--allow-dirty]
Standard library only. One episode at a time: both programs share the fixed DDS domain."""
import argparse, csv, gzip, hashlib, json, os, platform, re, shutil, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD = ROOT + "/build"
SIM, CTRL = BUILD + "/g1_sim", BUILD + "/g1_ctrl"
PROTOCOL = ROOT + "/config/validation/dep009_protocol.json"
INIT = ROOT + "/config/validation/dep009_init.csv"


class Proc:
    """A program under `timeout -k 5`, its output kept line by line, keys sent through its standard input."""

    def __init__(self, args, limit_s, log):
        self.p = subprocess.Popen(["timeout", "-k", "5", str(limit_s)] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.text, self.log, self.cv = "", log, threading.Condition()
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        with open(self.log, "w") as f:
            for line in self.p.stdout:
                f.write(line)
                f.flush()
                with self.cv:
                    self.text += line
                    self.cv.notify_all()

    def wait_for(self, pattern, timeout):
        with self.cv:
            return self.cv.wait_for(lambda: re.search(pattern, self.text), timeout)

    def key(self, c):
        self.p.stdin.write(c)
        self.p.stdin.flush()

    def end(self, timeout):
        try:
            code = self.p.wait(timeout)
        except subprocess.TimeoutExpired:
            code = None
        self.t.join(5)
        return code

    def stop(self):  # SIGTERM reaches the program through `timeout`
        if self.p.poll() is None:
            self.p.terminate()
        return self.end(10)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def need(ok, what):
    if not ok:
        raise RuntimeError("no " + what)


def phase_a(d, proto, command, row):
    """Policy validation: perturbed training initial state, physics frozen until the first command, straight into RL."""
    a = proto["phase_a"]
    with open(d + "/init.csv", "w") as f:
        f.write(",".join(row) + "\n")
    sim = Proc([SIM, "--init-state", d + "/init.csv", "--hold-until-cmd", "--band", "off", "--log", d + "/sim.csv"], 60, d + "/sim.txt")
    ctrl = None
    try:
        need(sim.wait_for("held until", 10), "simulator start")
        ctrl = Proc([CTRL, "--mode", "sim", "--entry", "rl", "--command", ",".join(map(str, command)), "--log", d + "/ctrl.csv"], 50, d + "/ctrl.txt")
        need(ctrl.wait_for("receiving LowState", 10), "LowState")
        ctrl.key("a")
        need(ctrl.wait_for("IDLE -> RL", 3), "RL entry")
        ctrl.wait_for("RL -> ", a["duration_s"] + a["margin_s"])  # an early fault ends the wait; nothing is reset
        ctrl.key("q")
        return {"ctrl_exit": ctrl.end(10), "sim_exit": sim.stop()}
    finally:
        for p in (ctrl, sim):
            if p:
                p.stop()


def phase_b(d, proto, command, row):
    """Deployment procedure: hanging robot, arm, FixStand, lowering, RL, band release, velocity keys, stop, exit."""
    b = proto["phase_b"]
    sim = Proc([SIM, "--band", "on", "--log", d + "/sim.csv"], 120, d + "/sim.txt")
    ctrl, marks = None, {}
    mark = lambda name: marks.__setitem__(name, time.monotonic())
    try:
        need(sim.wait_for("band on", 10), "simulator start")
        ctrl = Proc([CTRL, "--mode", "sim", "--log", d + "/ctrl.csv"], 110, d + "/ctrl.txt")
        need(ctrl.wait_for("receiving LowState", 10), "LowState")
        time.sleep(b["hang_s"])
        for key, event, wait in (("a", "IDLE -> Passive", b["passive_s"]), ("f", "Passive -> FixStand", b["fixstand_s"])):
            ctrl.key(key)
            need(ctrl.wait_for(event, 3), event)
            time.sleep(wait)
        mark("lowering")
        for _ in range(b["lower_steps"]):
            sim.key("8")
            time.sleep(b["lower_interval_s"])
        time.sleep(b["contact_s"])
        mark("before_rl")
        ctrl.key("r")
        need(ctrl.wait_for("FixStand -> RL", 3), "FixStand -> RL")
        time.sleep(b["rl_on_band_s"])
        sim.key("9")
        need(sim.wait_for("band released", 3), "band release")
        mark("released")
        time.sleep(b["settle_s"])
        vx, wz = round(command[0] / 0.1), round(command[2] / 0.1)
        for c in "w" * vx + ("j" if wz > 0 else "l") * abs(wz):  # 0.1 m/s or rad/s per key, as an operator types
            ctrl.key(c)
            time.sleep(b["key_interval_s"])
        mark("commanded")
        time.sleep(b["drive_s"])
        mark("drive_end")
        for c in "s" * vx + ("l" if wz > 0 else "j") * abs(wz):
            ctrl.key(c)
            time.sleep(b["key_interval_s"])
        time.sleep(b["settle_s"])
        mark("stop")
        ctrl.key(" ")
        need(ctrl.wait_for("RL -> Passive", 3), "RL -> Passive")
        time.sleep(b["passive_s"])
        ctrl.key("q")
        return {"ctrl_exit": ctrl.end(10), "sim_exit": sim.stop(), "marks": marks}
    except Exception as e:  # the procedure could not be followed to its end: kept as a failed episode
        return {"error": f"{type(e).__name__}: {e}", "ctrl_exit": ctrl.stop() if ctrl else None, "sim_exit": sim.stop(), "marks": marks}
    finally:
        for p in (ctrl, sim):
            if p:
                p.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices="AB", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commands", help="indices into the protocol's command list (default: all)")
    ap.add_argument("--seeds", help="rows of the initial-state table (default: all)")
    ap.add_argument("--allow-dirty", action="store_true", help="exploration only: run with uncommitted changes")
    o = ap.parse_args()
    git = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=True).stdout.strip()
    dirty = git("status", "--porcelain")
    if dirty and not o.allow_dirty:
        sys.exit("uncommitted changes: a formal run needs a clean commit\n" + dirty)
    busy = lambda: subprocess.run(["pgrep", "-x", "g1_sim|g1_ctrl"], capture_output=True).returncode == 0
    if busy():
        sys.exit("g1_sim or g1_ctrl is already running")
    # the binaries must come from this checkout as it is now
    if f"CMAKE_HOME_DIRECTORY:INTERNAL={ROOT}\n" not in open(BUILD + "/CMakeCache.txt").read():
        sys.exit(BUILD + " belongs to another source tree")
    if subprocess.run(["cmake", "--build", BUILD, "-j", "8", "--target", "g1_sim", "g1_ctrl"], stdout=subprocess.DEVNULL).returncode:
        sys.exit("build failed")
    os.makedirs(o.out)  # must not exist: results are never overwritten
    proto = json.load(open(PROTOCOL))
    rows = list(csv.reader(open(INIT)))[1:]
    phase = proto["phase_" + o.phase.lower()]
    commands = [int(x) for x in o.commands.split(",")] if o.commands else range(len(phase["commands"]))
    seeds = [int(x) for x in o.seeds.split(",")] if o.seeds else range(phase["repeats"])
    if any(c not in range(len(phase["commands"])) for c in commands) or any(s not in range(phase["repeats"]) for s in seeds):
        sys.exit("command or seed index outside the protocol")
    meta = {"phase": o.phase, "commit": git("rev-parse", "HEAD"), "dirty": bool(dirty), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "host": platform.node(), "kernel": platform.release(), "load_at_start": os.getloadavg(), "protocol": proto,
            "sha256": {os.path.relpath(p, ROOT): sha(p) for p in (SIM, CTRL, PROTOCOL, INIT, ROOT + "/config/g1_23dof_p01.yaml", ROOT + "/sim/model/g1_23dof.xml", ROOT + "/sim/model/scene.xml")}}
    json.dump(meta, open(o.out + "/run.json", "w"), indent=1)
    shutil.copy(INIT, o.out + "/init_table.csv")
    for c in commands:
        for s in seeds:
            d = f"{o.out}/c{c:02d}_s{s:02d}"
            os.mkdir(d)
            if busy():
                sys.exit("another g1_sim or g1_ctrl is running: stopped")
            r = {"command": phase["commands"][c], "seed": s, "load": os.getloadavg()[0]}
            try:
                r.update((phase_a if o.phase == "A" else phase_b)(d, proto, r["command"], rows[s][1:]))
            except Exception as e:  # a program that dies early is a failed episode, not the end of the run
                r["error"] = f"{type(e).__name__}: {e}"
            json.dump(r, open(d + "/episode.json", "w"), indent=1)
            for f in ("sim.csv", "ctrl.csv"):
                if os.path.exists(f"{d}/{f}"):
                    with open(f"{d}/{f}", "rb") as i, gzip.open(f"{d}/{f}.gz", "wb", 5) as z:
                        shutil.copyfileobj(i, z)
                    os.remove(f"{d}/{f}")
            print(d, r.get("error", "recorded"), "exit", r.get("ctrl_exit"), r.get("sim_exit"), flush=True)


main()
