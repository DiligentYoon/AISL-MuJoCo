"""Which bodies touch in the logged 100 Hz states of a run, up to the end of RL. Lists only episodes with a non-ankle contact force.
Puts every logged pose with a non-ankle contact force > 1 N into MuJoCo and lists contacts other than ankle-floor.
"none" = no such contact in the logged pose itself: the logged force is the largest of the three steps before it, so it
cannot be assigned to a body pair, and the pairs are sightings at 100 Hz, not continuous contacts.
Usage: ~/.local/g1-deps/venv/bin/python -I tools/validation/contact_bodies.py RUN"""
import collections, csv, glob, gzip, json, os, re, sys
import mujoco

m = mujoco.MjModel.from_xml_path(os.path.dirname(os.path.abspath(__file__)) + "/../../sim/model/scene.xml")
d = mujoco.MjData(m)
joints = [m.joint(i).name for i in range(1, m.njnt)]
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["episode", "command", "rows_with_force", "largest_net_force_n", "first_t_s", "last_t_s", "pairs_seen(rows)"])
for path in sorted(glob.glob(sys.argv[1] + "/c*_s*")):
    count, force, times = collections.Counter(), 0.0, []
    end = int(re.search(r"RL -> \w+: .*?LowState tick (\d+)\]", open(path + "/ctrl.txt").read())[1])  # end of the judged part
    for r in csv.DictReader(gzip.open(path + "/sim.csv.gz", "rt")):
        if int(r["tick"]) > end:
            break
        if float(r["f_other"]) <= 1:
            continue
        times.append(float(r["t"]))
        force = max(force, float(r["f_other"]))
        d.qpos[:] = [float(r[k]) for k in ("x", "y", "z", "qw", "qx", "qy", "qz")] + [float(r["q_" + j]) for j in joints]
        mujoco.mj_fwdPosition(m, d)
        pairs = {tuple(m.body(m.geom_bodyid[g]).name for g in c.geom) for c in d.contact if c.dist <= 0}
        pairs = {p for p in pairs if not ("world" in p and any("ankle" in b for b in p))}
        count.update(pairs or {("none",)})
    if times:
        command = json.load(open(path + "/episode.json")).get("command")
        out.writerow([os.path.basename(path), command, len(times), f"{force:.1f}", f"{times[0]:.2f}", f"{times[-1]:.2f}",
                      " ".join(f"{'+'.join(p)}({n})" for p, n in count.most_common())])
