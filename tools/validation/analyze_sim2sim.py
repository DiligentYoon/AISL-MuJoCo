"""DEP-009 evaluation of a directory written by run_sim2sim.py: metrics, acceptance against the protocol, plots.
Usage: python3 -I tools/validation/analyze_sim2sim.py RUN_DIR NEW_OUT_DIR [PROTOCOL.json]      (numpy, matplotlib)
Exit 0 only for a complete run of a clean commit that meets every criterion.

Definitions (fixed before the formal runs). Time t = LowState tick * 0.002 s.
- Measured velocity: velocity of the pelvis centre of mass in the pelvis frame (Isaac Lab root_lin_vel_b, root_ang_vel_b,
  the quantities of the P01 tracking rewards), raw 100 Hz samples, no filter.
- Tilt: angle between projected gravity and -z of the pelvis.
- Fall: P01 termination, base height <= 0.3 m and, within the last 3 physics steps, a net normal contact force > 1 N on a
  body that is not an ankle link. The simulator logs the largest such force of steps k-3..k-1 with state k.
- Fall and tilt are judged from the first simulated state to the end of the 20 s (phase A) or to the user stop (phase B).
- An episode succeeds if its evidence is complete and it has no fall, fault, unexpected transition or non-finite value.
  Anything missing, damaged or inconsistent in the files makes the episode fail (`evidence` in episodes.csv).
"""
import csv, glob, gzip, hashlib, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DT = 0.002
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.4, "legend.frameon": False, "axes.axisbelow": True, "figure.facecolor": "white"})


class Table:
    def __init__(self, path):
        with gzip.open(path, "rt") as f:
            self.names = f.readline().strip().split(",")
            rows = list(csv.reader(f))
        if not rows or any(len(r) != len(self.names) for r in rows):
            raise ValueError(f"{os.path.basename(path)}: empty or damaged")
        self.a = np.array(rows, float)
        self.i = {n: k for k, n in enumerate(self.names)}

    def __getitem__(self, n):
        return self.a[:, self.i[n]] if isinstance(n, str) else self.a[:, [self.i[x] for x in n]]


def pelvis_com():
    m = re.search(r'<body name="pelvis".*?<inertial ([^>]*)>', open(ROOT + "/sim/model/g1_23dof.xml").read(), re.S)
    return np.array([float(x) for x in re.search(r'pos="([^"]*)"', m.group(1)).group(1).split()])


def base(s):
    w, x, y, z = s[["qw", "qx", "qy", "qz"]].T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                  2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    omega = s[["wx_b", "wy_b", "wz_b"]]
    v = np.einsum("nji,nj->ni", R, s[["vx_w", "vy_w", "vz_w"]]) + np.cross(omega, pelvis_com())
    g = -R[:, 2, :]  # projected gravity
    return {"t": s["tick"] * DT, "v": v, "wz": omega[:, 2], "g": g, "tilt": np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1))),
            "roll": np.degrees(np.arctan2(-g[:, 1], -g[:, 2])), "pitch": np.degrees(np.arcsin(np.clip(g[:, 0], -1, 1)))}


def events(text):
    """(event without time stamp, LowState tick) for every controller event."""
    return [(m[1], int(m[2])) for m in re.finditer(r"^g1_ctrl: (.*?) \[t [\d.]+ s, LowState tick (-?\d+)\]$", text, re.M)]


def timing(text):
    out = {}
    for m in re.finditer(r"^(control period|LowState age|policy period|policy step|target state age)\s+n \d+ mean ([\d.]+) p50 ([\d.]+) p99 ([\d.]+) p99.9 ([\d.]+) max ([\d.]+) ms", text, re.M):
        out.update({f"{m[1].replace(' ', '_')}_{k}_ms": float(v) for k, v in zip(("mean", "p50", "p99", "p999", "max"), m.groups()[1:])})
    return out


A_EVENTS = ["IDLE -> RL: armed (entry rl)", "exit requested: damping, then stop", "RL -> Passive: exit", "exit sequence complete; publishing stopped"]
B_EVENTS = ["IDLE -> Passive: armed", "Passive -> FixStand: user", "FixStand -> RL: user", "RL -> Passive: user stop",
            "exit requested: damping, then stop", "exit sequence complete; publishing stopped"]


def command_at(c, tick):
    """Command in use at each simulator row (that of the newest policy step not later than the row)."""
    i = np.clip(np.searchsorted(c["tick"], tick, side="right") - 1, 0, None)
    return c[["vx", "vy", "wz"]][i]


def applied_delay(s, c, rows, joints):
    """Match the target the simulator applied (qcmd) with the policy step it came from: (unmatched rows, delays in ms)."""
    tick, q = s["tick"][rows], s[["qcmd_" + j for j in joints]][rows]
    tc, target = c["tick"], c[["target_" + j for j in joints]]
    newest = np.searchsorted(tc, tick, side="right") - 1
    delay = np.full(len(tick), np.nan)
    for back in range(50):  # normally 0 to 2; more after a reception gap
        k = newest - back
        ok = (k >= 0) & np.isnan(delay)
        hit = ok.copy()
        hit[ok] = np.abs(q[ok] - target[k[ok]]).max(1) < 1e-6
        delay[hit] = (tick[hit] - tc[k[hit]]) * DT * 1e3
    return int(np.isnan(delay).sum()), delay[~np.isnan(delay)]


def evaluate(d, phase, proto, command, seed, init_row):
    """(result row, data for the plots or None). Never raises: a problem with the evidence is a failed episode."""
    r = {"episode": os.path.basename(d), "seed": seed, "command": command, "success": False, "evidence": ""}
    try:
        return measure(d, phase, proto, r, init_row)
    except Exception as e:
        r.update(success=False, evidence=f"{type(e).__name__}: {e}")
        return r, None


def measure(d, phase, proto, r, init_row):
    problems = []  # incomplete or inconsistent evidence
    must = lambda ok, what: None if ok else problems.append(what)
    ep = json.load(open(d + "/episode.json"))
    command = r["command"]
    must(ep["command"] == command and ep["seed"] == r["seed"], "episode.json: not the planned command or seed")
    must(not ep.get("error"), f"runner: {ep.get('error')}")
    s, c = Table(d + "/sim.csv.gz"), Table(d + "/ctrl.csv.gz")
    text, simtext = open(d + "/ctrl.txt").read(), open(d + "/sim.txt").read()
    ev = events(text)
    names = [n for n, _ in ev]
    tick_of = dict(ev)
    want = A_EVENTS if phase == "A" else B_EVENTS
    start = tick_of["IDLE -> RL: armed (entry rl)" if phase == "A" else "FixStand -> RL: user"]
    stop = next(t for n, t in ev if n.startswith("RL -> "))
    b, tick = base(s), s["tick"]
    end = round(proto["duration_s"] / DT) if phase == "A" else stop
    judged = tick <= end  # whole episode
    rl = judged & (tick >= start)

    # coverage: every 5th physics step in the simulator log, every policy step in the controller log
    must(tick[0] == 0 and (np.diff(tick) == 5).all() and tick[-1] >= end, "simulator log has gaps or ends early")
    in_rl = c["tick"] <= stop
    ct = c["tick"][in_rl]
    must((c["epoch"] == 1).all() and ct[0] <= start + 10 and ct[-1] >= stop - 15 and (np.diff(ct) >= 0).all() and c["t"][0] == 0
         and np.abs(np.diff(c["t"]) - 0.01).max() < 1e-6,  # t = 0.01 x number of the policy step: a missing row shows
         "controller log has gaps or ends early")
    must(stop >= end, "RL ended early")
    steps = c[["vx", "vy", "wz"]]
    planned = np.abs(steps - np.array(command)).max(1) < 1e-4
    if phase == "A":
        must(planned.all(), "command differs from the plan")
        must([float(x) for x in open(d + "/init.csv").read().split(",")] == init_row, "initial state is not that of the table")
        must(np.abs(s[["x", "y", "z", "qw", "qx", "qy", "qz"]][0] - init_row[:7]).max() < 1e-6, "simulator did not start from the initial state")
        joint = [n[2:] for n in s.names if n.startswith("q_")]
        order = INIT_NAMES.index
        first = np.concatenate([s[["vx_w", "vy_w", "vz_w", "wx_b", "wy_b", "wz_b"]][0], s[["q_" + j for j in joint]][0], s[["dq_" + j for j in joint]][0]])
        plan = [init_row[order(n)] for n in ["v_x", "v_y", "v_z", "v_wx", "v_wy", "v_wz"] + joint + ["v_" + j for j in joint]]
        must(np.abs(first - plan).max() < 1e-6, "simulator did not start with the planned joints or velocities")
        must((s["band"] == 0).all(), "band was on")
        full = rl
        track = rl & (b["t"] >= proto["rmse_from_s"])
    else:
        at = np.flatnonzero(planned)
        must(len(at) and (np.diff(at) == 1).all(), "the full command was not held without interruption")
        t0, t1 = c["tick"][at[0]] * DT, c["tick"][at[-1]] * DT
        must(proto["drive_s"] - 0.2 <= t1 - t0 <= proto["drive_s"] + 0.5, f"drive took {t1 - t0:.2f} s")
        full = (b["t"] >= t0) & (b["t"] <= t1)
        track = full & (b["t"] >= t0 + proto["rmse_after_s"])
        # the planned procedure, read from the logs
        on = s["band"] > 0
        off = np.flatnonzero(~on)
        must(len(off) and on[:off[0]].all() and not on[off[0]:].any(), "band: not exactly one release")
        release = tick[off[0]]
        must(s["band_length"][0] == 0 and (np.diff(s["band_length"]) >= 0).all() and abs(s["band_length"][-1] - 0.1 * proto["lower_steps"]) < 1e-6, "band: not lowered as planned")
        held = lambda a, z, seconds: (z - a) * DT >= seconds - 0.05
        must(held(0, tick_of["IDLE -> Passive: armed"], proto["hang_s"] - 1), "hanging phase too short")  # the simulator starts earlier
        must(held(tick_of["IDLE -> Passive: armed"], tick_of["Passive -> FixStand: user"], proto["passive_s"]), "Passive too short")
        must(held(tick_of["Passive -> FixStand: user"], start, proto["fixstand_s"] + proto["contact_s"]), "FixStand too short")
        must(held(start, release, proto["rl_on_band_s"]) and held(release, round(t0 / DT), proto["settle_s"]), "band released at the wrong time")
        moved = tick[1:][np.diff(s["band_length"]) > 0]
        must(held(tick_of["Passive -> FixStand: user"], moved[0], proto["fixstand_s"]) and held(moved[-1], start, proto["contact_s"]), "band lowered at the wrong time")
        rest = c["tick"][at[-1] + 1:][(np.abs(steps[at[-1] + 1:]) < 1e-6).all(1)]
        must(len(rest) and (np.abs(steps[c["tick"] >= rest[0]]) < 1e-6).all() and held(rest[0], stop, proto["settle_s"]), "no return to zero velocity before the stop")
        must(held(stop, tick_of["exit requested: damping, then stop"], proto["passive_s"]), "Passive after the stop too short")
        last = np.flatnonzero(tick < start)[-1]
        feet = [s["f_left"][last], s["f_right"][last]]
        must(min(feet) > 1, "a foot was not on the floor before RL")
        q0 = np.array([Q0[n[2:]] for n in s.names if n.startswith("q_")])
        r.update(fixstand_end_max_joint_error_rad=np.abs(s[[n for n in s.names if n.startswith("q_")]][last] - q0).max(),
                 foot_forces_before_rl_n=feet, tilt_before_rl_deg=b["tilt"][last], band_released_s_after_rl=(release - start) * DT)

    cmd = command_at(c, tick)
    err = np.column_stack([b["v"][:, 0] - cmd[:, 0], b["v"][:, 1] - cmd[:, 1], b["wz"] - cmd[:, 2]])
    rms = lambda m: np.sqrt((err[m] ** 2).mean(0))
    must(track.sum() >= 100 * ((proto["duration_s"] - proto["rmse_from_s"]) if phase == "A" else (proto["drive_s"] - proto["rmse_after_s"] - 0.3)), "tracking window too short")
    p = PROTO["p01_termination"]
    fallen = judged & (s["z"] <= p["base_height_m"]) & (s["f_other"] > p["non_ankle_contact_n"])
    fault = [n for n in names if n not in want]  # refusals, policy errors, every transition with another reason
    joints = [n[2:] for n in s.names if n.startswith("q_")]
    unmatched, delay = applied_delay(s, c, rl & (tick > c["tick"][0] + 10), joints)
    must(unmatched == 0, f"{unmatched} applied commands match no logged policy target")
    sim_end = re.search(r"(\d+) cycles in ([\d.]+) s.* (\d+) late, (\d+) resync; LowCmd (\d+) accepted, (\d+) rejected.*; (\d+) write errors", simtext)
    ctrl_end = re.search(r"LowState accepted (\d+), rejected (\d+), write errors (\d+)", text)
    io_errors = int(sim_end[6]) + int(sim_end[7]) + int(ctrl_end[2]) + int(ctrl_end[3])
    r.update({
        "fall": bool(fallen.any()), "fall_time_s": float(b["t"][fallen][0]) if fallen.any() else None,
        "rmse_vx": rms(track)[0], "rmse_vy": rms(track)[1], "rmse_wz": rms(track)[2],
        "rmse_vx_full": rms(full)[0], "rmse_vy_full": rms(full)[1], "rmse_wz_full": rms(full)[2],
        "mean_vx": b["v"][track, 0].mean(), "mean_vy": b["v"][track, 1].mean(), "mean_wz": b["wz"][track].mean(),
        "max_tilt_deg": b["tilt"][judged].max(), "min_height_m": s["z"][rl].min(), "max_non_ankle_contact_n": s["f_other"][rl].max(),
        "non_finite": int((~np.isfinite(s.a)).sum() + (~np.isfinite(c.a)).sum()),
        "controller_faults": len(fault) + (ep.get("ctrl_exit") != 0) + (ep.get("sim_exit") != 0) + io_errors, "fault_events": "; ".join(fault),
        "unexpected_transitions": int(names != want),
        "saturated": {j: float(x) for j in joints if (x := (np.abs(s["tau_" + j][rl]) >= 0.999 * EFFORT[j]).mean()) > 0},
        "target_delay_p50_ms": float(np.median(delay)), "target_delay_max_ms": float(delay.max()),
        "inference_max_ms": c["step_ms"][in_rl].max(), "state_age_max_ms": c["state_age_ms"][in_rl].max(),
        "sim_hz": int(sim_end[1]) / float(sim_end[2]), "sim_late": int(sim_end[3]), "sim_resync": int(sim_end[4]), "lowcmd_rejected": int(sim_end[6]),
        "lowstate_rejected": int(ctrl_end[2]), "write_errors": int(ctrl_end[3]) + int(sim_end[7]), **timing(text)})
    must("control_period_p999_ms" in r and "policy_step_max_ms" in r, "no timing report")
    must(np.isfinite([r[k] for k in ("rmse_vx", "rmse_vy", "rmse_wz", "max_tilt_deg")]).all(), "a metric is not finite")
    r["evidence"] = "; ".join(problems)
    r["success"] = not (problems or r["fall"] or r["non_finite"] or r["controller_faults"] or r["unexpected_transitions"])
    return r, {"b": b, "s": s, "c": c, "cmd": cmd, "rl": rl, "ev": ev, "r": r, "joints": joints, "track": track}


def label(c):
    return f"vx {c[0]:g}, wz {c[2]:+g}" if c[2] else f"vx {c[0]:g}, wz 0"


def save(fig, out, name):
    fig.savefig(f"{out}/{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plots_a(data, commands, out, crit, duration):
    def grid(title, ylabel, draw, limit=None):
        fig, ax = plt.subplots(5, 2, figsize=(10, 11), sharex=True)
        for k, a in enumerate(ax.T.flat):  # one panel per command
            if k >= len(commands):
                a.set_visible(False)
                continue
            for n, e in enumerate([e for e in data if e["r"]["command"] == commands[k]]):
                draw(a, e, n == 0)
            a.set_title(label(commands[k]), loc="left", color=INK)
            a.set_xlim(0, duration)
            if limit:
                a.axhline(limit, color=MUTED, lw=1, ls=":")
        next((a for a in ax.T.flat if a.lines), ax[0, 0]).legend(loc="upper right", ncol=3)
        for a in ax[:, 0]:
            a.set_ylabel(ylabel)
        for a in ax[-1]:
            a.set_xlabel("simulation time [s]")
        fig.suptitle(title, x=0.01, ha="left", color=INK)
        fig.tight_layout()
        return fig

    def lin(a, e, first):
        m, t = e["rl"], e["b"]["t"]
        a.plot(t[m], e["b"]["v"][m, 0], color=BLUE, lw=0.5, alpha=0.6, label="vx measured" if first else None)
        a.plot(t[m], e["b"]["v"][m, 1], color=ORANGE, lw=0.5, alpha=0.6, label="vy measured" if first else None)
        if first:
            a.plot(t[m], e["cmd"][m, 0], color=INK, lw=1.2, ls="--", label="vx command", zorder=5)

    def ang(a, e, first):
        m, t = e["rl"], e["b"]["t"]
        a.plot(t[m], e["b"]["wz"][m], color=BLUE, lw=0.5, alpha=0.6, label="wz measured" if first else None)
        if first:
            a.plot(t[m], e["cmd"][m, 2], color=INK, lw=1.2, ls="--", label="wz command", zorder=5)

    def tilt(a, e, first):
        m, t = e["rl"], e["b"]["t"]
        for q, col in (("roll", BLUE), ("pitch", ORANGE)):
            a.plot(t[m], e["b"][q][m], color=col, lw=0.5, alpha=0.6, label=q if first else None)

    save(grid("Linear velocity of the pelvis COM, pelvis frame, unfiltered (all episodes)", "m/s", lin), out, "linear_velocity")
    save(grid("Yaw rate, pelvis frame, unfiltered (all episodes)", "rad/s", ang), out, "angular_velocity")
    save(grid("Base roll and pitch from projected gravity (all episodes)", "deg", tilt), out, "base_tilt")

    fig, ax = plt.subplots(1, 4, figsize=(13, 4), sharey=True)
    y = np.arange(len(commands))[::-1]
    for a, (key, lim, title) in zip(ax, (("rmse_vx", crit["rmse_vx"], "vx RMSE [m/s]"), ("rmse_vy", crit["rmse_vy"], "vy RMSE [m/s]"),
                                        ("rmse_wz", crit["rmse_wz"], "wz RMSE [rad/s]"), ("max_tilt_deg", crit["max_tilt_deg"], "max tilt [deg]"))):
        for k, c in enumerate(commands):
            v = np.array([e["r"][key] for e in data if e["r"]["command"] == c])
            if not len(v):
                continue
            a.barh(y[k], v.mean(), height=0.55, color=BLUE, alpha=0.35)
            a.plot(v, np.full(len(v), y[k]), "o", ms=3, color=BLUE)
        a.axvline(lim, color=INK, lw=1.2, ls="--")
        a.text(lim, len(y) - 0.4, "limit ", ha="right", color=INK)
        a.set_title(title, loc="left", color=INK)
        a.grid(axis="y", visible=False)
    n = [sum(e["r"]["success"] for e in data if e["r"]["command"] == c) for c in commands]
    ax[0].set_yticks(y, [f"{label(c)}   {k}/{sum(e['r']['command'] == c for e in data)} ok" for c, k in zip(commands, n)], color=INK)
    fig.suptitle("Per command: mean (bar) and every episode (dots); t >= 3 s for RMSE, whole episode for tilt", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, out, "rmse_by_command")


def plot_joints(e, out, name, t0):
    fig, ax = plt.subplots(6, 2, figsize=(10, 11), sharex=True)
    s, t = e["s"], e["b"]["t"]
    m = (t >= t0) & (t <= t0 + 2)
    legs = [j for j in e["joints"] if "left_" in j][:6], [j for j in e["joints"] if "right_" in j][:6]
    for col in range(2):
        for a, j in zip(ax[:, col], legs[col]):
            a.plot(t[m], s["qcmd_" + j][m], color=ORANGE, label="target applied by the PD law")
            a.plot(t[m], s["q_" + j][m], color=BLUE, label="measured")
            a.set_title(j, loc="left", color=INK)
    ax[0, 0].legend(loc="upper right", ncol=2)
    ax[-1, 0].set_xlabel("simulation time [s]"), ax[-1, 1].set_xlabel("simulation time [s]")
    for a in ax[:, 0]:
        a.set_ylabel("rad")
    fig.suptitle(f"Leg joint targets and positions, {label(e['r']['command'])}, seed {e['r']['seed']}", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, out, name)


def plot_timing(data, out):
    rows = [e["r"] for e in data]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
    step = np.concatenate([e["c"]["step_ms"] for e in data])
    per = np.concatenate([np.diff(e["c"]["mono_s"]) * 1e3 for e in data])
    age = np.concatenate([e["c"]["state_age_ms"] for e in data])
    for a, v, title in ((ax[0], step, "policy step: observation + ONNX [ms]"), (ax[1], per, "policy period [ms] (nominal 10)"),
                        (ax[2], age, "LowState age at policy step [ms]")):
        a.hist(v, 60, color=BLUE)
        a.set_yscale("log")
        a.set_title(f"{title}\np50 {np.median(v):.3f}, p99.9 {np.quantile(v, 0.999):.3f}, max {v.max():.3f}", loc="left", color=INK)
    ax[0].set_ylabel("policy steps")
    x = np.arange(len(rows))
    for key, col, txt in (("control_period_p50_ms", BLUE, "p50"), ("control_period_p999_ms", ORANGE, "p99.9"), ("control_period_max_ms", AQUA, "max")):
        ax[3].plot(x, [r[key] for r in rows], "o", ms=3, color=col, label=txt)
    ax[3].set_title("control period per episode [ms] (nominal 2)", loc="left", color=INK)
    ax[3].set_xlabel("episode")
    ax[3].legend(ncol=3)
    fig.tight_layout()
    save(fig, out, "timing")


def plot_procedure(e, out):
    s, b, c, r = e["s"], e["b"], e["c"], e["r"]
    t = b["t"]
    fig, ax = plt.subplots(5, 1, figsize=(11, 10), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1, 1]})
    spans, state, begin = [], "IDLE", 0.0
    for name, k in e["ev"]:
        m = re.match(r"(\w+) -> (\w+):", name)
        if m:
            spans.append((state, begin, k * DT))
            state, begin = m[2], k * DT
    spans.append((state, begin, e["ev"][-1][1] * DT))
    for i, (st, a0, a1) in enumerate(spans):
        for a in ax:
            a.axvline(a1, color=MUTED, lw=0.8)
        ax[0].text((a0 + a1) / 2, 1.02, st, ha="center", transform=ax[0].get_xaxis_transform(), color=INK, weight="bold")
    released = t[s["band"] == 0]
    if len(released):
        for a in ax:
            a.axvline(released[0], color=MUTED, lw=1, ls=":")
        ax[0].text(released[0], 0.9, " band released", transform=ax[0].get_xaxis_transform(), color=INK)
    ax[0].plot(t, s["z"], color=BLUE, label="base height [m]")
    band = np.where(s["band"] > 0, s["band_length"], np.nan)
    ax[0].plot(t, band, color=ORANGE, label="band length [m]")
    ax[1].plot(t, s["f_left"], color=BLUE, lw=0.7, label="left foot [N]")
    ax[1].plot(t, s["f_right"], color=ORANGE, lw=0.7, label="right foot [N]")
    ax[1].set_ylim(-20, 800)
    ax[2].plot(t, b["tilt"], color=BLUE, label="tilt [deg]")
    ax[2].axhline(PROTO["criteria"]["max_tilt_deg"], color=INK, lw=1, ls="--", label="limit during RL")
    m = e["rl"]
    ax[3].plot(t[m], b["v"][m, 0], color=BLUE, lw=0.8, label="vx measured [m/s]")
    ax[3].plot(t[m], e["cmd"][m, 0], color=INK, ls="--", label="command")
    ax[4].plot(t[m], b["wz"][m], color=BLUE, lw=0.8, label="wz measured [rad/s]")
    ax[4].plot(t[m], e["cmd"][m, 2], color=INK, ls="--", label="command")
    for a in ax:
        a.legend(loc="upper left", ncol=2)
    ax[-1].set_xlabel("simulation time [s]")
    fig.suptitle(f"Deployment procedure, {label(r['command'])} (the robot sinks to the floor after the user stop: damping does not hold it up)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, out, "procedure_" + r["episode"])


def saturation(rows):
    top = {}
    for r in rows:
        for j, x in r["saturated"].items():
            top[j] = max(top.get(j, 0), x)
    return ", ".join(f"{j} {100 * x:.1f} %" for j, x in sorted(top.items(), key=lambda i: -i[1])[:6]) or "never"


def verdict(rows, crit, expected):
    def worst(k):  # an episode without a finite value counts as infinitely bad
        v = [r.get(k, np.inf) for r in rows] or [np.inf]
        return max(x if np.isfinite(x) else np.inf for x in v)

    total = lambda k: sum(r.get(k, 1) for r in rows)
    rate = sum(r["success"] for r in rows) / expected
    v = [("Planned episodes with complete evidence", f"{sum(not r['evidence'] for r in rows)}/{expected}", str(expected), all(not r["evidence"] for r in rows)), ("Episode success rate", f"{100 * rate:.1f} % ({sum(r['success'] for r in rows)}/{expected})", f"{100 * crit['success_rate']:.0f} %", rate >= crit["success_rate"])]
    for k, n, u in (("rmse_vx", "vx RMSE, worst episode", "m/s"), ("rmse_vy", "vy RMSE, worst episode", "m/s"), ("rmse_wz", "wz RMSE, worst episode", "rad/s"), ("max_tilt_deg", "Maximum base tilt", "deg")):
        v.append((n, f"{worst(k):.3f} {u}", f"<= {crit[k]:g} {u}", worst(k) <= crit[k]))
    for k, n in (("non_finite", "NaN/Inf"), ("controller_faults", "Controller faults"), ("unexpected_transitions", "Episodes with an unexpected FSM sequence")):
        v.append((n, str(total(k)), "0", total(k) == 0))
    return v


def main():
    global PROTO, EFFORT, Q0, INIT_NAMES
    run, out = sys.argv[1], sys.argv[2]
    meta = json.load(open(run + "/run.json"))
    PROTO, phase = meta["protocol"], meta["phase"]
    # the run must have used the same protocol, model and configuration files that this evaluation reads
    protocol = sys.argv[3] if len(sys.argv) > 3 else "config/validation/dep009_protocol.json"
    if PROTO != json.load(open(os.path.join(ROOT, protocol))):
        sys.exit("the run used another protocol")
    for f in ("config/g1_23dof_p01.yaml", "config/validation/dep009_init.csv", "sim/model/g1_23dof.xml", "sim/model/scene.xml"):
        if hashlib.sha256(open(f"{ROOT}/{f}", "rb").read()).hexdigest() != meta["sha256"][f]:
            sys.exit(f"{f} differs from the run")
    os.makedirs(out)  # must not exist: reports are never overwritten
    proto, crit = PROTO["phase_" + phase.lower()], PROTO["criteria"]
    cfg = open(ROOT + "/config/g1_23dof_p01.yaml").read()
    found = re.findall(r"- \{name: (\w+), slot: \d+, q_default: ([-\d.e]+), .*?effort: ([\d.]+)", cfg)
    assert len(found) == 23
    Q0, EFFORT = {n: float(q) for n, q, _ in found}, {n: float(x) for n, _, x in found}
    rows, data = [], []
    table = list(csv.reader(open(ROOT + "/config/validation/dep009_init.csv")))
    INIT_NAMES, table = table[0][1:], [[float(x) for x in r[1:]] for r in table[1:]]
    for k, command in enumerate(proto["commands"]):  # the plan decides which episodes exist, not the directory
        for seed in range(proto["repeats"]):
            r, e = evaluate(f"{run}/c{k:02d}_s{seed:02d}", phase, proto, command, seed, table[seed])
            rows.append(r)
            if e:
                data.append(e)
    expected = len(proto["commands"]) * proto["repeats"]
    unplanned = {os.path.basename(d) for d in glob.glob(run + "/c*_s*")} - {r["episode"] for r in rows}
    if unplanned:
        sys.exit(f"unplanned episode directories: {sorted(unplanned)}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out + "/episodes.csv", "w") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        fmt = lambda x: f"{x:.6g}" if isinstance(x, (float, np.floating)) else [round(float(y), 3) for y in x] if isinstance(x, list) else x
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    v = verdict(rows, crit, expected)
    ok = all(x[3] for x in v) and not meta["dirty"]
    L = [f"# DEP-009 phase {phase}: {'PASS' if ok else 'EXPLORATION, NOT A RESULT' if meta['dirty'] else 'FAIL'}", "",
         f"Run `{os.path.basename(os.path.abspath(run))}`, commit `{meta['commit'][:12]}`{' + UNCOMMITTED CHANGES (exploration, not a result)' if meta['dirty'] else ''}, started {meta['started']}, "
         f"protocol `{protocol}`, generated by `tools/validation/analyze_sim2sim.py`.", "",
         "| Criterion | Result | Limit | |", "|---|---|---|---|"] + [f"| {a} | {b} | {c} | {'PASS' if k else 'FAIL'} |" for a, b, c, k in v] + [""]
    L += ["Mean ± standard deviation (worst) over the episodes of each command. RMSE is of raw 100 Hz samples against the command"
          + (" for 3 s <= t <= 20 s; full = 0-20 s." if phase == "A" else ", from 3 s after the first to the last policy step that used the complete command; full = without the 3 s."), "",
          "| Command | Success | vx RMSE | vy RMSE | wz RMSE | vx RMSE full | vy RMSE full | wz RMSE full | Max tilt [deg] | Mean vx | Mean vy | Mean wz |", "|" + "---|" * 12]
    for c in proto["commands"]:
        g = [r for r in rows if r["command"] == c]
        have = [r for r in g if "rmse_vx" in r]
        cell = lambda k, n=3: "{:.{n}f} ± {:.{n}f} ({:.{n}f})".format(np.mean([r[k] for r in have]), np.std([r[k] for r in have], ddof=1 if len(have) > 1 else 0), max(r[k] for r in have), n=n)
        mean = lambda k: "{:+.3f}".format(np.mean([r[k] for r in have]))
        if have:
            L.append(f"| {label(c)} | {sum(r['success'] for r in g)}/{len(g)} | " + " | ".join(cell(k) for k in ("rmse_vx", "rmse_vy", "rmse_wz", "rmse_vx_full", "rmse_vy_full", "rmse_wz_full")) + f" | {cell('max_tilt_deg', 1)} | {mean('mean_vx')} | {mean('mean_vy')} | {mean('mean_wz')} |")
    have = [r for r in rows if "rmse_vx" in r]
    if have:
        w = lambda k: max(r[k] for r in have)
        L += ["", "Other observations (no criterion):",
              f"- Lowest base height during RL {min(r['min_height_m'] for r in have):.3f} m; largest net force on a non-ankle body {w('max_non_ankle_contact_n'):.1f} N; torque at the effort limit (largest share of the 100 Hz samples of one episode): {saturation(have)}.",
              f"- Control period: largest p99.9 {w('control_period_p999_ms'):.2f} ms, max {w('control_period_max_ms'):.2f} ms. Policy step (observation + ONNX) max {w('inference_max_ms'):.2f} ms. LowState age at the policy step max {w('state_age_max_ms'):.2f} ms.",
              f"- Delay from the state a target was computed from to the state it was applied to: median {np.median([r['target_delay_p50_ms'] for r in have]):.0f} ms, max {w('target_delay_max_ms'):.0f} ms.",
              f"- Simulator: rate {min(r['sim_hz'] for r in have):.1f}-{w('sim_hz'):.1f} Hz, late cycles {sum(r['sim_late'] for r in have)}, re-synchronisations {sum(r['sim_resync'] for r in have)}. Rejected messages: LowCmd {sum(r['lowcmd_rejected'] for r in have)}, LowState {sum(r['lowstate_rejected'] for r in have)}; write errors {sum(r['write_errors'] for r in have)}."]
    if phase == "B":
        L += ["", "| Episode | Command | FixStand end: max joint error [rad] | Foot forces before RL [N] | Tilt before RL [deg] | Band released after RL entry [s] |", "|---|---|---|---|---|---|"]
        L += [f"| {r['episode']} | {label(r['command'])} | {r['fixstand_end_max_joint_error_rad']:.3f} | {r['foot_forces_before_rl_n'][0]:.0f} / {r['foot_forces_before_rl_n'][1]:.0f} | {r['tilt_before_rl_deg']:.1f} | {r['band_released_s_after_rl']:.2f} |" for r in have if r["band_released_s_after_rl"] is not None]
    bad = [r for r in rows if not r["success"]]
    if bad:
        L += ["", "Failed episodes:"] + [f"- {r['episode']} ({label(r['command'])}): fall {r.get('fall')} at {r.get('fall_time_s')} s; faults: {r.get('fault_events')}; evidence: {r['evidence'] or 'complete'}" for r in bad]
    open(out + "/REPORT.md", "w").write("\n".join(L) + "\n")
    if data:
        plot_timing(data, out)
        if phase == "A":
            plots_a(data, proto["commands"], out, crit, proto["duration_s"])
            worst = max((e for e in data if e["r"]["command"][0] >= 1.5), key=lambda e: e["r"]["rmse_vx"], default=data[0])
            plot_joints(worst, out, "joint_tracking", 10.0)
        else:
            for e in data:
                plot_procedure(e, out)
            plot_joints(data[0], out, "joint_tracking", data[0]["b"]["t"][data[0]["track"]][0])
    print("\n".join(L[:15]))
    sys.exit(0 if ok else 1)


main()
