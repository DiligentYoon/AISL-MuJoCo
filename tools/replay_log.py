"""Checks a `g1_ctrl --log` file without any of the C++ code: rebuilds every observation from the logged raw state
(numpy), runs the ONNX file with Python ONNX Runtime and compares actions and targets.
Usage: python3 -I tools/replay_log.py LOG.csv [config.yaml]      (needs numpy, PyYAML, onnxruntime)"""
import csv, gzip, os, sys
try:
    import numpy as np, onnxruntime, yaml
except ImportError as e:
    print(f"NOT RUN: {e}")
    sys.exit(77)  # ctest: skipped

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    config = sys.argv[2] if len(sys.argv) > 2 else ROOT + "/config/g1_23dof_p01.yaml"
    cfg = yaml.safe_load(open(config))
    pol, joints = cfg["policy"], cfg["joints"]
    names = [j["name"] for j in joints]
    onnx = os.path.join(os.path.dirname(config), pol["onnx"])  # an absolute path stays as it is
    try:
        data = open(onnx, "rb").read()
    except FileNotFoundError:
        if len(sys.argv) > 2:  # a configuration named by the user must be complete
            raise
        print(f"NOT RUN: {onnx} is missing (docs/user-guide.md, section 2)")
        sys.exit(77)
    net = onnxruntime.InferenceSession(data, providers=["CPUExecutionProvider"])
    rows = list(csv.DictReader((gzip.open if sys.argv[1].endswith(".gz") else open)(sys.argv[1], "rt")))
    assert rows, "empty log"
    col = lambda ks: np.array([[float(r[k]) for k in ks] for r in rows], np.float32)
    quat, gyro, cmd = col(["qw", "qx", "qy", "qz"]).astype(float), col(["gx", "gy", "gz"]), col(["vx", "vy", "wz"])
    q, dq, target = (col([p + n for n in names]) for p in ("q_", "dq_", "target_"))
    action = col([f"action_{i}" for i in range(23)])
    q0 = np.array([j["q_default"] for j in joints], np.float32)
    w, x, y, z = (quat / np.linalg.norm(quat, axis=1, keepdims=True)).T
    grav = np.stack([-2 * (x * z - w * y), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1], 1)
    arm, leg = ([names.index(n) for n in pol["order"][a]] for a in ("arm", "leg"))
    if not all(np.isfinite(v).all() for v in (quat, gyro, cmd, q, dq, target, action)):
        sys.exit("non-finite value in the log: FAIL")
    period, depth, scale = round(pol["phase_period_s"] / cfg["timing"]["policy_dt"]), pol["history"], pol["action_scale"]
    ea = et = 0.0
    epoch = None
    for k, r in enumerate(rows):
        if r["epoch"] != epoch:
            epoch, n, prev = r["epoch"], 0, np.zeros(23, np.float32)  # n: phase step
            hist = [np.zeros((depth, 44), np.float32), np.zeros((depth, 47), np.float32)]
        ang = 2 * np.pi * n / period
        moving = 0.0 if not np.any(cmd[k]) else 1.0  # a stop command (vx = vy = wz = 0) masks sin and cos to 0
        obs = []
        for i, (ids, part) in enumerate(((arm, prev[:11]), (leg, prev[11:]))):
            f = np.concatenate([gyro[k], grav[k], cmd[k], [moving * np.sin(ang), moving * np.cos(ang)], q[k, ids] - q0[ids], dq[k, ids], part]).astype(np.float32)
            obs += [f, hist[i].ravel()]
            hist[i] = np.vstack([hist[i][1:], f])
        a = net.run(None, {pol["input"]: np.concatenate(obs)[None]})[0][0]
        if not np.isfinite(a).all():
            sys.exit("non-finite action recomputed: FAIL")
        ea = max(ea, float(np.abs(a - action[k]).max()))
        et = max(et, float(np.abs(q0[arm + leg] + scale * action[k] - target[k, arm + leg]).max()))
        prev, n = action[k], (n + 1) % period if moving else 0  # the phase is held at 0 during a stop
    ok = ea <= 1e-4 and et <= 1e-6
    print(f"{len(rows)} policy steps: max action error {ea:.2e} (limit 1e-4), max target error {et:.2e} rad (limit 1e-6): {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


main()
