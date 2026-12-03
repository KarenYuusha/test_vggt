"""Section 32: the pre-registered one-shot test on Argoverse 2 (outdoor driving, a domain no setting was chosen on) of
the scale router A3mR (fixed in section 31.5 on dev) against all eight official DA3-G settings.

    python pilot/analyze_t32.py [pilot/kaggle_out]         # the test (kernels t32-*, re-runs t32r-*)
    python pilot/analyze_t32.py --dev [pilot/kaggle_out]   # self-test on the burned KITTI windows (t30 + d31 + d31b)
    python pilot/analyze_t32.py --dev29 [pilot/kaggle_out] # self-test of the A3m branch on burned Replica/ICL (t29 + d31b)

Set (fixed in proposal 31.3 before any model ran on it): V = av2:0..23 (24 rule-fixed logs of the Argoverse 2 Sensor
validation split, ring_front_center, tfvggt.datasets.av2), N in {50, 100} -> 48 cells. Same kernel per log, T4.
Officials: first, sb, mid, ssr (camera decoder), ray, ray-sb, ray-mid, ray-ssr (use_ray_pose, pooled solve -rayp8).
Ours, offline from saved poses with mref (code frozen before the test):
  A3m  = ext:da3g-h16-rayp8-mrefmid-aux88.25.75-vr-wv-tau1-medall (kernel, unchanged since 29.3);
  Pi3X = ext:pi3x-lm (kernel; the authors' Pi3X with an exact low-memory head, 31.4);
  A3mR = mref.scale_route(A3m's members, Pi3X, T=20, mix=False): Pi3X alone when its metric trajectory extent
         (largest camera distance from frame 0) > 20 m, else A3m's own fusion; time = Pi3X (+ A3m when routed to A3m);
  A3mX = mref.cross_family(A3m's members, Pi3X, s=2) (31.4 design, failed the 31.4 dev safety rule on Replica/ICL;
         tested here as a secondary only); time = A3m + Pi3X.
Hypotheses (one-sided Wilcoxon on per-cell AUC@30 differences; a comparison holds when mean > 0 and p < 0.05):
  H94 (primary, intersection-union) V: A3mR > every one of the 8 officials;
  secondary, Holm-adjusted together: H95 V: AUC@5 A3mR > every official (largest of its eight p);  H96 V: A3mR >
  every official at N = 50 and at N = 100 (largest of 16 p);  H97 V: A3mR > A3m;  H98 V: A3mX > A3m;
  criteria: H99 V: the route equals the ground-truth scale class (GT extent > 20 m) on >= 90% of cells;
  H100 V: at most 15% of cells with A3mR - mid < -1;  H101 V (replication of H74 outdoors): A3m > every official.
No cell is excluded: a crashed or download-failed cell is re-run once (t32r-*) with the same code and settings."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_mt as A  # noqa: E402
import analyze_t28 as B  # noqa: E402
import analyze_t29 as T9  # noqa: E402
import analyze_t30 as T0  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

OFFICIAL = B.OFFICIAL
A3M = T9.OURS["A3m"]
PI3X = "ext:pi3x-lm"
DERIVED = ("A3mX", "A3mR")
V = [f"av2:{k}" for k in range(24)]
NS = (50, 100)
REF = "mid"
PRIMARY = "A3mR"
BAD_LIMIT = 0.15
T_ROUTE, S_MIX = 20.0, 2.0
assert len(OFFICIAL) == 8 and len(V) == 24
ROUTE = {}


def extent(c2w):
    return float(np.linalg.norm(c2w[:, :3, 3] - c2w[0, :3, 3], axis=1).max())


def table(by, seqs, pi3x_cfgs):
    import mixres_pilot as mp
    import mref
    from analyze_arb import w2c44
    res = {}
    for k, ex in by.items():
        if k[0] not in seqs:
            continue
        row = {n: (ex[c]["auc30"], ex[c]["auc5"], ex[c]["time"]) for n, c in OFFICIAL.items() if c in ex}
        r = ex.get(A3M)
        px = next((ex[c] for c in pi3x_cfgs if c in ex), None)
        if r:
            row["A3m"] = (r["auc30"], r["auc5"], r["time"])
        if px:
            row["Pi3X"] = (px["auc30"], px["auc5"], px["time"])
        if r and px and "w2c_all" in r.get("mref", {}) and "gt_c2w" in r and "w2c" in px:
            W = [np.linalg.inv(w2c44(w)) for w in r["mref"]["w2c_all"]]
            gt = w2c44(r["gt_c2w"])
            gp = w2c44(px["gt_c2w"])
            assert np.allclose(gp[:, :3, 3] - gp[0, :3, 3], gt[:, :3, 3] - gt[0, :3, 3], atol=1e-3), k
            X = np.linalg.inv(w2c44(px["w2c"]))
            fx, _ = mref.cross_family(W, X, s=S_MIX)
            m = mp.pose_metrics_multi(np.linalg.inv(fx), gt)
            row["A3mX"] = (m["auc30"], m["auc5"], r["time"] + px["time"])
            fr, info = mref.scale_route(W, X, T=T_ROUTE, s=S_MIX, mix=False)
            m = mp.pose_metrics_multi(np.linalg.inv(fr), gt)
            routed = info["route"] == "pi3x"
            # routed to A3m: the output IS the A3m kernel's (an offline re-fusion differs by fp noise, <= 0.03 AUC@30)
            row["A3mR"] = (m["auc30"], m["auc5"], px["time"]) if routed else (r["auc30"], r["auc5"], px["time"] + r["time"])
            ROUTE[k] = (routed, info["extent"], extent(gt), 0.0 if routed else m["auc30"] - r["auc30"])
        res[k] = row
    return res


def report(by, seqs, pi3x_cfgs):
    names = [*OFFICIAL, "A3m", "Pi3X", *DERIVED]
    res = table(by, set(seqs), pi3x_cfgs)
    want = [(s, N) for s in seqs for N in NS]
    miss = [(s, N, n) for s, N in want for n in [*OFFICIAL, "A3m", "Pi3X"] if n not in res.get((s, N), {})]
    print(f"\n## {len(seqs)} sequences, {sum(1 for k in want if k in res)}/{len(want)} cells with rows; "
          f"missing (seq, N, setting): {len(miss)}", miss[:12])
    print("### per N: setting  n  AUC@30  AUC@5  time(s)")
    for N in NS:
        print(f"N={N}")
        for n in names:
            v = np.array([res[k][n] for k in res if k[1] == N and n in res[k]])
            if len(v):
                print(f"  {n:8s} {len(v):3d}  {v[:, 0].mean():6.2f}  {v[:, 1].mean():6.2f}  {v[:, 2].mean():7.1f}")
    print("### ours vs every official setting (AUC@30; speed = official time / ours)")
    for o in ("A3mR", "A3mX", "A3m", "Pi3X"):
        for b in OFFICIAL:
            c = A.compare(res, o, b)
            if c["n"]:
                print(A.line(f"{o} vs {b}", c))
    for a, b in (("A3mX", "A3m"), ("A3mR", "A3m"), ("A3mR", "Pi3X"), ("A3mX", "Pi3X")):
        c = A.compare(res, a, b)
        if c["n"]:
            print(A.line(f"{a} vs {b}", c))
    c = A.compare(res, PRIMARY, REF)
    if c["n"]:
        i = np.argsort(c["d"])
        print(f"  worst cells {PRIMARY} vs {REF}:",
              [(f"{c['ks'][j][0]} N={c['ks'][j][1]}", round(float(c["d"][j]), 2)) for j in i[:6]])
    ks = [k for k in res if k in ROUTE]
    if ks:
        e = np.array([ROUTE[k][1] for k in ks])
        g = np.array([ROUTE[k][2] for k in ks])
        print(f"  route Pi3X on {np.mean([ROUTE[k][0] for k in ks]):.0%} of {len(ks)} cells; Pi3X extent (m) min "
              f"{e.min():.1f} med {np.median(e):.1f} max {e.max():.1f}; GT extent (m) min {g.min():.1f} med "
              f"{np.median(g):.1f} max {g.max():.1f}; A3m branch == A3m kernel: max |dAUC30| "
              f"{max(abs(ROUTE[k][3]) for k in ks):.3f}")
    T0.depth_table(by, set(seqs)) if hasattr(T0, "depth_table") else None
    return res


def hypotheses(res):
    verdict = {}
    ok94, p94, cs = T9.iut(res, PRIMARY, OFFICIAL)
    verdict["H94"] = bool(ok94)
    print("\n## pre-registered hypotheses")
    print(f"  H94 (primary, IUT) V: {PRIMARY} > all 8 officials -> {'TRUE' if ok94 else 'FALSE'} (largest p {p94:.2g})")
    for o, c in cs.items():
        print("     " + A.line(f"{PRIMARY} vs {o}", c))
    cs95 = {o: A.compare(res, PRIMARY, o, metric=1) for o in OFFICIAL}
    p95 = max((c["p"] if c["n"] and c["mean"] > 0 else 1.0) for c in cs95.values())
    perN = {N: T9.iut({k: v for k, v in res.items() if k[1] == N}, PRIMARY, OFFICIAL) for N in NS}
    p96 = max(v[1] for v in perN.values())
    c97 = A.compare(res, PRIMARY, "A3m")
    p97 = c97["p"] if c97["n"] and c97["mean"] > 0 else 1.0
    c98 = A.compare(res, "A3mX", "A3m")
    p98 = c98["p"] if c98["n"] and c98["mean"] > 0 else 1.0
    ps = {"H95": p95, "H96": p96, "H97": p97, "H98": p98}
    adj = dict(zip(ps, A.holm(np.nan_to_num(np.array(list(ps.values()), dtype=float), nan=1.0))))
    allpos = lambda cc: all(c["n"] and c["mean"] > 0 for c in cc.values())  # noqa: E731
    verdict["H95"] = bool(allpos(cs95) and adj["H95"] < 0.05)
    verdict["H96"] = bool(all(allpos(v[2]) for v in perN.values()) and adj["H96"] < 0.05)
    verdict["H97"] = bool(c97["n"] and c97["mean"] > 0 and adj["H97"] < 0.05)
    verdict["H98"] = bool(c98["n"] and c98["mean"] > 0 and adj["H98"] < 0.05)
    print(f"  H95 V: AUC@5 {PRIMARY} > all 8 officials: largest p {p95:.2g}, Holm p {adj['H95']:.2g} -> "
          f"{'TRUE' if verdict['H95'] else 'FALSE'}")
    for o, c in cs95.items():
        print("     " + A.line(f"AUC@5 {PRIMARY} vs {o}", c))
    print(f"  H96 V: {PRIMARY} > all 8 officials at each N: " + "; ".join(
        f"N={N} largest p {v[1]:.2g}" for N, v in perN.items())
        + f"; Holm p {adj['H96']:.2g} -> {'TRUE' if verdict['H96'] else 'FALSE'}")
    print(f"  H97 V: " + A.line(f"{PRIMARY} vs A3m", c97).strip() + f"; Holm p {adj['H97']:.2g} -> "
          f"{'TRUE' if verdict['H97'] else 'FALSE'}")
    print("  H98 V: " + A.line("A3mX vs A3m", c98).strip() + f"; Holm p {adj['H98']:.2g} -> "
          f"{'TRUE' if verdict['H98'] else 'FALSE'}")
    ks = [k for k in res if k in ROUTE]
    agree = [ROUTE[k][0] == (ROUTE[k][2] > T_ROUTE) for k in ks]
    verdict["H99"] = bool(ks and np.mean(agree) >= 0.90)
    print(f"  H99 V: route == GT scale class on {sum(agree)}/{len(ks)} cells (>= 90%) -> "
          f"{'TRUE' if verdict['H99'] else 'FALSE'}")
    c = A.compare(res, PRIMARY, REF)
    lim = int(np.floor(BAD_LIMIT * c["n"]))
    verdict["H100"] = bool(c["n"] and c["n_bad"] <= lim)
    print(f"  H100 V: cells with {PRIMARY} - {REF} < -1: {c['n_bad']}/{c['n']} (limit {lim}) -> "
          f"{'TRUE' if verdict['H100'] else 'FALSE'}")
    ok101, p101, cs101 = T9.iut(res, "A3m", OFFICIAL)
    verdict["H101"] = bool(ok101)
    print(f"  H101 V: A3m > all 8 officials -> {'TRUE' if ok101 else 'FALSE'} (largest p {p101:.2g})")
    return verdict


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = Path(args[0]) if args else HERE / "kaggle_out"
    if "--dev" in sys.argv:  # self-test on burned KITTI: t30 rows + Pi3X from d31 (N=50, authors' path) / d31b (-lm)
        by = A.load(root, ("t30-", "t30r-", "d31-", "d31b-"))
        res = report(by, T0.K, (PI3X, "ext:pi3x"))
    elif "--dev29" in sys.argv:  # A3m branch: burned Replica/ICL, t29 rows + Pi3X-lm from d31b
        by = A.load(root, ("t29-", "t29r-", "d31b-"))
        res = report(by, T9.SETS["T"], (PI3X,))
    else:
        by = A.load(root, ("t32-", "t32r-"))  # t32r = re-run of crashed / download-failed cells, if any
        res = report(by, V, (PI3X,))
    return hypotheses(res)


if __name__ == "__main__":
    print("verdicts:", main())
