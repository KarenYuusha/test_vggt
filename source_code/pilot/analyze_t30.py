"""Section 30: the pre-registered one-shot test on KITTI odometry (outdoor driving, a new domain) of the frozen A3m and
of its translation-aware fusion A3mt against all eight official DA3-G settings.

    python pilot/analyze_t30.py [pilot/kaggle_out]

Set (fixed in proposal 30.2 before any model ran on it): K = the 21 rule-fixed windows of KITTI odometry sequences
00-10 (kitti:<seq>/<k>, 200 consecutive frames each, tfvggt.datasets.kitti.windows), N in {50, 100} -> 42 cells. Same
kernel per window, T4.
Officials: first, sb, mid, ssr (camera decoder), ray, ray-sb, ray-mid, ray-ssr (use_ray_pose, pooled solve -rayp8).
Ours (A3m frozen since section 29.3):
  A3m  = ext:da3g-h16-rayp8-mrefmid-aux88.25.75-vr-wv-tau1-medall (kernel);
  A3mt = A3m's six saved members fused with mref.consensus(dis="auc", soft=1) = config suffix -ta (offline; kernel ==
         offline verified; time = A3m's);
  A3mg = section 29.4 scale-free early exit, TH 0.0043, offline from A3m's members (time = ray-mid's on exit).
Hypotheses (one-sided Wilcoxon on per-cell AUC@30 differences; a comparison holds when mean > 0 and p < 0.05):
  H86 (primary, intersection-union) K: A3m > every one of the 8 officials;
  secondary, Holm-adjusted together: H87 K: A3mt > every official (largest of its eight p);  H88 K: AUC@5 A3m >
  ray-mid;  H89 K: A3mg > every official (largest p);  H90 K: A3m > ray-mid at N = 50 and at N = 100 (larger p);
  criteria: H91 K: at most 15% of cells with A3m - ray-mid < -1;  H92 K: #cells(A3mt - ray-mid < -1) <=
  #cells(A3m - ray-mid < -1);  H93 K: mean(A3mt - A3m) >= -0.20 (A3mt does not cost accuracy)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_mt as A  # noqa: E402
import analyze_t28 as B  # noqa: E402
import analyze_t29 as T9  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

OFFICIAL = B.OFFICIAL
OURS = {"A3m": T9.OURS["A3m"]}
DERIVED = ("A3mt", "A3mg")
LENS = (4541, 1101, 4661, 801, 271, 2761, 1101, 1101, 4071, 1591, 1201)  # poses per sequence 00-10
K = [f"kitti:{s:02d}/{k}" for s, L in enumerate(LENS) for k in range(2 if L >= 600 else 1)]
SETS = {"K": K}
NS = (50, 100)
REF = "ray-mid"
PRIMARY = "A3m"
BAD_LIMIT = 0.15
GATE_TH = 0.0043
assert len(K) == 21 and len(OFFICIAL) == 8
EXITS = {}


def derived(row, r, rm):
    """A3mt / A3mg rows from A3m's saved members"""
    import mixres_pilot as mp
    import mref
    from analyze_arb import w2c44
    W = [np.linalg.inv(w2c44(w)) for w in r["mref"]["w2c_all"]]
    gt = w2c44(r["gt_c2w"])
    fz, _ = mref.consensus(W, 1.0, cand=range(1, 6, 2), pairs=[(0, 1), (2, 3), (4, 5)], med="all", dis="auc", soft=1.0)
    m = mp.pose_metrics_multi(np.linalg.inv(fz), gt)
    row["A3mt"] = (m["auc30"], m["auc5"], r["time"])
    ex = bool(T9.gate_stat(W) <= GATE_TH)
    m0 = mp.pose_metrics_multi(np.linalg.inv(W[1]), gt)
    row["A3mg"] = (m0["auc30"], m0["auc5"], rm["time"]) if ex else (r["auc30"], r["auc5"], r["time"])
    return ex


def table(by, seqs):
    cfg = {**OFFICIAL, **OURS}
    res = {k: {n: (ex[c]["auc30"], ex[c]["auc5"], ex[c]["time"]) for n, c in cfg.items() if c in ex}
           for k, ex in by.items() if k[0] in seqs}
    for k, row in res.items():
        r, rm = by[k].get(OURS["A3m"]), by[k].get(OFFICIAL["ray-mid"])
        if r and rm and "w2c_all" in r.get("mref", {}) and "gt_c2w" in r:
            EXITS[k] = derived(row, r, rm)
    return res


def depth_table(by, seqs):
    """exploratory: AbsRel against the projected LiDAR (sparse) per setting"""
    cfg = {**OFFICIAL, **OURS}
    print("### depth AbsRel vs LiDAR (exploratory), mean over cells")
    for n, c in cfg.items():
        v = [ex[c]["absrel"] for k, ex in by.items() if k[0] in seqs and c in ex and "absrel" in ex[c]]
        if v:
            print(f"  {n:8s} {len(v):3d}  {np.mean(v):.4f}")


def report(by):
    names = [*OFFICIAL, *OURS, *DERIVED]
    out = {}
    for sname, seqs in SETS.items():
        res = table(by, set(seqs))
        want = [(s, N) for s in seqs for N in NS]
        miss = [(s, N, n) for s, N in want for n in [*OFFICIAL, *OURS] if n not in res.get((s, N), {})]
        print(f"\n## set {sname}: {len(seqs)} windows, {sum(1 for k in want if k in res)}/{len(want)} cells with rows; "
              f"missing (seq, N, setting): {len(miss)}", miss[:12])
        print("### per N: setting  n  AUC@30  AUC@5  time(s)")
        for N in NS:
            print(f"N={N}")
            for n in names:
                v = np.array([res[k][n] for k in res if k[1] == N and n in res[k]])
                if len(v):
                    print(f"  {n:8s} {len(v):3d}  {v[:, 0].mean():6.2f}  {v[:, 1].mean():6.2f}  {v[:, 2].mean():7.1f}")
        print("### ours vs every official setting (AUC@30; speed = official time / ours)")
        for o in (PRIMARY, *DERIVED):
            for b in OFFICIAL:
                c = A.compare(res, o, b)
                if c["n"]:
                    print(A.line(f"{o} vs {b}", c))
        for a, b in (("A3mt", "A3m"), ("A3mg", "A3m")):
            c = A.compare(res, a, b)
            if c["n"]:
                print(A.line(f"{a} vs {b}", c))
        for o in (PRIMARY, "A3mt"):
            c = A.compare(res, o, REF)
            if c["n"]:
                i = np.argsort(c["d"])
                print(f"  worst cells {o} vs {REF}:",
                      [(f"{c['ks'][j][0]} N={c['ks'][j][1]}", round(float(c["d"][j]), 2)) for j in i[:6]])
        ks = [k for k in res if k in EXITS]
        print(f"  A3mg exit rate {np.mean([EXITS[k] for k in ks]) if ks else np.nan:.0%} over {len(ks)} cells")
        depth_table(by, set(seqs))
        out[sname] = res
    return out


def hypotheses(out):
    Kr = out["K"]
    verdict = {}
    ok86, p86, cs = T9.iut(Kr, PRIMARY)
    verdict["H86"] = bool(ok86)
    print("\n## pre-registered hypotheses")
    print(f"  H86 (primary, IUT) K: {PRIMARY} > all 8 officials -> {'TRUE' if ok86 else 'FALSE'} (largest p {p86:.2g})")
    for o, c in cs.items():
        print("     " + A.line(f"{PRIMARY} vs {o}", c))
    _, p87, cs87 = T9.iut(Kr, "A3mt")
    _, p89, cs89 = T9.iut(Kr, "A3mg")
    c88 = A.compare(Kr, PRIMARY, REF, metric=1)
    perN = {N: A.compare({k: v for k, v in Kr.items() if k[1] == N}, PRIMARY, REF) for N in NS}
    p88 = c88["p"] if c88["n"] and c88["mean"] > 0 else 1.0
    p90 = max((c["p"] if c["n"] and c["mean"] > 0 else 1.0) for c in perN.values())
    ps = {"H87": p87, "H88": p88, "H89": p89, "H90": p90}
    adj = dict(zip(ps, A.holm(np.nan_to_num(np.array(list(ps.values()), dtype=float), nan=1.0))))
    allpos = lambda cc: all(c["n"] and c["mean"] > 0 for c in cc.values())  # noqa: E731
    verdict["H87"] = bool(allpos(cs87) and adj["H87"] < 0.05)
    verdict["H88"] = bool(c88["n"] and c88["mean"] > 0 and adj["H88"] < 0.05)
    verdict["H89"] = bool(allpos(cs89) and adj["H89"] < 0.05)
    verdict["H90"] = bool(all(c["n"] and c["mean"] > 0 for c in perN.values()) and adj["H90"] < 0.05)
    print(f"  H87 K: A3mt > all 8 officials: largest p {p87:.2g}, Holm p {adj['H87']:.2g} -> "
          f"{'TRUE' if verdict['H87'] else 'FALSE'}")
    for o, c in cs87.items():
        print("     " + A.line(f"A3mt vs {o}", c))
    print(f"  H88 K: AUC@5 {PRIMARY} > {REF}: n={c88['n']} mean {c88['mean']:+.2f} med {c88['med']:+.2f} wins "
          f"{c88['wins']}/{c88['n']} p {c88['p']:.2g}, Holm p {adj['H88']:.2g} -> {'TRUE' if verdict['H88'] else 'FALSE'}")
    print(f"  H89 K: A3mg > all 8 officials: largest p {p89:.2g}, Holm p {adj['H89']:.2g} -> "
          f"{'TRUE' if verdict['H89'] else 'FALSE'}")
    for o, c in cs89.items():
        print("     " + A.line(f"A3mg vs {o}", c))
    print(f"  H90 K: {PRIMARY} > {REF} at each N: " + "; ".join(
        f"N={N} mean {c['mean']:+.2f} p {c['p']:.2g}" for N, c in perN.items())
        + f"; Holm p {adj['H90']:.2g} -> {'TRUE' if verdict['H90'] else 'FALSE'}")
    c = A.compare(Kr, PRIMARY, REF)
    ct = A.compare(Kr, "A3mt", REF)
    lim = int(np.floor(BAD_LIMIT * c["n"]))
    verdict["H91"] = bool(c["n"] and c["n_bad"] <= lim)
    verdict["H92"] = bool(c["n"] and ct["n"] == c["n"] and ct["n_bad"] <= c["n_bad"])
    print(f"  H91 K: cells with {PRIMARY} - {REF} < -1: {c['n_bad']}/{c['n']} (limit {lim}) -> "
          f"{'TRUE' if verdict['H91'] else 'FALSE'}")
    print(f"  H92 K: cells < -1 vs {REF}: A3mt {ct['n_bad']} <= A3m {c['n_bad']} -> {'TRUE' if verdict['H92'] else 'FALSE'}")
    c93 = A.compare(Kr, "A3mt", PRIMARY)
    verdict["H93"] = bool(c93["n"] and c93["mean"] >= -0.20)
    print(f"  H93 K: mean(A3mt - A3m) {c93['mean']:+.3f} >= -0.20 -> {'TRUE' if verdict['H93'] else 'FALSE'}")
    return verdict


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kaggle_out"
    out = report(A.load(root, ("t30-", "t30r-")))  # t30r = re-run of crashed cells, if any
    return hypotheses(out)


if __name__ == "__main__":
    print("verdicts:", main())
