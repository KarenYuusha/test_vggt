"""Section 29: the pre-registered one-shot test on Replica (NICE-SLAM renders) + ICL-NUIM of the mixed-resolution
three-reference median consensus A3m against all eight official DA3-G settings.

    python pilot/analyze_t29.py [pilot/kaggle_out]

Sets (fixed in proposal 29.3 before any model ran on them): R = the 8 Replica scenes (replica:<scene>), I = the 8 ICL-NUIM
sequences (icl:<living|office><k>), T = R + I; N in {50, 100} -> 32 cells (T). Same kernel, T4.
Officials: first, sb, mid, ssr (camera decoder), ray, ray-sb, ray-mid, ray-ssr (use_ray_pose, pooled solve -rayp8).
Ours:
  A3m = ext:da3g-h16-rayp8-mrefmid-aux88.25.75-vr-wv-tau1-medall: reference S // 2 at full input size plus references
        25 / 75 % at 88 % input size (own prefix), medoid by the self-consistency-weighted votes, output = per-frame
        geodesic median of all six members (camera + ray of each reference);
  A3  = ext:da3g-h16-rayp8-mref25.mid.75-vr-wv-tau1-medall (the same with all three references at full size);
  A5  = ext:da3g-h16-rayp8-mref0.25.mid.75.100-vr-wv-tau1 (section 28);
  A5med = A5's saved members fused with the per-frame median of its five ray members (offline; time = A5's).
Hypotheses (one-sided Wilcoxon on per-cell AUC@30 differences; a comparison holds when mean > 0 and p < 0.05):
  H74 (primary, intersection-union) T: A3m > every one of the 8 officials (all eight comparisons hold);
  secondary, Holm-adjusted together:
  H75 T: A3 > every official (one test: the largest of its eight p-values, all means > 0);
  H76 T: AUC@5 A3m > ray-mid;   H77 T: A5med > A5;   H78 T: A3m > A3;
  H79 R: A3m > the best official on R (post hoc);   H80 I: A3m > the best official on I (post hoc);
  criteria: H81 T: at most 15% of cells with A3m - ray-mid < -1;  H82 T, N = 100: time A3m / time A3 <= 0.90 (geomean).
Addendum 29.4 (written while t29 ran, before any result was downloaded): scale-free early exit, offline from A3m's saved
members [cam_mid, ray_mid, cam_25r88, ray_25r88, cam_75r88, ray_75r88]: g = rel_dis(cam_mid, ray_mid) / (90th percentile
of the rotation angle of ray_mid's trajectory w.r.t. its first frame); A3mg<TH> = ray_mid if g <= TH else A3m's output;
time = ray-mid's (same kernel) on exit, else A3m's. Own family (Holm over H83, H85):
  H83 (IUT) T: A3mg (TH 0.0043) > every one of the 8 officials;  H85 T: A3mg6 (TH 0.006) > ray-mid;
  criterion H84 T: the exit rate of A3mg is within [10%, 50%] (dev 26%, Bonn reference 29%)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_mt as A  # noqa: E402
import analyze_t28 as B  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

OFFICIAL = B.OFFICIAL
OURS = {"A3m": "ext:da3g-h16-rayp8-mrefmid-aux88.25.75-vr-wv-tau1-medall",
        "A3": "ext:da3g-h16-rayp8-mref25.mid.75-vr-wv-tau1-medall",
        "A5": B.OURS["A5"]}
R = [f"replica:{s}" for s in ("room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4")]
I = [f"icl:{s}{k}" for s in ("living", "office") for k in range(4)]
SETS = {"T": R + I, "R": R, "I": I}
NS = (50, 100)
REF = "ray-mid"
PRIMARY = "A3m"
BAD_LIMIT = 0.15
assert len(R) == 8 and len(I) == 8 and len(OFFICIAL) == 8


def a5med(members, gt):
    import mixres_pilot as mp
    import mref
    K = len(members)
    fz, _ = mref.consensus(members, 1.0, cand=range(1, K, 2), pairs=[(i, i + 1) for i in range(0, K, 2)], med="cand")
    m = mp.pose_metrics_multi(np.linalg.inv(fz), gt)
    return m["auc30"], m["auc5"]


GATES = {"A3mg": 0.0043, "A3mg6": 0.006}  # addendum 29.4
EXITS = {}  # (seq, N) -> {gate name: exited}


def gate_stat(members):
    """g = rel_dis(cam_mid, ray_mid) / 90th percentile rotation (deg) of ray_mid w.r.t. its first frame"""
    import mref
    R = members[1][:, :3, :3]
    ang = [np.degrees(np.arccos(np.clip((np.trace(R[0].T @ R[i]) - 1) / 2, -1, 1))) for i in range(len(R))]
    return mref.rel_dis(members[0], members[1]) / max(np.percentile(ang, 90), 1e-9)


def table(by, seqs):
    import mixres_pilot as mp
    from analyze_arb import w2c44
    cfg = {**OFFICIAL, **OURS}
    res = {k: {n: (ex[c]["auc30"], ex[c]["auc5"], ex[c]["time"]) for n, c in cfg.items() if c in ex}
           for k, ex in by.items() if k[0] in seqs}
    for k, row in res.items():
        r = by[k].get(OURS["A5"])
        if r and "w2c_all" in r.get("mref", {}) and "gt_c2w" in r:
            row["A5med"] = (*a5med([np.linalg.inv(w2c44(w)) for w in r["mref"]["w2c_all"]], w2c44(r["gt_c2w"])), r["time"])
        r, rm = by[k].get(OURS["A3m"]), by[k].get(OFFICIAL["ray-mid"])
        if r and rm and "w2c_all" in r.get("mref", {}) and "gt_c2w" in r:
            W = [np.linalg.inv(w2c44(w)) for w in r["mref"]["w2c_all"]]
            g = gate_stat(W)
            m0 = mp.pose_metrics_multi(np.linalg.inv(W[1]), w2c44(r["gt_c2w"]))
            for n, th in GATES.items():
                ex = bool(g <= th)
                EXITS.setdefault(k, {})[n] = ex
                row[n] = (m0["auc30"], m0["auc5"], rm["time"]) if ex else (r["auc30"], r["auc5"], r["time"])
    return res


def iut(res, a, offs=None):
    """intersection-union: a beats every official; returns (holds, max p, per-official compare)"""
    cs = {o: A.compare(res, a, o) for o in (offs or OFFICIAL)}
    ok = all(c["n"] and c["mean"] > 0 and c["p"] < 0.05 for c in cs.values())
    pmax = max((c["p"] if c["n"] and c["mean"] > 0 else 1.0) for c in cs.values())
    return ok, pmax, cs


def report(by):
    names = [*OFFICIAL, *OURS, "A5med", *GATES]
    out = {}
    for sname, seqs in SETS.items():
        res = table(by, set(seqs))
        want = [(s, N) for s in seqs for N in NS]
        miss = [(s, N, n) for s, N in want for n in [*OFFICIAL, *OURS] if n not in res.get((s, N), {})]
        print(f"\n## set {sname}: {len(seqs)} sequences, {sum(1 for k in want if k in res)}/{len(want)} cells with rows; "
              f"missing (seq, N, setting): {len(miss)}", miss[:12])
        print("### per N: setting  n  AUC@30  AUC@5  time(s)")
        for N in NS:
            print(f"N={N}")
            for n in names:
                v = np.array([res[k][n] for k in res if k[1] == N and n in res[k]])
                if len(v):
                    print(f"  {n:8s} {len(v):3d}  {v[:, 0].mean():6.2f}  {v[:, 1].mean():6.2f}  {v[:, 2].mean():7.1f}")
        print("### ours vs every official setting (AUC@30; speed = official time / ours)")
        for o in ("A3m", "A3", "A5", "A5med"):
            for b in OFFICIAL:
                c = A.compare(res, o, b)
                if c["n"]:
                    print(A.line(f"{o} vs {b}", c))
        for a, b in (("A3m", "A3"), ("A3m", "A5"), ("A3", "A5"), ("A5med", "A5")):
            c = A.compare(res, a, b)
            if c["n"]:
                print(A.line(f"{a} vs {b}", c))
        c = A.compare(res, PRIMARY, REF)
        if c["n"]:
            o = np.argsort(c["d"])
            print(f"  worst cells {PRIMARY} vs {REF}:",
                  [(f"{c['ks'][i][0]} N={c['ks'][i][1]}", round(float(c["d"][i]), 2)) for i in o[:6]])
        out[sname] = res
    return out


def hypotheses(out):
    T, Rr, Ii = out["T"], out["R"], out["I"]
    best = lambda S: max(OFFICIAL, key=lambda n: np.mean([S[k][n][0] for k in S if n in S[k]]) if S else 0)
    verdict = {}
    ok74, p74, cs = iut(T, PRIMARY)
    verdict["H74"] = bool(ok74)
    print("\n## pre-registered hypotheses")
    print(f"  H74 (primary, IUT) T: {PRIMARY} > all 8 officials -> {'TRUE' if ok74 else 'FALSE'} (largest p {p74:.2g})")
    for o, c in cs.items():
        print("     " + A.line(f"{PRIMARY} vs {o}", c))
    _, p75, cs75 = iut(T, "A3")
    cmp = {"H76": A.compare(T, PRIMARY, REF, metric=1), "H77": A.compare(T, "A5med", "A5"),
           "H78": A.compare(T, PRIMARY, "A3")}
    bR, bI = best(Rr), best(Ii)
    cmp["H79"] = A.compare(Rr, PRIMARY, bR)
    cmp["H80"] = A.compare(Ii, PRIMARY, bI)
    what = {"H75": "T: A3 > all 8 officials (largest p)", "H76": f"T: AUC@5 {PRIMARY} > {REF}", "H77": "T: A5med > A5",
            "H78": f"T: {PRIMARY} > A3", "H79": f"R: {PRIMARY} > best official on R ({bR})",
            "H80": f"I: {PRIMARY} > best official on I ({bI})"}
    ps = {"H75": p75, **{h: (c["p"] if c["n"] and c["mean"] > 0 else 1.0) for h, c in cmp.items()}}
    hs = list(ps)
    adj = dict(zip(hs, A.holm(np.nan_to_num(np.array([ps[h] for h in hs], dtype=float), nan=1.0))))
    for h in hs:
        if h == "H75":
            allpos = all(c["n"] and c["mean"] > 0 for c in cs75.values())
            ok = bool(allpos and adj[h] < 0.05)
            print(f"  {h:4s} {what[h]}: largest p {p75:.2g}, Holm p {adj[h]:.2g} -> {'TRUE' if ok else 'FALSE'}")
            for o, c in cs75.items():
                print("     " + A.line(f"A3 vs {o}", c))
        else:
            c = cmp[h]
            ok = bool(c["n"] and c["mean"] > 0 and adj[h] < 0.05)
            print(f"  {h:4s} {what[h]}: n={c['n']} mean {c['mean']:+.2f} med {c['med']:+.2f} wins {c['wins']}/{c['n']} "
                  f"p {c['p']:.2g}, Holm p {adj[h]:.2g} -> {'TRUE' if ok else 'FALSE'}")
        verdict[h] = ok
    c = A.compare(T, PRIMARY, REF)
    lim = int(np.floor(BAD_LIMIT * c["n"]))
    verdict["H81"] = bool(c["n"] and c["n_bad"] <= lim)
    print(f"  H81  T: cells with {PRIMARY} - {REF} < -1: {c['n_bad']}/{c['n']} (limit {lim}) -> "
          f"{'TRUE' if verdict['H81'] else 'FALSE'}")
    ks = [k for k in T if k[1] == 100 and "A3" in T[k] and PRIMARY in T[k]]
    r = float(np.exp(np.mean(np.log([T[k][PRIMARY][2] / T[k]["A3"][2] for k in ks])))) if ks else float("nan")
    verdict["H82"] = bool(ks and r <= 0.90)
    print(f"  H82  T, N=100: time {PRIMARY} / A3 = {r:.3f} over {len(ks)} cells (limit 0.90) -> "
          f"{'TRUE' if verdict['H82'] else 'FALSE'}")
    return verdict


def addendum(out):
    T = out["T"]
    print("\n## addendum 29.4: scale-free early exit (offline from A3m's members)")
    for n in GATES:
        ks = [k for k in T if n in T[k]]
        ex = [EXITS[k][n] for k in ks]
        rel = [T[k][n][2] / T[k]["ray-mid"][2] for k in ks if "ray-mid" in T[k]]
        print(f"  {n} (TH {GATES[n]}): {len(ks)} cells, exit {np.mean(ex) if ks else np.nan:.0%}, "
              f"mean time / ray-mid {np.mean(rel) if rel else np.nan:.2f}x")
        for b in ("ray-mid", "A3m"):
            c = A.compare(T, n, b)
            if c["n"]:
                print("   " + A.line(f"{n} vs {b}", c))
    ok83, p83, cs = iut(T, "A3mg")
    c85 = A.compare(T, "A3mg6", REF)
    p85 = c85["p"] if c85["n"] and c85["mean"] > 0 else 1.0
    adj = A.holm(np.nan_to_num(np.array([p83, p85], dtype=float), nan=1.0))
    allpos = all(c["n"] and c["mean"] > 0 for c in cs.values())
    v = {"H83": bool(allpos and adj[0] < 0.05), "H85": bool(c85["n"] and c85["mean"] > 0 and adj[1] < 0.05)}
    print(f"  H83 (IUT) T: A3mg > all 8 officials: largest p {p83:.2g}, Holm p {adj[0]:.2g} -> {'TRUE' if v['H83'] else 'FALSE'}")
    for o, c in cs.items():
        print("     " + A.line(f"A3mg vs {o}", c))
    ks = [k for k in T if "A3mg" in T[k]]
    rate = float(np.mean([EXITS[k]["A3mg"] for k in ks])) if ks else float("nan")
    v["H84"] = bool(ks and 0.10 <= rate <= 0.50)
    print(f"  H84 T: exit rate of A3mg {rate:.0%} in [10%, 50%] -> {'TRUE' if v['H84'] else 'FALSE'}")
    print(f"  H85 T: A3mg6 > {REF}: n={c85['n']} mean {c85['mean']:+.2f} med {c85['med']:+.2f} wins {c85['wins']}/{c85['n']} "
          f"p {c85['p']:.2g}, Holm p {adj[1]:.2g} -> {'TRUE' if v['H85'] else 'FALSE'}")
    return v


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kaggle_out"
    out = report(A.load(root, ("t29-", "t29r-")))  # t29r = re-run of crashed cells, if any
    return {**hypotheses(out), **addendum(out)}


if __name__ == "__main__":
    print("verdicts:", main())
