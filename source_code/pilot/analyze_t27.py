"""Section 27: the pre-registered one-shot test of the section-27 consensus rule against every official DA3-G setting.

    python pilot/analyze_t27.py [pilot/kaggle_out]

Sets (fixed in proposal 27.3 before any model ran on them):
  S12 = all 47 scans of Stanford 12-Scenes (12scenes:<scene>/<room>/<k>), N in {50, 100} -> 94 cells;
  E2  = the 14 ETH3D SLAM training sequences with Vicon ground truth and >= 200 frames that the 21.8 rule left out;
  T   = S12 + E2 (122 cells), the primary set.
Ours: M = ext:da3g-h16-rayp8-mref0.100.sb-vr-wv-tau2 (3 references, ray output, self-consistency-weighted votes,
tau = 2 deg); C = the same with references (0, sb). M26 = the 26.5 rule (-vr, tau 3) recomputed from M's saved members.
MP = M's members plus Pi3-r75 (same kernel, same frames) as an independent voter: medoid score of a ray member +=
3 x its disagreement with Pi3 (time = M + Pi3-r75).
Hypotheses (one-sided Wilcoxon on per-cell AUC@30 differences; holds when mean > 0 and p < 0.05):
  H54 (primary)   T: MP > ray (the official setting with the best pooled mean on all development cells);
  H55 (secondary) T: MP > first / sb / mid / ssr / ray-sb (five tests);
  H56 (secondary) T: MP > the official setting with the best mean on T (picked post hoc);
  H57 (secondary) S12: MP > ray;  H58 (secondary) E2: MP > ray;
  H59 (secondary) T: C > ray;     H60 (secondary) T: AUC@5 MP > ray;
  H62 (secondary) T: M > ray (single model, no Pi3);   H63 (secondary) T: M > M26;
  H61 (criterion) T: at most 5% of cells with MP - ray < -1 AUC@30.
The secondary p-values are Holm-adjusted together (H55 x5, H56, H57, H58, H59, H60, H62, H63)."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_mt as A  # noqa: E402  (wilcoxon_greater, holm, compare, line, load)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

OFFICIAL = A.OFFICIAL
OURS = {"M": "ext:da3g-h16-rayp8-mref0.100.sb-vr-wv-tau2", "C": "ext:da3g-h16-rayp8-mref0.sb-vr-wv-tau2"}
PI3 = "ext:pi3-r75"
ROOMS = {"apt1": {"kitchen": 3, "living": 3}, "apt2": {"bed": 5, "kitchen": 5, "living": 3, "luke": 4},
         "office1": {"gates362": 5, "gates381": 4, "lounge": 5, "manolis": 3}, "office2": {"5a": 3, "5b": 4}}
S12 = [f"12scenes:{s}/{r}/{k}" for s, rr in ROOMS.items() for r, n in rr.items() for k in range(n)]
E2 = [f"eth3d:{s}" for s in ("camera_shake_3", "einstein_dark", "einstein_flashlight", "einstein_global_light_changes_1",
                              "einstein_global_light_changes_2", "einstein_global_light_changes_3", "kidnap_1",
                              "kidnap_dark", "plant_dark", "sofa_dark_1", "sofa_dark_2", "sofa_dark_3", "vicon_light_1",
                              "vicon_light_2")]
SETS = {"T": S12 + E2, "S12": S12, "E2": E2}
NS = (50, 100)
assert len(S12) == 47 and len(E2) == 14


def table(by, seqs):
    """{(seq, N): {name: (auc30, auc5, time)}} plus M26 recomputed from M's saved members"""
    cfg = {**OFFICIAL, **OURS}
    res = {k: {n: (ex[c]["auc30"], ex[c]["auc5"], ex[c]["time"]) for n, c in cfg.items() if c in ex}
           for k, ex in by.items() if k[0] in seqs}
    import mixres_pilot as mp
    import mref
    from analyze_arb import w2c44
    for k in res:
        r = by[k].get(OURS["M"])
        if r and "w2c_all" in r.get("mref", {}) and "gt_c2w" in r:
            W = [np.linalg.inv(w2c44(w)) for w in r["mref"]["w2c_all"]]
            fz, _ = mref.consensus(W, 3.0, cand=range(1, len(W), 2))
            m = mp.pose_metrics_multi(np.linalg.inv(fz), w2c44(r["gt_c2w"]))
            res[k]["M26"] = (m["auc30"], m["auc5"], r["time"])
            rp = by[k].get(PI3)
            if rp and "w2c" in rp:
                fz = mp_rule(W, np.array(r["mref"]["D"]), np.linalg.inv(w2c44(rp["w2c"])))
                m = mp.pose_metrics_multi(np.linalg.inv(fz), w2c44(r["gt_c2w"]))
                res[k]["MP"] = (m["auc30"], m["auc5"], r["time"] + rp["time"])
    return res


def mp_rule(W, D, P, tau=2.0, lam=3.0):
    """M's rule (ray output, self-consistency-weighted votes, tau) with Pi3's trajectory P as an extra voter"""
    import mref
    ray = range(1, len(W), 2)
    w = np.ones(len(W))
    for a in range(0, len(W), 2):
        w[a] = w[a + 1] = 1.0 / (1.0 + D[a, a + 1])
    dp = {r: mref.rel_dis(W[r], P) for r in ray}
    m = min(ray, key=lambda r: float(np.sum(w * D[r])) + lam * dp[r])
    mem = [b for b in ray if b != m and D[m, b] <= tau]
    out = W[m].copy()
    if mem:
        al = [W[m]] + [mref.align(W[b], W[m]) for b in mem]
        for f in range(len(out)):
            out[f, :3, :3] = mref.rot_mean(np.stack([a[f, :3, :3] for a in al]))
            out[f, :3, 3] = np.mean([a[f, :3, 3] for a in al], 0)
    return out


def report(by):
    names = [*OFFICIAL, *OURS, "M26", "MP"]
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
        for o in ("M", "C", "M26", "MP"):
            for b in OFFICIAL:
                c = A.compare(res, o, b)
                if c["n"]:
                    print(A.line(f"{o} vs {b}", c))
        print(A.line("M vs M26", A.compare(res, "M", "M26")))
        for N in NS:
            print(A.line(f"[N={N}] MP vs ray", A.compare(res, "MP", "ray", cells=[k for k in res if k[1] == N])))
        c = A.compare(res, "MP", "ray")
        if c["n"]:
            o = np.argsort(c["d"])
            print("  worst cells MP vs ray:", [(f"{c['ks'][i][0]} N={c['ks'][i][1]}", round(float(c["d"][i]), 2)) for i in o[:6]])
            print("  best cells MP vs ray: ", [(f"{c['ks'][i][0]} N={c['ks'][i][1]}", round(float(c["d"][i]), 2)) for i in o[-6:]])
        out[sname] = res
    return out


def hypotheses(out):
    T, S, E = out["T"], out["S12"], out["E2"]
    best = max(OFFICIAL, key=lambda n: np.mean([T[k][n][0] for k in T if n in T[k]]) if T else 0)
    H = {"H54": ("T", A.compare(T, "MP", "ray"), "MP > ray")}
    for b in ("first", "sb", "mid", "ssr", "ray-sb"):
        H[f"H55 {b}"] = ("T", A.compare(T, "MP", b), f"MP > {b}")
    H["H56"] = ("T", A.compare(T, "MP", best), f"MP > best official on T ({best})")
    H["H57"] = ("S12", A.compare(S, "MP", "ray"), "MP > ray")
    H["H58"] = ("E2", A.compare(E, "MP", "ray"), "MP > ray")
    H["H59"] = ("T", A.compare(T, "C", "ray"), "C > ray")
    H["H60"] = ("T", A.compare(T, "MP", "ray", metric=1), "AUC@5 MP > ray")
    H["H62"] = ("T", A.compare(T, "M", "ray"), "M (single model) > ray")
    H["H63"] = ("T", A.compare(T, "M", "M26"), "M > M26 (the 26.5 rule)")
    sec = [h for h in H if h != "H54"]
    adj = dict(zip(sec, A.holm(np.nan_to_num(np.array([H[h][1]["p"] for h in sec], dtype=float), nan=1.0))))
    print("\n## pre-registered hypotheses (holds: mean > 0 and p < 0.05; secondary also Holm-adjusted)")
    for h in H:
        s, c, what = H[h]
        ok = c["n"] > 0 and c["mean"] > 0 and c["p"] < 0.05
        extra = "" if h == "H54" else (f", Holm p {adj[h]:.2g} -> "
                                        f"{'TRUE' if c['n'] and c['mean'] > 0 and adj[h] < 0.05 else 'FALSE'}")
        print(f"  {h:10s} [{s}] {what}: n={c['n']} mean {c['mean']:+.2f} med {c['med']:+.2f} wins {c['wins']}/{c['n']} "
              f"p {c['p']:.2g} -> {'TRUE' if ok else 'FALSE'}{extra}")
    c = A.compare(T, "MP", "ray")
    lim = int(np.floor(0.05 * c["n"]))
    print(f"  H61        [T] cells with MP - ray < -1 AUC@30: {c['n_bad']}/{c['n']} (limit {lim}) -> "
          f"{'TRUE' if c['n'] and c['n_bad'] <= lim else 'FALSE'}")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kaggle_out"
    hypotheses(report(A.load(root, ("t27-", "t27r-"))))  # t27r = re-run of the cells lost to the -1.#INF loader crash


if __name__ == "__main__":
    main()
