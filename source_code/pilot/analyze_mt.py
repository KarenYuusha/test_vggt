"""Section 26.5: the pre-registered one-shot test of multi-reference consensus (mref) against DA3-G, from kernel rows.

    python pilot/analyze_mt.py [pilot/kaggle_out]

Sets (fixed in proposal 26.5 before any model ran on them):
  F = 25 unused 7-Scenes sequences + 6 TUM-dynamics sequences (clean, primary), N in {50, 100} -> 62 cells;
  E = the 24 ETH3D `ft` sequences (re-used: burned in 23.3, secondary), N in {50, 100} -> 48 cells.
Ours: ray-mref(0,100,sb)-vr (primary) and ray-mref(0,sb)-vr (cheap) are kernel configs; ray-mref(0,100,sb) (the
design before -vr) is recomputed from the members the -vr rows save (mref.consensus without cand, same code).
Hypotheses (one-sided Wilcoxon on per-cell AUC@30 differences, alpha 0.05):
  H46 (primary)   F: ray-mref(0,100,sb)-vr > ray-sb (the best official setting on validation);
  H47 (secondary) F: ray-mref(0,100,sb)-vr > first (the authors' benchmark setting);
  H48 (secondary) F: ray-mref(0,sb)-vr > ray-sb;
  H49 (secondary) F: ray-mref(0,100,sb)-vr > the official setting with the best mean AUC@30 on F (picked post hoc);
  H50 (criterion) F: at most 5% of cells with ray-mref(0,100,sb)-vr - ray-sb < -1 AUC@30;
  H51 (secondary) F: AUC@5 of ray-mref(0,100,sb)-vr > ray-sb;
  H52 (secondary) E: ray-mref(0,100,sb)-vr > ray-sb;
  H53 (secondary) F: ray-mref(0,100,sb) (no -vr) > ray-sb.
A hypothesis holds when the mean difference is > 0 and p < 0.05. The secondary p-values are also Holm-adjusted.
Speed = geometric mean of per-cell time ratios in the same kernel."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

G = "ext:da3g-na-h16"
OFFICIAL = {"first": G, "sb": G + "-sb", "mid": G + "-mid", "ssr": G + "-ssr", "ray": "ext:da3g-h16-rayp8",
            "ray-sb": "ext:da3g-h16-rayp8-sb"}
OURS = {"ray-mref(0,100,sb)-vr": "ext:da3g-h16-rayp8-mref0.100.sb-vr", "ray-mref(0,sb)-vr": "ext:da3g-h16-rayp8-mref0.sb-vr"}
M3, M2, M3B, REF = "ray-mref(0,100,sb)-vr", "ray-mref(0,sb)-vr", "ray-mref(0,100,sb)", "ray-sb"
SEVEN = [f"7scenes:{s}" for s in (
    "chess/seq-02", "chess/seq-04", "chess/seq-06",
    "office/seq-01", "office/seq-03", "office/seq-04", "office/seq-05", "office/seq-06", "office/seq-08", "office/seq-09",
    "pumpkin/seq-02", "pumpkin/seq-03", "pumpkin/seq-06", "pumpkin/seq-08",
    "redkitchen/seq-01", "redkitchen/seq-02", "redkitchen/seq-05", "redkitchen/seq-06", "redkitchen/seq-07",
    "redkitchen/seq-12", "redkitchen/seq-14",
    "stairs/seq-02", "stairs/seq-03", "stairs/seq-05", "stairs/seq-06")]
TUMDYN = [f"tum:{s}" for s in ("fr3_walking_xyz", "fr3_walking_halfsphere", "fr3_walking_rpy", "fr3_sitting_halfsphere",
                               "fr3_sitting_rpy", "fr2_desk_with_person")]
ETH = [f"eth3d:{s}" for s in (
    "cables_3", "camera_shake_1", "ceiling_1", "ceiling_2", "desk_changing_1", "einstein_1", "large_loop_1",
    "mannequin_1", "mannequin_4", "mannequin_5", "mannequin_face_1", "mannequin_face_2", "mannequin_head", "motion_1",
    "planar_3", "plant_scene_1", "plant_scene_3", "reflective_1", "sofa_1", "sofa_2", "sofa_4", "sofa_shake",
    "table_4", "table_7")]
SETS = {"F": SEVEN + TUMDYN, "E": ETH}
NS = (50, 100)


def wilcoxon_greater(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    return float(wilcoxon(d, alternative="greater").pvalue) if len(d) >= 5 else float("nan")


def holm(ps):
    """Holm step-down adjusted p-values, same order as ps"""
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def load(root, prefixes=("mt-",)):
    by = defaultdict(dict)
    for pre in prefixes:
        for f in sorted(root.glob(pre + "*/**/*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if "auc30" in r:
                        by[(r["seq"], r["N"])][r["config"]] = r
    return by


def table(by, seqs, names):
    """{(seq, N): {name: (auc30, auc5, time)}} restricted to seqs and to the requested settings, plus M3B recomputed
    from the members saved in the M3 row"""
    cfg = {**OFFICIAL, **OURS}
    res = {k: {n: (ex[cfg[n]]["auc30"], ex[cfg[n]]["auc5"], ex[cfg[n]]["time"]) for n in names if cfg[n] in ex}
           for k, ex in by.items() if k[0] in seqs}
    for k in res:
        r = by[k].get(OURS[M3])
        if r and "w2c_all" in r.get("mref", {}) and "gt_c2w" in r:
            sys.path.insert(0, str(HERE))
            import mixres_pilot as mp
            import mref
            from analyze_arb import w2c44
            fz, _ = mref.consensus([np.linalg.inv(w2c44(w)) for w in r["mref"]["w2c_all"]], 3.0)
            m = mp.pose_metrics_multi(np.linalg.inv(fz), w2c44(r["gt_c2w"]))
            res[k][M3B] = (m["auc30"], m["auc5"], r["time"])
    return res


def compare(res, a, b, metric=0, cells=None):
    ks = [k for k in (cells or res) if a in res.get(k, {}) and b in res.get(k, {})]
    d = np.array([res[k][a][metric] - res[k][b][metric] for k in ks])
    if not len(d):
        return dict(n=0, mean=np.nan, med=np.nan, wins=0, worst=np.nan, n_bad=0, speed=np.nan, p=np.nan, ks=ks, d=d)
    sp = float(np.exp(np.mean(np.log([res[k][b][2] / res[k][a][2] for k in ks]))))
    return dict(n=len(ks), mean=float(d.mean()), med=float(np.median(d)), wins=int((d > 0).sum()),
                worst=float(d.min()), n_bad=int((d < -1).sum()), speed=sp, p=wilcoxon_greater(d), ks=ks, d=d)


def line(tag, c):
    return (f"  {tag:34s} n={c['n']:2d} d {c['mean']:+.2f} (med {c['med']:+.2f}, wins {c['wins']}/{c['n']}, worst "
            f"{c['worst']:+.2f}, <-1: {c['n_bad']}) speed {c['speed']:.2f}x p {c['p']:.2g}")


def report(by, sets=SETS, ns=NS):
    names = [*OFFICIAL, *OURS]
    out = {}
    for sname, seqs in sets.items():
        res = table(by, set(seqs), names)
        want = [(s, N) for s in seqs for N in ns]
        miss = [(s, N, n) for s, N in want for n in names if n not in res.get((s, N), {})]
        print(f"\n## set {sname}: {len(seqs)} sequences, {sum(1 for k in want if k in res)}/{len(want)} cells with rows; "
              f"missing (seq, N, setting): {len(miss)}", miss[:12])
        print("### per N: setting  n  AUC@30  AUC@5  time(s)")
        for N in ns:
            print(f"N={N}")
            for n in names:
                v = np.array([res[k][n] for k in res if k[1] == N and n in res[k]])
                if len(v):
                    print(f"  {n:22s} {len(v):2d}  {v[:, 0].mean():6.2f}  {v[:, 1].mean():6.2f}  {v[:, 2].mean():7.1f}")
        v = np.array([res[k][M3B] for k in res if M3B in res[k]])
        if len(v):
            print(f"  {M3B + ' (offline)':22s} {len(v):2d}  {v[:, 0].mean():6.2f}  {v[:, 1].mean():6.2f}  (both N)")
        print(f"### ours vs every official setting (AUC@30; speed = official time / ours)")
        for o in [*OURS, M3B]:
            for b in OFFICIAL:
                c = compare(res, o, b)
                if c["n"]:
                    print(line(f"{o} vs {b}", c))
        doms = sorted({s.split(":")[0] + (":dyn" if s in TUMDYN else "") for s in seqs})
        for dom in doms:
            cells = [k for k in res if k[0].split(":")[0] + (":dyn" if k[0] in TUMDYN else "") == dom]
            for o in OURS:
                print(line(f"[{dom}] {o} vs {REF}", compare(res, o, REF, cells=cells)))
        for N in ns:
            print(line(f"[N={N}] {M3} vs {REF}", compare(res, M3, REF, cells=[k for k in res if k[1] == N])))
        c = compare(res, M3, REF)
        if c["n"]:
            order = np.argsort(c["d"])
            print("  worst cells:", [(f"{c['ks'][i][0]} N={c['ks'][i][1]}", round(float(c["d"][i]), 2)) for i in order[:5]])
            print("  best cells: ", [(f"{c['ks'][i][0]} N={c['ks'][i][1]}", round(float(c["d"][i]), 2)) for i in order[-5:]])
        med = [r for k, ex in by.items() if k[0] in set(seqs) for r in [ex.get(OURS[M3])] if r and "mref" in r]
        if med:
            print("  medoid member counts [cam0, ray0, cam100, ray100, camsb, raysb]:",
                  np.bincount([r["mref"]["medoid"] for r in med], minlength=6).tolist())
        out[sname] = res
    return out


def hypotheses(out):
    F, E = out.get("F", {}), out.get("E", {})
    best = max(OFFICIAL, key=lambda n: np.mean([F[k][n][0] for k in F if n in F[k]]) if any(n in F[k] for k in F)
               else -np.inf) if F else REF
    H = {"H46": ("F", compare(F, M3, REF), f"{M3} > {REF}"),
         "H47": ("F", compare(F, M3, "first"), f"{M3} > first"),
         "H48": ("F", compare(F, M2, REF), f"{M2} > {REF}"),
         "H49": ("F", compare(F, M3, best), f"{M3} > best official on F ({best})"),
         "H51": ("F", compare(F, M3, REF, metric=1), f"AUC@5 {M3} > {REF}"),
         "H52": ("E", compare(E, M3, REF), f"{M3} > {REF} (re-used ETH3D)"),
         "H53": ("F", compare(F, M3B, REF), f"{M3B} (no -vr, offline) > {REF}")}
    sec = ["H47", "H48", "H49", "H51", "H52", "H53"]
    ps = np.array([H[h][1]["p"] for h in sec], dtype=float)
    adj = dict(zip(sec, holm(np.nan_to_num(ps, nan=1.0))))
    print("\n## pre-registered hypotheses (holds: mean > 0 and p < 0.05; secondary also Holm-adjusted)")
    for h in ("H46", *sec):
        s, c, what = H[h]
        ok = c["n"] > 0 and c["mean"] > 0 and c["p"] < 0.05
        extra = "" if h == "H46" else f", Holm p {adj[h]:.2g} -> {'TRUE' if c['n'] and c['mean'] > 0 and adj[h] < 0.05 else 'FALSE'}"
        print(f"  {h} [{s}] {what}: n={c['n']} mean {c['mean']:+.2f} wins {c['wins']}/{c['n']} p {c['p']:.2g} -> "
              f"{'TRUE' if ok else 'FALSE'}{extra}")
    c = compare(F, M3, REF)
    lim = int(np.floor(0.05 * c["n"]))
    print(f"  H50 [F] cells with {M3} - {REF} < -1 AUC@30: {c['n_bad']}/{c['n']} (limit {lim}) -> "
          f"{'TRUE' if c['n'] and c['n_bad'] <= lim else 'FALSE'}")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kaggle_out"
    hypotheses(report(load(root)))


if __name__ == "__main__":
    main()
