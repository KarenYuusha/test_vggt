"""Pre-registered one-shot test on the 22 sequences of 7-Scenes / TUM RGB-D never run in proposal_v2 (section 24.1):
hypotheses H41-H45.

    python pilot/analyze_tum.py [pilot/kaggle_out]

Rows: kernels tt-* (`mixres_pilot.py --warmup 8 --arb-scores`: every row carries the method's w2c and the ground-truth
c2w of the same frames, so fused systems are scored here without any local data). Fusion = the frozen rule of 23.1
(`analyze_arb.fuse`, weight 0.75 on the DA3 expert), its time = sum of the two experts' times in the same kernel.
"Pooled" = every (sequence, N) cell of the listed N; one-sided Wilcoxon on the per-cell differences; speed = geometric
mean of the per-cell time ratios (both methods timed in the same kernel)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

FLASH, AVU, R75 = "ext:flashvggt", "ext:pi3-r75@AVU-u5", "ext:pi3-r75"
DG, DG75 = "ext:da3g-na-h16", "ext:da3g-na-h16-r75"
DG75G = "ext:da3g-na-h16-r75@G4.4.4.1.1.1.1.1.1.1.1.4.4.4"
DGX = "ext:da3g-na-h16-r88"
ENSD, ENSX = "ens(pi3-r75, da3g)", "ens(pi3-r75, da3g-r88)"
ACC = {50: DG75, 100: DG75G}  # accurate tier per N, frozen in 24.1
CFGS = [FLASH, AVU, R75, DG75G, DG75, DGX, DG, ENSX, ENSD]


def wilcoxon_greater(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    return float(wilcoxon(d, alternative="greater").pvalue) if len(d) >= 5 else float("nan")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kaggle_out"
    import mixres_pilot as mp
    from analyze_arb import fuse, w2c44
    by = defaultdict(dict)
    for f in sorted(root.glob("tt-*/**/*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "auc30" in r:
                    by[(r["seq"], r["N"])][r["config"]] = r
    res = {}  # (seq, N) -> config -> (auc30, auc5, time)
    for (seq, N), ex in sorted(by.items()):
        out = {c: (r["auc30"], r["auc5"], r["time"]) for c, r in ex.items()}
        for name, (a, b) in ((ENSD, (R75, DG)), (ENSX, (R75, DGX))):
            if a in ex and b in ex and "w2c" in ex[a] and "w2c" in ex[b] and "gt_c2w" in ex[a]:
                c = fuse(np.linalg.inv(w2c44(ex[a]["w2c"])), np.linalg.inv(w2c44(ex[b]["w2c"])), 0.75)
                pm = mp.pose_metrics_multi(np.linalg.inv(c), w2c44(ex[a]["gt_c2w"]))
                out[name] = (pm["auc30"], pm["auc5"], ex[a]["time"] + ex[b]["time"])
        if N in ACC and ACC[N] in out:
            out["acc-tier"] = out[ACC[N]]
        res[(seq, N)] = out
    seqs = sorted({s for s, _ in res})
    print(f"{len(seqs)} sequences, {len(res)} (seq, N) cells")

    print("\n### per N: config  n  AUC@30  AUC@5  time(s)")
    for N in sorted({k[1] for k in res}):
        print(f"N={N}")
        for c in CFGS:
            v = [res[k][c] for k in res if k[1] == N and c in res[k]]
            if v:
                v = np.array(v)
                print(f"  {c:50s} {len(v):2d}  {v[:, 0].mean():6.2f}  {v[:, 1].mean():6.2f}  {v[:, 2].mean():7.1f}")

    def report(tag, a, b, Ns):
        ks = [k for k in res if k[1] in Ns and a in res[k] and b in res[k]]
        if not ks:
            print(f"{tag}: no data")
            return None
        d30 = np.array([res[k][a][0] - res[k][b][0] for k in ks])
        d5 = np.array([res[k][a][1] - res[k][b][1] for k in ks])
        sp = float(np.exp(np.mean(np.log([res[k][b][2] / res[k][a][2] for k in ks]))))
        p = wilcoxon_greater(d30)
        print(f"{tag}: {a} vs {b}, N in {Ns}, n={len(ks)}: dAUC30 {d30.mean():+.2f} (median {np.median(d30):+.2f}, "
              f"worst {d30.min():+.2f}, wins {(d30 > 0).sum()}/{len(ks)}), dAUC5 {d5.mean():+.2f}, speed {sp:.2f}x, "
              f"Wilcoxon p(>0) {p:.4f}")
        return d30.mean(), p, sp, d30

    print("\n### pre-registered hypotheses (24.1)")
    ok = []
    for N in (50, 100, 200):
        r = report(f"H41 N={N}", AVU, FLASH, (N,))
        if r:
            ok.append(r[0] > 0 and r[2] > 1)
    r = report("H41 pooled", AVU, FLASH, (50, 100, 200))
    if r:
        ok.append(r[0] > 0 and r[1] < 0.05 and r[2] > 1)
    print(f"  -> H41 {'TRUE' if len(ok) == 4 and all(ok) else 'FALSE'} ({sum(ok)}/{len(ok)} parts)")

    ok = []
    for N in (50, 100):
        r = report(f"H42 N={N}", "acc-tier", FLASH, (N,))
        if r:
            ok.append(r[0] > 0 and r[2] > 1)
    r = report("H42 pooled", "acc-tier", FLASH, (50, 100))
    if r:
        ok.append(r[0] > 0 and r[1] < 0.05 and r[2] > 1)
    print(f"  -> H42 {'TRUE' if len(ok) == 3 and all(ok) else 'FALSE'} ({sum(ok)}/{len(ok)} parts)")

    r = report("H43", DGX, DG, (50, 100))
    if r:
        print(f"  -> H43 {'TRUE' if r[0] >= -0.5 and r[2] >= 1.5 else 'FALSE'} (needs dAUC30 >= -0.50 and speed >= 1.5x)")
    r = report("H44", ENSX, DG, (50, 100))
    if r:
        print(f"  -> H44 {'TRUE' if r[0] > 0 and r[2] > 1 else 'FALSE'} (needs dAUC30 > 0 and speed > 1x)")
    r = report("H45", ENSD, DG, (50, 100))
    if r:
        print(f"  -> H45 {'TRUE' if r[0] > 0 and r[1] < 0.05 else 'FALSE'}")

    print("\n### other comparisons (descriptive)")
    report("DA3-G 75% vs FlashVGGT", DG75, FLASH, (50, 100, 200))
    report("DA3-G 75% @G vs FlashVGGT", DG75G, FLASH, (50, 100, 200))
    report("DA3-G 75% vs DA3-G", DG75, DG, (50, 100))
    report("DA3-G 75% @G vs DA3-G 75%", DG75G, DG75, (50, 100, 200))
    report("fast tier vs pi3 75%", AVU, R75, (50, 100))
    report("fast tier vs DA3-G", AVU, DG, (50, 100))
    report("ens(r88) vs FlashVGGT", ENSX, FLASH, (50, 100))
    for c in (AVU, "acc-tier", DGX, ENSX):
        worst = sorted((res[k][c][0] - res[k][FLASH][0], k) for k in res if c in res[k] and FLASH in res[k])[:3]
        print(f"worst cells of {c} vs FlashVGGT:", [(f"{k[0]} N={k[1]}", round(d, 2)) for d, k in worst])


if __name__ == "__main__":
    main()
