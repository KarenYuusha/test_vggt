"""Pre-registered one-shot test on the 24 unused ETH3D sequences (section 23.2): hypotheses H32-H36.

    python pilot/analyze_fresh.py [pilot/kaggle_out] [data root ...]

Rows: kernels ft-* (`mixres_pilot.py --arb-scores`: every row carries the expert's w2c). Fused systems are computed here
with the frozen rule of 23.1 (`analyze_arb.fuse`, weight 0.75 on the DA3 expert); their time is the sum of the two
experts' times in the same kernel. Ground truth is read from the prepared sequence folders under the data roots
(default: pilot/data and $TFVGGT_DATA), never downloaded. "Pooled" = every (sequence, N) pair; one-sided Wilcoxon."""
import json
import os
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

AVU, FLASH, PI3, R75 = "ext:pi3-r75@AVU-u5", "ext:flashvggt", "ext:pi3", "ext:pi3-r75"
DG, DG75 = "ext:da3g-na-h16", "ext:da3g-na-h16-r75"
ENS75, ENSD = "ens(pi3-r75, da3g-r75)", "ens(pi3-r75, da3g)"


def seq_dir(seq, roots):
    kind, _, name = seq.partition(":")
    for r in roots:
        d = Path(r) / kind / name / "seq-01"
        if (d / "done").exists():
            return d
    return None


def wilcoxon_greater(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    return float(wilcoxon(d, alternative="greater").pvalue) if len(d) >= 5 else float("nan")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kaggle_out"
    roots = sys.argv[2:] or [str(HERE / "data")] + ([os.environ["TFVGGT_DATA"]] if os.environ.get("TFVGGT_DATA") else [])
    import mixres_pilot as mp
    from analyze_arb import fuse, w2c44
    from tfvggt.evaluation import load_sequence
    by = defaultdict(dict)
    for f in sorted(root.glob("ft-*/**/*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "auc30" in r:
                    by[(r["seq"], r["N"])][r["config"]] = r
    res = {}  # (seq, N) -> config -> (auc30, auc5, time)
    missing = set()
    for (seq, N), ex in sorted(by.items()):
        out = {c: (r["auc30"], r["auc5"], r["time"]) for c, r in ex.items()}
        for name, (a, b) in ((ENS75, (R75, DG75)), (ENSD, (R75, DG))):
            if a in ex and b in ex and "w2c" in ex[a] and "w2c" in ex[b]:
                d = seq_dir(seq, roots)
                if d is None:
                    missing.add(seq)
                    continue
                gt = load_sequence(d, N)[2]
                c = fuse(np.linalg.inv(w2c44(ex[a]["w2c"])), np.linalg.inv(w2c44(ex[b]["w2c"])), 0.75)
                pm = mp.pose_metrics_multi(np.linalg.inv(c), gt)
                out[name] = (pm["auc30"], pm["auc5"], ex[a]["time"] + ex[b]["time"])
        res[(seq, N)] = out
    if missing:
        print("no local ground truth (fused systems skipped):", sorted(missing))
    seqs = sorted({s for s, _ in res})
    print(f"{len(seqs)} sequences, {len(res)} (seq, N) cells")

    def pairs(a, b, Ns):
        ks = [k for k in res if k[1] in Ns and a in res[k] and b in res[k]]
        d30 = [res[k][a][0] - res[k][b][0] for k in ks]
        d5 = [res[k][a][1] - res[k][b][1] for k in ks]
        sp = [res[k][b][2] / res[k][a][2] for k in ks]
        return ks, np.array(d30), np.array(d5), np.array(sp)

    print("\n### per N: config  n  AUC@30  AUC@5  time(s)")
    cfgs = [PI3, FLASH, R75, AVU, DG, DG75, ENS75, ENSD]
    for N in sorted({k[1] for k in res}):
        print(f"N={N}")
        for c in cfgs:
            v = [res[k][c] for k in res if k[1] == N and c in res[k]]
            if v:
                v = np.array(v)
                print(f"  {c:26s} {len(v):2d}  {v[:, 0].mean():6.2f}  {v[:, 1].mean():6.2f}  {v[:, 2].mean():7.1f}")

    def report(tag, a, b, Ns, extra=""):
        ks, d30, d5, sp = pairs(a, b, Ns)
        if not len(ks):
            print(f"{tag}: no data")
            return None
        p = wilcoxon_greater(d30)
        print(f"{tag}: {a} vs {b}, N in {Ns}, n={len(ks)}: dAUC30 {d30.mean():+.2f} (worst {d30.min():+.2f}), "
              f"dAUC5 {d5.mean():+.2f}, speed {np.exp(np.mean(np.log(sp))):.2f}x, Wilcoxon p(>0) {p:.4f} {extra}")
        return d30.mean(), p, np.exp(np.mean(np.log(sp)))

    print("\n### pre-registered hypotheses (23.2)")
    ok32 = []
    for N in (50, 100, 200):
        r = report(f"H32 N={N}", AVU, FLASH, (N,))
        if r:
            ok32.append(r[0] > 0 and r[2] > 1)
    r = report("H32 pooled", AVU, FLASH, (50, 100, 200))
    if r:
        ok32.append(r[0] > 0 and r[1] < 0.05 and r[2] > 1)
    print(f"  -> H32 {'TRUE' if ok32 and all(ok32) else 'FALSE'} ({sum(ok32)}/{len(ok32)} parts)")
    r = report("H33 pooled", AVU, PI3, (50, 100))
    r100 = report("H33 N=100", AVU, PI3, (100,))
    if r and r100:
        print(f"  -> H33 {'TRUE' if r[0] >= -1.0 and r100[2] >= 3 else 'FALSE'}")
    r = report("H34 pooled", ENS75, DG75, (50, 100, 200))
    if r:
        print(f"  -> H34 {'TRUE' if r[0] > 0 and r[1] < 0.05 else 'FALSE'}")
    r = report("H35 pooled", ENSD, DG, (50, 100))
    if r:
        print(f"  -> H35 {'TRUE' if r[0] > 0 and r[1] < 0.05 else 'FALSE'}")
    report("H36 (descriptive)", ENS75, DG, (50, 100))
    print("\n### other comparisons (descriptive)")
    report("AVU vs DA3-G", AVU, DG, (50, 100))
    report("DA3-G 75% vs DA3-G", DG75, DG, (50, 100))
    report("pi3 75% vs pi3", R75, PI3, (50, 100))
    report("ens(dense) vs FlashVGGT", ENSD, FLASH, (50, 100))


if __name__ == "__main__":
    main()
