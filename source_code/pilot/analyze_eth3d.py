"""Third test set (section 21.8): ETH3D SLAM, 12 real RGB-D videos chosen by a rule fixed before looking at the data.
Run ONCE with the configurations frozen in section 21.6; the pre-registered criteria E1-E6 are checked here.

    python pilot/analyze_eth3d.py [pilot/kaggle_out]

Every configuration of a scene ran in the same kernel (one T4) after an untimed warm-up pass (--warmup), so the
per-scene time ratios are same-machine ratios (geometric mean over scenes). Significance rule of section 19.2:
"better" = bootstrap 95% CI of the mean difference over scenes excludes 0 AND Wilcoxon signed-rank p < 0.05;
"not worse by more than m" = CI lower bound > -m."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

SCENES = ["cables_1", "camera_shake_2", "desk_3", "einstein_2", "mannequin_3", "mannequin_7", "mannequin_face_3",
          "planar_2", "plant_scene_2", "repetitive", "sofa_3", "table_3"]
TEST = ["eth3d:" + s for s in SCENES]
PI3, AVU, V1, V2NP, V2, V2F = ("ext:pi3", "ext:pi3@AVU-u5", "ext:pi3@A10-band9-24@AVU-u5",
                               "ext:pi3@A10-band12-24@AVU-u5", "ext:pi3@A10-band12-24-po@AVU-u5",
                               "ext:pi3@A10-band14-24-po@AVU-u5")
FLASH, FAST, VGGT, PRIOR = "ext:flashvggt", "ext:fastvggt", "B1", "tf:FULL-kb4"
V2G = "ext:pi3@A10-band12-24-po@AVU-u5-g2S"  # amendment of 25/11 00:40 (secondary, kernels nr-5..)
VGGT_FAST = {50: "A10-band9-24-dpt-h16@AVU-u5-spqs", 100: "A10-band9-24-dpt-h16@AVU-u5-spqs",
             200: "A10-band9-24@AVU-c24-g4Sc2k9s-kb2"}
NAMES = {PI3: "π³", AVU: "π³ + AVU (ours)", V1: "π³ + CoFi v1 (band9)", V2NP: "π³ + CoFi band12, no -po",
         V2: "π³ + CoFi v2 (band12-po, primary)", V2F: "π³ + CoFi v2 fast (band14-po)",
         V2G: "π³ + CoFi v2-g2S (secondary)", FLASH: "FlashVGGT",
         FAST: "FastVGGT", VGGT: "VGGT", PRIOR: "VGGT + prior (ours)", "vfast": "VGGT + CoFi v1 fast/turbo (ours)"}

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "kaggle_out"
by = {}
# one kernel per scene and config group (same-machine time ratios): a copy kernel (tag ending in 'b', pushed when the
# original sat in the queue) is used only for scenes where it has more rows than the original
per = {}
for f in sorted(root.glob("e3-*/**/*.jsonl")):
    tag = f.relative_to(root).parts[0]
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("seq") in TEST and "auc30" in r:
                per.setdefault(tag, {})[(r["seq"], r["N"], r["config"])] = r
for scene in TEST:
    groups = {}  # original tag -> candidate tags
    for tag, rows in per.items():
        if any(k[0] == scene for k in rows):
            groups.setdefault(tag.rstrip("b"), []).append(tag)
    for orig, tags in groups.items():
        best = max(tags, key=lambda t: (sum(k[0] == scene for k in per[t]), not t.endswith("b")))
        by.update({k: v for k, v in per[best].items() if k[0] == scene})
for (s, N, c) in list(by):
    if c == VGGT_FAST.get(N):
        by[(s, N, "vfast")] = by[(s, N, c)]
Ns = sorted({k[1] for k in by})
print(f"{len(by)} rows, {len({k[0] for k in by})}/{len(TEST)} scenes, N = {Ns}")
rng = np.random.default_rng(0)


def geo(xs):
    return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")


def pair(c, ref, N, key="auc30"):
    ps = [s for s in TEST if (s, N, c) in by and (s, N, ref) in by]
    return ps, np.array([by[(s, N, c)][key] - by[(s, N, ref)][key] for s in ps])


def ci(d):
    if len(d) < 2:
        return float("nan"), float("nan")
    b = rng.choice(d, size=(10000, len(d))).mean(1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def pval(d):
    d = d[d != 0]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 else float("nan")


def speed(c, ref, N):
    ps = [s for s in TEST if (s, N, c) in by and (s, N, ref) in by]
    return geo([by[(s, N, ref)]["time"] / by[(s, N, c)]["time"] for s in ps])


def table(ref):
    print(f"\n### against {NAMES[ref]}: ΔAUC@30 mean [95% CI] (worst, wins/n), ΔAUC@5, AbsRel×, Chamfer×, speed×")
    for N in Ns:
        print(f"N={N}")
        for c in NAMES:
            if c == ref:
                continue
            ps, d = pair(c, ref, N)
            if not ps:
                continue
            _, d5 = pair(c, ref, N, "auc5")
            lo, hi = ci(d)
            ar = geo([by[(s, N, c)]["absrel"] / by[(s, N, ref)]["absrel"] for s in ps])
            ch = geo([by[(s, N, c)]["chamfer"] / by[(s, N, ref)]["chamfer"] for s in ps])
            print(f"  {NAMES[c]:36s} {d.mean():+6.2f} [{lo:+.2f},{hi:+.2f}] ({d.min():+6.2f}, "
                  f"{int((d > 0).sum())}/{len(d)}) p={pval(d):.3f}  {d5.mean():+6.2f}  {ar:5.3f}  {ch:5.3f}  "
                  f"{speed(c, ref, N):5.2f}")


table(PI3)
table(FLASH)
table(VGGT)
print("\n### per scene AUC@30")
cols = [PI3, AVU, V1, V2NP, V2, V2F, V2G, FLASH, FAST, VGGT, PRIOR, "vfast"]
for N in Ns:
    print(f"N={N}  " + " ".join(f"{NAMES[c][:10]:>10s}" for c in cols))
    for s in TEST:
        print(f"  {s[6:]:18s}" + " ".join(f"{by[(s, N, c)]['auc30']:10.2f}" if (s, N, c) in by else " " * 10
                                           for c in cols))


def better(c, ref, N, key="auc30"):
    ps, d = pair(c, ref, N, key)
    lo, _ = ci(d)
    return len(d) > 0 and lo > 0 and pval(d) < 0.05


def notworse(c, ref, N, m=1.0):
    ps, d = pair(c, ref, N)
    lo, _ = ci(d)
    return len(d) > 0 and lo > -m


print("\n### pre-registered criteria (section 21.8)")


def pooled(c, ref, key="auc30"):
    d = np.concatenate([pair(c, ref, N, key)[1] for N in Ns]) if Ns else np.array([])
    return d, (pval(d) if len(d) else float("nan"))


d_avu, p_avu = pooled(AVU, PI3)
d_po, p_po = pooled(V2, V2NP)
crit = {
    "E1 pi3+AVU >= pi3: mean dAUC@5 > 0 at >= 2 of 3 N AND pooled dAUC@30 > 0 with p < 0.05":
        sum(pair(AVU, PI3, N, "auc5")[1].mean() > 0 for N in Ns) >= 2 and d_avu.mean() > 0 and p_avu < 0.05,
    "E2 v2 not worse than pi3 by more than 1.0 AUC@30 (CI lower bound) at every N":
        all(notworse(V2, PI3, N) for N in Ns),
    "E3 v2 better than FlashVGGT on AUC@30 at every N": all(better(V2, FLASH, N) for N in Ns),
    "E4 band12-po - band12 > 0 pooled, p < 0.05": len(d_po) > 0 and d_po.mean() > 0 and p_po < 0.05,
    "E5 v2 >= 1.15x pi3+AVU at N=50,100 and >= 1.5x pi3 at every N":
        all(speed(V2, AVU, N) >= 1.15 for N in (50, 100) if N in Ns) and all(speed(V2, PI3, N) >= 1.5 for N in Ns),
    "E6 v2 >= 1.0x FlashVGGT speed at N=50": speed(V2, FLASH, 50) >= 1.0,
}
for k, v in crit.items():
    print(f"  {'TRUE ' if v else 'FALSE'} {k}")
print(f"  (E1 detail: pooled dAUC@30 {d_avu.mean() if len(d_avu) else float('nan'):+.2f}, p={p_avu:.3f}; "
      f"E4 detail: {d_po.mean() if len(d_po) else float('nan'):+.2f}, p={p_po:.3f})")
