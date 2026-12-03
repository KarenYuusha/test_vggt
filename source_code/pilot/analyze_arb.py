"""Expert arbitration / fusion from Kaggle rows (section 23): rows written with `mixres_pilot.py --arb-scores` carry each
expert's w2c and fitted intrinsics, so the epipolar judge and pose fusion run offline here.

    python pilot/analyze_arb.py [pilot/kaggle_out] [tag prefixes, default ar] [cache dir for SIFT matches]

Per expert pair (A = pi3 family, B = DA3-G family) and (seq, N):
  A, B          each expert alone
  sel           the expert with the higher epipolar inlier fraction (epi1: Sampson < 1 px on SIFT + MAGSAC matches,
                K = mean of the two experts' fitted K)
  avg w         B's poses averaged with A's after one similarity alignment of A to B (rotation chordal mean, centres
                linear), weight w on B
  sel|avg       sel when the experts' epi1 differ by more than M, otherwise avg 0.75
Time = A + B (same kernel) + the judge (fast settings JUDGE, measured here on this CPU); speed relative to pi3 and to DA3-G
dense of the same kernel."""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

PAIRS = [("ext:pi3-r75@AVU-u5", "ext:da3g-na-h16-r75@G4.4.4.1.1.1.1.1.1.1.1.4.4.4"),
         ("ext:pi3-r75", "ext:da3g-na-h16-r75"),
         ("ext:pi3-r75", "ext:da3g-na-h16"),
         ("ext:pi3", "ext:da3g-na-h16")]
REFS = ("ext:pi3", "ext:da3g-na-h16")
M = 0.02
# the deployed (fast) judge: SIFT on half-resolution frames, <= 96 frame pairs, 1000 MAGSAC iterations, 8 CPU threads
# (validation, 22 seqs N=50: same selection quality within 0.2 AUC@30 of the full judge at 0.9 s instead of 5.4 s)
JUDGE = dict(scale=0.5, max_pairs=96, iters=1000, threads=8, ref_S=50)  # gaps x round(S/50): same temporal baseline


def rot_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def align(cA, cB):
    R = rot_mean(np.einsum("kij,klj->kil", cB[:, :3, :3], cA[:, :3, :3]))
    pa = cA[:, :3, 3] @ R.T
    ma, mb = pa.mean(0), cB[:, :3, 3].mean(0)
    s = float(np.sum((pa - ma) * (cB[:, :3, 3] - mb)) / max(np.sum((pa - ma) ** 2), 1e-12))
    s = s if s > 0 else 1.0
    out = cA.copy()
    out[:, :3, :3] = np.einsum("ij,sjk->sik", R, cA[:, :3, :3])
    out[:, :3, 3] = s * pa + (mb - s * ma)
    return out


def fuse(cA, cB, w):
    a = align(cA, cB)
    out = cB.copy()
    for f in range(len(cA)):
        out[f, :3, :3] = rot_mean(np.stack([w * cB[f, :3, :3], (1 - w) * a[f, :3, :3]]))
        out[f, :3, 3] = w * cB[f, :3, 3] + (1 - w) * a[f, :3, 3]
    return out


def w2c44(rows3x4):
    T = np.tile(np.eye(4), (len(rows3x4), 1, 1))
    T[:, :3] = np.asarray(rows3x4, dtype=np.float64)
    return T


def domain(seq):
    return seq.split(":")[0]


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kaggle_out"
    pats = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ar"]
    cache = Path(sys.argv[3]) if len(sys.argv) > 3 else root / "_sift_cache"
    cache.mkdir(parents=True, exist_ok=True)
    by = defaultdict(dict)
    for pat in pats:
        for f in sorted(root.glob(f"{pat}-*/**/*.jsonl")):
            tag = f.relative_to(root).parts[0]
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if "w2c" in r:
                        by[(tag, r["seq"], r["N"])][r["config"]] = r
    import mixres_pilot as mp
    import arbiter_scores as A
    from tfvggt.datasets import resolve
    from tfvggt.evaluation import load_sequence
    res = defaultdict(lambda: defaultdict(list))  # (pair, N, domain) -> name -> [(auc30, auc5, time)]
    t_judge = {}
    failed = set()
    for (tag, seq, N), ex in sorted(by.items()):
        cf = cache / f"{A.slug(seq)}_N{N}_fast2.npz"
        images = gt = None
        if cf.exists():
            z = np.load(cf, allow_pickle=True)
            mt, t_judge[(seq, N)], gt = z["mt"].item(), float(z["t"]), z["gt"]
        else:
            if seq in failed:
                continue
            try:
                images, _, gt, _ = load_sequence(resolve(seq), N)
            except Exception as e:  # noqa: BLE001  (e.g. a 7-Scenes download that keeps failing)
                print(f"skip {seq}: {type(e).__name__}", flush=True)
                failed.add(seq)
                continue
            gray = (0.299 * images[:, 0] + 0.587 * images[:, 1] + 0.114 * images[:, 2]).numpy()
            S = len(gray)
            t0 = time.time()
            mt = A.sift_matches(gray, A.judge_pairs(S, JUDGE["max_pairs"], JUDGE["ref_S"]), scale=JUDGE["scale"], iters=JUDGE["iters"],
                                threads=JUDGE["threads"])
            t_judge[(seq, N)] = time.time() - t0
            np.savez(cf, mt=np.array(mt, dtype=object), t=t_judge[(seq, N)], gt=gt)
        tr = {r: ex[r]["time"] for r in REFS if r in ex}
        for ea, eb in PAIRS:
            if ea not in ex or eb not in ex:
                continue
            ra, rb = ex[ea], ex[eb]
            da = dict(w2c=w2c44(ra["w2c"]), kfit=ra["kfit"])
            db = dict(w2c=w2c44(rb["w2c"]), kfit=rb["kfit"])
            t0 = time.time()
            sa, sb = A.epi_scores([da, db], mt)
            tj = t_judge[(seq, N)] + time.time() - t0
            cA, cB = np.linalg.inv(da["w2c"]), np.linalg.inv(db["w2c"])
            T = ra["time"] + rb["time"] + tj
            cand = {"A": (cA, ra["time"]), "B": (cB, rb["time"]),
                    "sel": (cB if sb["epi1"] >= sa["epi1"] else cA, T)}
            avg = fuse(cA, cB, 0.75)
            cand["avg 0.75"] = (avg, ra["time"] + rb["time"])
            cand["avg 0.5"] = (fuse(cA, cB, 0.5), ra["time"] + rb["time"])
            cand[f"sel|avg M{M}"] = ((cB if sb["epi1"] >= sa["epi1"] else cA) if abs(sb["epi1"] - sa["epi1"]) > M
                                     else avg, T)
            cand["oracle"] = (cB if rb["auc30"] >= ra["auc30"] else cA, T)
            for name, (c, t) in cand.items():
                pm = mp.pose_metrics_multi(np.linalg.inv(c), gt) if name not in ("A", "B", "oracle") else None
                if name == "A":
                    a30, a5 = ra["auc30"], ra["auc5"]
                elif name == "B":
                    a30, a5 = rb["auc30"], rb["auc5"]
                elif name == "oracle":
                    a30, a5 = max(ra["auc30"], rb["auc30"]), (ra if ra["auc30"] > rb["auc30"] else rb)["auc5"]
                else:
                    a30, a5 = pm["auc30"], pm["auc5"]
                for dom in (domain(seq), "all"):
                    res[(ea, eb, N, dom)][name].append((a30, a5, t, tr.get("ext:pi3", np.nan),
                                                        tr.get("ext:da3g-na-h16", np.nan)))
    for (ea, eb, N, dom), R in sorted(res.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1], kv[0][3])):
        print(f"\n### N={N} {dom:8s} A={ea}  B={eb}  (n={len(R['A'])})")
        print("    name             AUC30   AUC5   time  vs pi3  vs DA3-G")
        for name, v in R.items():
            v = np.array(v, dtype=float)
            sp = np.exp(np.nanmean(np.log(v[:, 3] / v[:, 2])))
            sg = np.exp(np.nanmean(np.log(v[:, 4] / v[:, 2])))
            print(f"    {name:15s} {v[:, 0].mean():6.2f} {v[:, 1].mean():6.2f} {v[:, 2].mean():6.1f}  {sp:5.2f}x  {sg:5.2f}x")
    tj = np.array(list(t_judge.values()))
    print(f"\njudge (SIFT + MAGSAC, this CPU): mean {tj.mean():.2f}s, max {tj.max():.2f}s over {len(tj)} (seq, N)")


if __name__ == "__main__":
    main()
