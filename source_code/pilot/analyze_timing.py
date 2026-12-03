"""Same-machine timing (section 17): every method in ONE Kaggle kernel (one T4), after an untimed warm-up sequence.

    python pilot/analyze_timing.py [kaggle_out/tm-*]

For each N: per configuration, the geo-mean time ratio against VGGT (B1), against the fastest external method, and the
mean ΔAUC@30 against VGGT and against the most accurate method, all on the same sequences of the same kernel."""
import collections
import glob
import json
import math
import sys
from pathlib import Path

WARMUP = {"7scenes:chess/seq-01"}
HERE = Path(__file__).resolve().parent
dirs = sys.argv[1:] or sorted(glob.glob(str(HERE / "kaggle_out" / "tm-*")))

for d in dirs:
    rows = {}
    for f in Path(d).rglob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("seq") not in WARMUP and "time" in r:
                    rows[(r["seq"], r["N"], r["config"])] = r  # latest wins
    print(f"### {Path(d).name}  (warm-up {', '.join(WARMUP)} excluded)")
    for N in sorted({k[1] for k in rows}):
        cfgs = sorted({k[2] for k in rows if k[1] == N}, key=lambda c: (c != "B1", c.startswith("ext:"), c))
        seqs = sorted({k[0] for k in rows if k[1] == N and k[2] == "B1"})
        if not seqs:
            continue
        ext = [c for c in cfgs if c.startswith("ext:") and "@" not in c]  # ext:pi3@<cfg> is ours (section 18)
        def stats(c, ref):
            common = [s for s in seqs if (s, N, c) in rows and (s, N, ref) in rows]
            if not common:
                return None
            sp = math.exp(sum(math.log(rows[(s, N, ref)]["time"] / rows[(s, N, c)]["time"]) for s in common) / len(common))
            da = sum(rows[(s, N, c)]["auc30"] - rows[(s, N, ref)]["auc30"] for s in common) / len(common)
            return sp, da, len(common)
        fastest = max(ext, key=lambda c: (stats(c, "B1") or (0, 0, 0))[0], default=None)
        best = max(ext, key=lambda c: (stats(c, "B1") or (0, -99, 0))[1], default=None)
        print(f"N={N}  ({len(seqs)} seqs)  fastest external: {fastest}   most accurate external: {best}")
        print(f"   {'config':42s} {'t[s]':>6s} {'xVGGT':>6s} {'dAUC':>6s} | {'x' + 'fastest':>9s} {'dAUC':>6s} | {'x' + 'best':>6s} {'dAUC':>6s}  peakGB")
        for c in cfgs:
            st = stats(c, "B1")
            if st is None:
                continue
            ts = [rows[(s, N, c)]["time"] for s in seqs if (s, N, c) in rows]
            pk = max(rows[(s, N, c)].get("peak_gb", 0) for s in seqs if (s, N, c) in rows)
            f = stats(c, fastest) if fastest else None
            b = stats(c, best) if best else None
            fs = f"{f[0]:8.2f}x {f[1]:+6.2f}" if f else " " * 16
            bs = f"{b[0]:5.2f}x {b[1]:+6.2f}" if b else " " * 13
            print(f"   {c:42s} {sum(ts) / len(ts):6.2f} {st[0]:5.2f}x {st[1]:+6.2f} | {fs} | {bs}  {pk:5.1f}")
        print()
