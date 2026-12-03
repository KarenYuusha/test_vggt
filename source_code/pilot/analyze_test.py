"""Fresh test set (section 19): 11 sequences never used for any design decision, in this project or in tfvggt-repo.
Run ONCE with the configurations frozen on 2026-11-24; the pre-registered criteria T1-T5 are checked here.

    python pilot/analyze_test.py [pilot/kaggle_out]

Every configuration of a sequence ran in the same kernel (one T4) after an untimed warm-up pass (--warmup), so the
per-sequence time ratios are same-machine ratios (geometric mean over sequences)."""
import json
import sys
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

TEST = ["7scenes:office/seq-10", "7scenes:redkitchen/seq-08", "7scenes:redkitchen/seq-11", "7scenes:redkitchen/seq-13",
        "tum:fr2_large_no_loop", "tum:fr2_metallic_sphere", "tum:fr2_metallic_sphere2",
        "tum:fr2_flowerbouquet_brownbackground", "tum:fr3_str_notex_near", "tum:fr3_structure_notexture_far",
        "tum:fr3_nostructure_texture_far"]
PI3, FLASH, FAST, VGGT, PRIOR = "ext:pi3", "ext:flashvggt", "ext:fastvggt", "B1", "tf:FULL-kb4"
OURS_A, OURS_F = "ext:pi3@AVU-u5", "ext:pi3@A10-band9-24@AVU-u5"
VGGT_FAST = {50: "A10-band9-24-dpt-h16@AVU-u5-spqs", 100: "A10-band9-24-dpt-h16@AVU-u5-spqs",
             200: "A10-band9-24@AVU-c24-g4Sc2k9s-kb2"}
NAMES = {OURS_A: "π³ + AVU (ours)", OURS_F: "π³ + CoFi + AVU (ours)", PI3: "π³", FLASH: "FlashVGGT",
         FAST: "FastVGGT", VGGT: "VGGT", PRIOR: "VGGT + prior (ours)"}
FAILED = 20.0  # secondary analysis: drop sequences where every method has AUC@30 below this

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "kaggle_out"
by = {}
for f in sorted(root.glob("te-*/**/*.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("seq") in TEST and "auc30" in r:
                by[(r["seq"], r["N"], r["config"])] = r
Ns = sorted({k[1] for k in by})
print(f"{len(by)} rows, {len({k[0] for k in by})}/{len(TEST)} sequences, N = {Ns}")


def geo(xs):
    return float(np.exp(np.mean(np.log(xs)))) if xs else float("nan")


def stats(c, ref, N, seqs=None):
    ps = [s for s in (seqs or TEST) if (s, N, c) in by and (s, N, ref) in by]
    if not ps:
        return None
    a, b = [by[(s, N, c)] for s in ps], [by[(s, N, ref)] for s in ps]
    d30 = [x["auc30"] - y["auc30"] for x, y in zip(a, b)]
    return dict(n=len(ps), d30=float(np.mean(d30)), worst=min(d30), wins=sum(d > 0 for d in d30),
                d5=float(np.mean([x["auc5"] - y["auc5"] for x, y in zip(a, b)])),
                absrel=geo([x["absrel"] / y["absrel"] for x, y in zip(a, b)]),
                chamfer=geo([x["chamfer"] / y["chamfer"] for x, y in zip(a, b)]),
                speed=geo([y["time"] / x["time"] for x, y in zip(a, b)]))


def fmt(st, key, f="{:+.2f}"):
    return f.format(st[key]) if st else "-"


for N in Ns:
    cfgs = [OURS_A, OURS_F, PI3, FLASH, FAST, VGGT, PRIOR, VGGT_FAST.get(N, "")]
    cfgs = [c for c in cfgs if any((s, N, c) in by for s in TEST)]
    print(f"\n### N = {N}")
    print("| method | n | AUC@30 | ΔAUC@30 vs π³ (worst, wins) | vs VGGT | ΔAUC@5 vs π³ | AbsRel / Chamfer vs π³ "
          "| speed vs VGGT | vs π³ | vs FlashVGGT |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in cfgs:
        p, v, fl = stats(c, PI3, N), stats(c, VGGT, N), stats(c, FLASH, N)
        mean30 = np.mean([by[(s, N, c)]["auc30"] for s in TEST if (s, N, c) in by])
        n = sum((s, N, c) in by for s in TEST)
        pp = f"{p['d30']:+.2f} ({p['worst']:+.2f}, {p['wins']}/{p['n']})" if p else "-"
        geo_ = f"×{p['absrel']:.2f} / ×{p['chamfer']:.2f}" if p else "-"
        print(f"| {NAMES.get(c, c)} | {n} | {mean30:.2f} | {pp} | {fmt(v, 'd30')} | {fmt(p, 'd5')} | {geo_} | "
              f"{fmt(v, 'speed', '{:.2f}×')} | {fmt(p, 'speed', '{:.2f}×')} | {fmt(fl, 'speed', '{:.2f}×')} |")
    print(f"\nPer sequence at N={N}: AUC@30 of π³, then Δ vs π³")
    for s in TEST:
        if (s, N, PI3) not in by:
            continue
        p30 = by[(s, N, PI3)]["auc30"]
        cells = [f"{by[(s, N, c)]['auc30'] - p30:+7.2f}" if (s, N, c) in by else "      -" for c in cfgs if c != PI3]
        print(f"   {s:40s} {p30:6.2f} " + " ".join(cells))
    print("   columns: " + ", ".join(NAMES.get(c, c) for c in cfgs if c != PI3))


def check(label, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    return ok


def verdicts(seqs=None):
    res = {}
    for N in Ns:
        a, f = stats(OURS_A, PI3, N, seqs), stats(OURS_F, PI3, N, seqs)
        if a is None:
            continue
        res.setdefault("T1", []).append(check(f"T1 N={N}", a["d30"] >= -0.5 and a["d5"] >= -1.0,
                                              f"π³+AVU vs π³ AUC@30 {a['d30']:+.2f} (≥ -0.5), AUC@5 {a['d5']:+.2f} (≥ -1.0)"))
        for ref in (FLASH, FAST):
            st = stats(OURS_A, ref, N, seqs)
            if st:
                res.setdefault("T2", []).append(check(
                    f"T2 N={N} vs {NAMES[ref]}", st["d30"] > 0 and st["d5"] > 0,
                    f"AUC@30 {st['d30']:+.2f}, AUC@5 {st['d5']:+.2f} (both > 0)"))
        st = stats(OURS_A, VGGT, N, seqs)
        if st:
            res.setdefault("T2", []).append(check(f"T2 N={N} vs VGGT", st["d30"] > 0, f"AUC@30 {st['d30']:+.2f} (> 0)"))
        need = {50: 1.3, 200: 1.8}.get(N)
        if need:
            res.setdefault("T3", []).append(check(f"T3 N={N} speed", a["speed"] >= need,
                                                  f"π³+AVU {a['speed']:.2f}× π³ (≥ {need}×)"))
        sf = stats(OURS_F, FLASH, N, seqs)
        if N <= 100 and sf and f:
            res.setdefault("T3", []).append(check(
                f"T3 N={N} fast", sf["speed"] >= 1.0 and f["d30"] >= -1.0,
                f"π³+CoFi+AVU {sf['speed']:.2f}× FlashVGGT (≥ 1.0×), AUC@30 vs π³ {f['d30']:+.2f} (≥ -1.0)"))
        pr = stats(PRIOR, VGGT, N, seqs)
        if pr:
            res.setdefault("T4", []).append(check(f"T4 N={N}", pr["d30"] > 0, f"VGGT+prior vs VGGT {pr['d30']:+.2f} (> 0)"))
        res.setdefault("T5", []).append(check(f"T5 N={N}", a["worst"] >= -2.0,
                                              f"π³+AVU worst vs π³ {a['worst']:+.2f} (≥ -2.0)"))
    for k in sorted(res):
        print(f"  => {k}: {'TRUE' if all(res[k]) else 'FALSE'} ({sum(res[k])}/{len(res[k])})")


print("\n## Pre-registered criteria, all 11 sequences (primary)")
verdicts()
ok = [s for s in TEST if any(max((by[(s, N, c)]["auc30"] for c in (PI3, VGGT, FLASH) if (s, N, c) in by), default=0)
                             >= FAILED for N in Ns)]
dropped = sorted(s for s in set(TEST) - set(ok) if any(k[0] == s for k in by))
print(f"\n## Secondary: without sequences where every method stays below AUC@30 {FAILED} "
      f"(dropped: {', '.join(dropped) or 'none'})")
verdicts(ok)
