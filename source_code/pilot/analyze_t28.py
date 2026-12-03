"""Section 28: the pre-registered one-shot test on Bonn RGB-D Dynamic of the five-reference consensus against all eight
official DA3-G settings.

    python pilot/analyze_t28.py [pilot/kaggle_out]

Set (fixed in proposal 28.3 before any model ran on it): B = all 26 Bonn RGB-D Dynamic sequences (bonn:<name>),
N in {50, 100} -> 52 cells. A sequence with fewer than 100 frames that have depth and ground truth is dropped and listed.
Officials (DA3's reference strategies x pose source): first, sb, mid, ssr (camera decoder) and ray, ray-sb, ray-mid,
ray-ssr (use_ray_pose; pooled ray solve -rayp8).
Ours: A5 = ext:da3g-h16-rayp8-mref0.25.mid.75.100-vr-wv-tau1 (references at 0 / 25 / 50 (DA3's S // 2) / 75 / 100 %
of the sequence, ray output, self-consistency-weighted votes, tau = 1 deg); M = the section-27 consensus
ext:da3g-h16-rayp8-mref0.100.sb-vr-wv-tau2.
Hypotheses (one-sided Wilcoxon on per-cell AUC@30 differences; holds when mean > 0 and p < 0.05):
  H64 (primary)   B: A5 > ray-mid (the official setting with the best pooled mean on the 178 development cells);
  H65 (secondary) B: A5 > first / sb / mid / ssr / ray / ray-sb / ray-ssr (seven tests);
  H66 (secondary) B: A5 > the official setting with the best mean on B (picked post hoc);
  H67 (secondary) B: A5 > M;
  H68 (secondary) B: AUC@5 A5 > ray-mid;
  H69 (secondary) B, N = 50 and N = 100 separately: A5 > ray-mid (two tests);
  H70 (criterion) B: at most 10% of cells with A5 - ray-mid < -1 AUC@30.
The secondary p-values are Holm-adjusted together (12 tests).

Addendum (proposal 28.4, registered before any Bonn result was seen): A5g = gated A5, computed from A5's saved members.
If the middle reference's two trajectories (camera decoder, ray head) disagree by <= 1 deg (rel_dis), output its ray
trajectory (= ray-mid, time = the ray-mid row's); else output A5 (time = A5's). Own family:
  H71 B: A5g > ray-mid;  H72 B: at most 10% of cells with A5g - ray-mid < -1;  H73 B: mean time of A5g <= 2.5 x ray-mid."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_mt as A  # noqa: E402  (wilcoxon_greater, holm, compare, line, load)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

OFFICIAL = {**A.OFFICIAL, "ray-mid": "ext:da3g-h16-rayp8-mid", "ray-ssr": "ext:da3g-h16-rayp8-ssr"}
OURS = {"A5": "ext:da3g-h16-rayp8-mref0.25.mid.75.100-vr-wv-tau1", "M": "ext:da3g-h16-rayp8-mref0.100.sb-vr-wv-tau2"}
BONN = [f"bonn:{s}" for s in (
    "balloon", "balloon2", "balloon_tracking", "balloon_tracking2", "crowd", "crowd2", "crowd3", "kidnapping_box",
    "kidnapping_box2", "moving_nonobstructing_box", "moving_nonobstructing_box2", "moving_obstructing_box",
    "moving_obstructing_box2", "person_tracking", "person_tracking2", "placing_nonobstructing_box",
    "placing_nonobstructing_box2", "placing_nonobstructing_box3", "placing_obstructing_box",
    "removing_nonobstructing_box", "removing_nonobstructing_box2", "removing_obstructing_box", "synchronous",
    "synchronous2", "static", "static_close_far")]
NS = (50, 100)
PRIMARY_REF = "ray-mid"
assert len(BONN) == 26 and len(OFFICIAL) == 8


GATE = 1.0  # deg (28.4)
MID = (4, 5)  # A5's members: [cam, ray] x refs (0, 25, mid, 75, 100) -> the middle reference's pair


def gated(members, gt, a5, t_raymid, gate=GATE):
    """A5g for one cell: members = A5's c2w trajectories [S, 4, 4] in member order, gt = GT c2w, a5 = A5's
    (auc30, auc5, time). -> ((auc30, auc5, time), exited)"""
    import mixres_pilot as mp
    import mref
    c, r = members[MID[0]], members[MID[1]]
    if mref.rel_dis(c, r) <= gate:
        m = mp.pose_metrics_multi(np.linalg.inv(r), gt)
        return (m["auc30"], m["auc5"], t_raymid), True
    return a5, False


def table(by, seqs):
    from analyze_arb import w2c44
    cfg = {**OFFICIAL, **OURS}
    res = {k: {n: (ex[c]["auc30"], ex[c]["auc5"], ex[c]["time"]) for n, c in cfg.items() if c in ex}
           for k, ex in by.items() if k[0] in seqs}
    for k, row in res.items():
        r = by[k].get(OURS["A5"])
        if r and "A5" in row and "ray-mid" in row and "w2c_all" in r.get("mref", {}) and "gt_c2w" in r:
            W = [np.linalg.inv(w2c44(w)) for w in r["mref"]["w2c_all"]]
            row["A5g"], ex_ = gated(W, w2c44(r["gt_c2w"]), row["A5"], row["ray-mid"][2])
            row["_exit"] = ex_
    return res


def addendum(B, ref=PRIMARY_REF):
    c = A.compare(B, "A5g", ref)
    ks = [k for k in B if "A5g" in B[k] and ref in B[k]]
    full = np.mean([not B[k]["_exit"] for k in ks]) if ks else np.nan
    tr = np.mean([B[k]["A5g"][2] for k in ks]) / np.mean([B[k][ref][2] for k in ks]) if ks else np.nan
    lim = int(np.floor(0.10 * c["n"]))
    v = {"H71": bool(c["n"] and c["mean"] > 0 and c["p"] < 0.05), "H72": bool(c["n"] and c["n_bad"] <= lim),
         "H73": bool(ks and tr <= 2.5)}
    print(f"\n## addendum 28.4: A5g (gate {GATE} deg on the middle reference's two heads): full A5 on {full:.0%} of cells")
    print(A.line(f"A5g vs {ref}", c), "->", "TRUE" if v["H71"] else "FALSE", "(H71)")
    print(f"  H72 cells with A5g - {ref} < -1: {c['n_bad']}/{c['n']} (limit {lim}) -> {'TRUE' if v['H72'] else 'FALSE'}")
    print(f"  H73 mean time A5g / {ref} = {tr:.2f} (limit 2.5) -> {'TRUE' if v['H73'] else 'FALSE'}")
    print(A.line("A5g vs A5 (report)", A.compare(B, "A5g", "A5")))
    for N in NS:
        print(A.line(f"[N={N}] A5g vs {ref} (report)", A.compare(B, "A5g", ref, cells=[k for k in B if k[1] == N])))
    return v


def report(res, seqs=BONN, names=None):
    names = names or [*OFFICIAL, *OURS]
    want = [(s, N) for s in seqs for N in NS]
    miss = [(s, N, n) for s, N in want for n in names if n not in res.get((s, N), {})]
    print(f"\n## set B: {len(seqs)} sequences, {sum(1 for k in want if k in res)}/{len(want)} cells with rows; "
          f"missing (seq, N, setting): {len(miss)}", miss[:12])
    print("### per N: setting  n  AUC@30  AUC@5  time(s)")
    for N in NS:
        print(f"N={N}")
        for n in names:
            v = np.array([res[k][n] for k in res if k[1] == N and n in res[k]])
            if len(v):
                print(f"  {n:8s} {len(v):3d}  {v[:, 0].mean():6.2f}  {v[:, 1].mean():6.2f}  {v[:, 2].mean():7.1f}")
    print("### ours vs every official setting (AUC@30; speed = official time / ours)")
    for o in OURS:
        for b in OFFICIAL:
            c = A.compare(res, o, b)
            if c["n"]:
                print(A.line(f"{o} vs {b}", c))
    print(A.line("A5 vs M", A.compare(res, "A5", "M")))
    c = A.compare(res, "A5", PRIMARY_REF)
    if c["n"]:
        o = np.argsort(c["d"])
        print(f"  worst cells A5 vs {PRIMARY_REF}:", [(f"{c['ks'][i][0]} N={c['ks'][i][1]}", round(float(c["d"][i]), 2)) for i in o[:6]])
        print(f"  best cells A5 vs {PRIMARY_REF}: ", [(f"{c['ks'][i][0]} N={c['ks'][i][1]}", round(float(c["d"][i]), 2)) for i in o[-6:]])
    return res


def hypotheses(B, ref=PRIMARY_REF):
    offs = [n for n in OFFICIAL if any(n in B[k] for k in B)]
    best = max(offs, key=lambda n: np.mean([B[k][n][0] for k in B if n in B[k]])) if B else ref
    H = {"H64": A.compare(B, "A5", ref)}
    for b in [o for o in OFFICIAL if o != ref]:
        H[f"H65 {b}"] = A.compare(B, "A5", b)
    H["H66"] = A.compare(B, "A5", best)
    H["H67"] = A.compare(B, "A5", "M")
    H["H68"] = A.compare(B, "A5", ref, metric=1)
    for N in NS:
        H[f"H69 N={N}"] = A.compare(B, "A5", ref, cells=[k for k in B if k[1] == N])
    what = {"H64": f"A5 > {ref}", "H66": f"A5 > best official on B ({best})", "H67": "A5 > M (section 27)",
            "H68": f"AUC@5 A5 > {ref}", **{f"H65 {b}": f"A5 > {b}" for b in OFFICIAL},
            **{f"H69 N={N}": f"[N={N}] A5 > {ref}" for N in NS}}
    sec = [h for h in H if h != "H64"]
    adj = dict(zip(sec, A.holm(np.nan_to_num(np.array([H[h]["p"] for h in sec], dtype=float), nan=1.0))))
    print("\n## pre-registered hypotheses (holds: mean > 0 and p < 0.05; secondary also Holm-adjusted, 12 tests)")
    verdict = {}
    for h, c in H.items():
        ok = bool(c["n"] > 0 and c["mean"] > 0 and c["p"] < 0.05)
        if h != "H64":
            ok_h = bool(c["n"] and c["mean"] > 0 and adj[h] < 0.05)
            extra = f", Holm p {adj[h]:.2g} -> {'TRUE' if ok_h else 'FALSE'}"
        else:
            ok_h, extra = ok, ""
        verdict[h] = ok_h
        print(f"  {h:10s} {what.get(h, h)}: n={c['n']} mean {c['mean']:+.2f} med {c['med']:+.2f} wins {c['wins']}/{c['n']} "
              f"worst {c['worst']:+.2f} speed {c['speed']:.2f}x p {c['p']:.2g} -> {'TRUE' if ok else 'FALSE'}{extra}")
    c = A.compare(B, "A5", ref)
    lim = int(np.floor(0.10 * c["n"]))
    verdict["H70"] = bool(c["n"] and c["n_bad"] <= lim)
    print(f"  H70        cells with A5 - {ref} < -1 AUC@30: {c['n_bad']}/{c['n']} (limit {lim}) -> "
          f"{'TRUE' if verdict['H70'] else 'FALSE'}")
    return verdict


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kaggle_out"
    B = report(table(A.load(root, ("t28-", "t28r-")), set(BONN)))  # t28r = re-run of crashed cells, if any
    hypotheses(B)
    addendum(B)


if __name__ == "__main__":
    main()
