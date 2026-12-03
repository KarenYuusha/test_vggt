"""Label-free arbitration scores (section 23) from arbiter_probe.py dumps, and how well each selects the better expert.

    python pilot/arbiter_scores.py <rows.jsonl> <dump dir> [expert_a expert_b]

For each expert's prediction of a sequence (world points / depth on a stride-4 grid, w2c):
  K_j      per-frame pinhole fitted by least squares to the frame's own camera-space points
  geo@t    frames i -> j (|i - j| in D_PAIRS, both directions): frame i's world points projected into frame j; inlier
           when |z - depth_j(u, v)| / depth_j(u, v) < t; score = inlier fraction of the projected points that land in
           view (geo) or of all points (geoc: out-of-view counts as outlier)
  photo    same projection; |gray_i - gray_j(u, v)| (bilinear, full-resolution images), clipped at 0.2; mean over the
           in-view points (photo) or with out-of-view points at 0.2 (photoc)
The selector picks, per (seq, N), the expert with the better score; reported per domain against each expert alone and
the oracle (per-sequence best)."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
D_PAIRS = (1, 2, 4)
EPI_V = 4  # version of the epipolar scores in the cache (2: CLAHE + low contrast threshold, 3: + MAGSAC F filter)
ST = 4  # grid stride of the scored pixels (as arbiter_probe dumps)


def slug(s):
    return re.sub(r"[^A-Za-z0-9.-]+", "_", s)


def fit_K(pc, st):
    """pc [S,h,w,3] camera-space points on the stride-st grid -> fx, fy, cx, cy [S] (least squares, z > 0)"""
    S, h, w, _ = pc.shape
    v, u = torch.meshgrid(torch.arange(h, device=pc.device) * st, torch.arange(w, device=pc.device) * st, indexing="ij")
    out = []
    for j in range(S):
        z = pc[j, ..., 2]
        m = z > 1e-6
        a = pc[j, ..., 0][m] / z[m]
        b = pc[j, ..., 1][m] / z[m]
        A = torch.stack([a, torch.ones_like(a)], 1)
        fx, cx = torch.linalg.lstsq(A, u[m].float()[:, None]).solution[:, 0]
        B = torch.stack([b, torch.ones_like(b)], 1)
        fy, cy = torch.linalg.lstsq(B, v[m].float()[:, None]).solution[:, 0]
        out.append(torch.stack([fx, fy, cx, cy]))
    return torch.stack(out)


def sample(img, u, v, H, W):
    """img [C,h,w], pixel coords (u, v) of a H x W image (img may be a stride grid of it) -> [C, n]"""
    h, w = img.shape[-2:]
    gx = (u + 0.5) / W * 2 - 1
    gy = (v + 0.5) / H * 2 - 1
    grid = torch.stack([gx, gy], -1)[None, None]
    return F.grid_sample(img[None], grid, mode="bilinear", align_corners=False)[0, :, 0]


@torch.no_grad()
def scores(d, gray, dev="cpu"):
    """d: npz dict of one expert; gray [S,H,W] full-resolution gray images -> dict of scores"""
    st = int(d["stride"])
    w2c = torch.tensor(d["w2c"], device=dev).float()
    pts = torch.tensor(d["points"], device=dev).float()
    dep = torch.tensor(d["depth"], device=dev).float()
    S, h, w, _ = pts.shape
    H, W = gray.shape[-2:]
    g = torch.tensor(gray, device=dev).float()
    R, t = w2c[:, :3, :3], w2c[:, :3, 3]
    pc = torch.einsum("sij,shwj->shwi", R, pts) + t[:, None, None]
    K = fit_K(pc, st)
    vv, uu = torch.meshgrid(torch.arange(h, device=dev) * st, torch.arange(w, device=dev) * st, indexing="ij")
    acc = defaultdict(list)
    for dd in D_PAIRS:
        for i in range(S):
            for j in (i - dd, i + dd):
                if j < 0 or j >= S:
                    continue
                X = torch.einsum("ij,hwj->hwi", R[j], pts[i]) + t[j]
                z = X[..., 2]
                fx, fy, cx, cy = K[j]
                u = fx * X[..., 0] / z.clamp_min(1e-6) + cx
                v = fy * X[..., 1] / z.clamp_min(1e-6) + cy
                inv = (z > 1e-6) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
                n = inv.numel()
                if inv.sum() < 10:
                    for k in ("geo05", "geo02", "photo"):
                        acc[k].append(np.nan)
                    for k, val in (("geoc05", 0.0), ("geoc02", 0.0), ("photoc", 0.2), ("valid", 0.0)):
                        acc[k].append(val)
                    continue
                uu_, vv_ = u[inv], v[inv]
                dj = sample(dep[j][None], uu_, vv_, H, W)[0]
                rel = (z[inv] - dj).abs() / dj.abs().clamp_min(1e-6)
                gi = g[i][vv[inv], uu[inv]]
                gj = sample(g[j][None], uu_, vv_, H, W)[0]
                pe = (gi - gj).abs().clamp_max(0.2)
                nv = inv.sum().item()
                acc["valid"].append(nv / n)
                for th, k in ((0.05, "05"), (0.02, "02")):
                    ins = (rel < th).float().sum().item()
                    acc["geo" + k].append(ins / nv)
                    acc["geoc" + k].append(ins / n)
                acc["photo"].append(pe.mean().item())
                acc["photoc"].append((pe.sum().item() + 0.2 * (n - nv)) / n)
    out = {k: float(np.nanmean(v)) for k, v in acc.items()}
    out["conf"] = float(np.mean(d["conf"].astype(np.float32)))
    return out


@torch.no_grad()
def cross_scores(ds, gray, dev="cpu"):
    """Pose-only scores, free of each expert's own depth / intrinsics quality: for every depth source s (each expert's
    camera-space points, depth and fitted K) and every pose expert e, frame i's source points are moved into frame j by
    e's relative pose (translation rescaled to s's depth scale by the median depth ratio) and compared with frame j
    (source depth: xgeo, gray image: xphoto). Same pixels, depth and K for every e under a source; averaged over the
    sources. ds: list of npz dicts (one per expert) -> list (per expert) of score dicts."""
    st = int(ds[0]["stride"])
    H, W = gray.shape[-2:]
    g = torch.tensor(gray, device=dev).float()
    T = [torch.tensor(d["w2c"], device=dev).float() for d in ds]
    dep = [torch.tensor(d["depth"], device=dev).float() for d in ds]
    pc = [torch.einsum("sij,shwj->shwi", t[:, :3, :3], torch.tensor(d["points"], device=dev).float()) + t[:, :3, 3][:, None, None]
          for t, d in zip(T, ds)]
    S, h, w, _ = pc[0].shape
    vv, uu = torch.meshgrid(torch.arange(h, device=dev) * st, torch.arange(w, device=dev) * st, indexing="ij")
    out = [defaultdict(list) for _ in ds]
    for s in range(len(ds)):
        K = fit_K(pc[s], st)
        for e in range(len(ds)):
            m = (dep[s] > 1e-6) & (dep[e] > 1e-6)
            lam = (dep[s][m] / dep[e][m]).median() if m.any() else torch.tensor(1.0, device=dev)
            R, t = T[e][:, :3, :3], T[e][:, :3, 3]
            acc = defaultdict(list)
            for dd in D_PAIRS:
                for i in range(S):
                    for j in (i - dd, i + dd):
                        if j < 0 or j >= S:
                            continue
                        Rji = R[j] @ R[i].T
                        tji = (t[j] - Rji @ t[i]) * lam
                        X = torch.einsum("ij,hwj->hwi", Rji, pc[s][i]) + tji
                        z = X[..., 2]
                        fx, fy, cx, cy = K[j]
                        u = fx * X[..., 0] / z.clamp_min(1e-6) + cx
                        v = fy * X[..., 1] / z.clamp_min(1e-6) + cy
                        inv = (z > 1e-6) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1) & (pc[s][i][..., 2] > 1e-6)
                        n = inv.numel()
                        nv = int(inv.sum())
                        if nv < 10:
                            acc["xgeo05"].append(np.nan), acc["xphoto"].append(np.nan), acc["xphotoc"].append(0.2)
                            acc["xgeoc05"].append(0.0)
                            continue
                        dj = sample(dep[s][j][None], u[inv], v[inv], H, W)[0]
                        rel = (z[inv] - dj).abs() / dj.abs().clamp_min(1e-6)
                        pe = (g[i][vv[inv], uu[inv]] - sample(g[j][None], u[inv], v[inv], H, W)[0]).abs().clamp_max(0.2)
                        ins = float((rel < 0.05).float().sum())
                        acc["xgeo05"].append(ins / nv)
                        acc["xgeoc05"].append(ins / n)
                        acc["xphoto"].append(float(pe.mean()))
                        acc["xphotoc"].append((float(pe.sum()) + 0.2 * (n - nv)) / n)
            for k, v in acc.items():
                out[e][k].append(float(np.nanmean(v)))
                out[e][f"{k}_s{s}"] = float(np.nanmean(v))
    return [{k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in o.items()} for o in out]


def judge_pairs(S, max_pairs=None, ref_S=None):
    """frame pairs of the epipolar judge: (i, i + d) for d in D_PAIRS; with max_pairs, an even subset (deterministic).
    ref_S: gaps scaled by round(S / ref_S) so the temporal baseline stays that of ref_S frames (short baselines at large
    N make the epipolar test blind to translation errors)."""
    k = max(1, round(S / ref_S)) if ref_S else 1
    pairs = [(i, i + d * k) for d in D_PAIRS for i in range(S - d * k)]
    if max_pairs and len(pairs) > max_pairs:
        pairs = [pairs[k] for k in np.linspace(0, len(pairs) - 1, max_pairs).round().astype(int)]
    return pairs


def sift_matches(gray, pairs, nfeat=2000, ratio=0.8, verify=True, scale=1.0, iters=10000, threads=1):
    """SIFT + ratio-test matches for the given frame pairs: {(i, j): (x_i [n,2], x_j [n,2])} (pixels of the full image).
    CLAHE and a low contrast threshold: ETH3D frames are dark (plain SIFT finds ~10 keypoints on sofa_3). scale < 1:
    keypoints on a downscaled image (coordinates mapped back); threads > 1: frames / pairs in a thread pool (OpenCV
    releases the GIL)."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    need = sorted({f for p in pairs for f in p})

    def detect(f):
        im = (np.clip(gray[f], 0, 1) * 255).astype(np.uint8)
        if scale != 1.0:
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        k, d = cv2.SIFT_create(nfeatures=nfeat, contrastThreshold=0.01).detectAndCompute(
            cv2.createCLAHE(3.0, (8, 8)).apply(im), None)
        return f, (np.float32([p.pt for p in k]).reshape(-1, 2) / scale, d)

    def match(pair):
        i, j = pair
        (pi, di), (pj, dj) = kd[i], kd[j]
        if di is None or dj is None or len(di) < 8 or len(dj) < 8:
            return pair, None
        mm = [m for m, n in (x for x in cv2.BFMatcher(cv2.NORM_L2).knnMatch(di, dj, k=2) if len(x) == 2)
              if m.distance < ratio * n.distance]
        if len(mm) < 15:
            return pair, None
        a, b = pi[[m.queryIdx for m in mm]], pj[[m.trainIdx for m in mm]]
        if verify:  # model-free geometric verification: matches consistent with SOME fundamental matrix (MAGSAC)
            F_, inl = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 1.0 / scale, 0.999, iters)
            if F_ is None or inl is None or inl.sum() < 15:
                return pair, None
            a, b = a[inl.ravel() > 0], b[inl.ravel() > 0]
        return pair, (a, b)

    with ThreadPoolExecutor(max(1, threads)) as ex:
        kd = dict(ex.map(detect, need))
        out = {p: v for p, v in ex.map(match, pairs) if v is not None}
    return out


def _Kmat(k):
    return np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]])


def _sampson(T, Kc, i, j, xi, xj):
    """Sampson distances (px) of matches xi -> xj under the relative pose of w2c T (frame i -> j) and per-frame K"""
    Rji = T[j][:3, :3] @ T[i][:3, :3].T
    tji = T[j][:3, 3] - Rji @ T[i][:3, 3]
    tji = tji / max(np.linalg.norm(tji), 1e-12)
    tx = np.array([[0, -tji[2], tji[1]], [tji[2], 0, -tji[0]], [-tji[1], tji[0], 0]])
    F_ = np.linalg.inv(_Kmat(Kc[j])).T @ tx @ Rji @ np.linalg.inv(_Kmat(Kc[i]))
    a = np.c_[xi, np.ones(len(xi))]
    b = np.c_[xj, np.ones(len(xj))]
    Fa, Ftb = a @ F_.T, b @ F_
    num = np.sum(b * Fa, 1) ** 2
    den = Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def expert_K(d, st=ST):
    """per-frame [fx, fy, cx, cy] fitted to the expert's own camera-space points (or its stored `kfit`)"""
    if "kfit" in d:
        return np.asarray(d["kfit"], dtype=np.float64)
    w2c = torch.tensor(d["w2c"]).float()
    pc = torch.einsum("sij,shwj->shwi", w2c[:, :3, :3], torch.tensor(d["points"]).float()) + w2c[:, :3, 3][:, None, None]
    return fit_K(pc, st).numpy().astype(np.float64)


def epi_scores(ds, matches, st=ST, taus=(1.0, 2.0, 4.0), Kp=None):
    """Epipolar check of each expert's relative poses on geometrically verified SIFT matches (no network depth
    involved): Sampson distance of x_j^T F x_i with F = K^-T [t]x R K^-1 from the expert's w2c (R, t of j relative to
    i). epi*: K = mean of the experts' least-squares intrinsics (or Kp), the same K for every expert; epo*: each expert
    with its own K. Score = inlier fraction (Sampson < tau px), mean over pairs; *med = mean of per-pair medians."""
    Ks = [expert_K(d, st) for d in ds]
    Km = np.mean(Ks, 0) if Kp is None else Kp  # [S,4] fx fy cx cy
    out = []
    for d, Ko in zip(ds, Ks):
        T = np.asarray(d["w2c"], dtype=np.float64)
        acc = defaultdict(list)
        for (i, j), (xi, xj) in matches.items():
            for pre, Kc in (("epi", Km), ("epo", Ko)):
                samp = _sampson(T, Kc, i, j, xi, xj)
                for tau in taus:
                    acc[f"{pre}{tau:g}"].append(float((samp < tau).mean()))
                acc[f"{pre}med"].append(float(np.median(samp)))
        out.append({k: float(np.mean(v)) for k, v in acc.items()})
    return out


HIGHER = {"epi1": True, "epi2": True, "epi4": True, "epimed": False, "epo1": True, "epo2": True, "epo4": True, "epomed": False, "geo05": True, "geo02": True, "geoc05": True, "geoc02": True, "photo": False, "photoc": False,
          "valid": True, "xgeo05": True, "xgeoc05": True, "xphoto": False, "xphotoc": False,
          "xgeo05_s0": True, "xgeo05_s1": True, "xphoto_s0": False, "xphoto_s1": False}


def domain(seq):
    return "7s/tum" if seq.startswith(("7scenes", "tum")) else seq.split(":")[0]


def main():
    rows_path, dump = Path(sys.argv[1]), Path(sys.argv[2])
    experts = sys.argv[3:5] if len(sys.argv) > 4 else ["ext:pi3-r75", "ext:da3g-na-h16-r75"]
    rows = [json.loads(x) for x in rows_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    by = defaultdict(dict)
    for r in rows:
        by[(r["seq"], r["N"])][r["expert"]] = r
    import mixres_pilot  # noqa: F401  (paths)
    from tfvggt.datasets import resolve
    from tfvggt.evaluation import load_sequence
    cache = dump / "scores.json"
    sc = json.loads(cache.read_text()) if cache.exists() else {}
    for (seq, N), ex in sorted(by.items()):
        if not all(e in ex for e in experts):
            continue
        key = f"{seq}|{N}"
        if key in sc and all(e in sc[key] and sc[key][e].get("epi_v") == EPI_V for e in experts):
            continue
        images = load_sequence(resolve(seq), N)[0]
        gray = (0.299 * images[:, 0] + 0.587 * images[:, 1] + 0.114 * images[:, 2]).numpy()
        sc.setdefault(key, {})
        ds = [dict(np.load(dump / f"{slug(seq)}_N{N}_{slug(e)}.npz")) for e in experts]
        for e, d in zip(experts, ds):
            if e not in sc[key]:
                sc[key][e] = scores(d, gray)
        if not all("xphoto" in sc[key][e] for e in experts):
            for e, x in zip(experts, cross_scores(ds, gray)):
                sc[key][e].update(x)
        S = len(gray)
        mt = sift_matches(gray, [(i, i + dd) for dd in D_PAIRS for i in range(S - dd)])
        for e, x in zip(experts, epi_scores(ds, mt)):
            sc[key][e].update(x, epi_v=EPI_V)
        cache.write_text(json.dumps(sc, indent=0))
        print(seq, N, {e: {k: round(v, 3) for k, v in sc[key][e].items()} for e in experts}, flush=True)
    # evaluation
    keys = [k for k in sc if all(e in sc[k] for e in experts) and all(e in by[(k.split("|")[0], int(k.split("|")[1]))]
                                                                       for e in experts)]
    res = defaultdict(lambda: defaultdict(list))
    for k in keys:
        seq, N = k.split("|")
        ex = by[(seq, int(N))]
        a30 = [ex[e]["auc30"] for e in experts]
        a5 = [ex[e]["auc5"] for e in experts]
        for dom in (domain(seq), "all"):
            R = res[dom]
            for n, e in enumerate(experts):
                R[e].append((a30[n], a5[n]))
            R["oracle"].append((max(a30), a5[int(np.argmax(a30))]))
            for s, hi in HIGHER.items():
                if not all(s in sc[k][e] for e in experts):
                    continue
                v = [sc[k][e][s] for e in experts]
                pick = int(np.nanargmax(v) if hi else np.nanargmin(v))
                R["sel:" + s].append((a30[pick], a5[pick]))
    for dom, R in res.items():
        print(f"\n## {dom} (n={len(R[experts[0]])}): AUC30 / AUC5")
        for name, v in R.items():
            v = np.array(v)
            print(f"  {name:28s} {v[:, 0].mean():6.2f} / {v[:, 1].mean():6.2f}")


if __name__ == "__main__":
    main()
