"""Section 26: multi-reference consensus for DA3 (training-free).

DA3 predicts every pose relative to one reference frame, which carries a dedicated camera token from the first global
block (alt_start) on. Its global attention has no frame position, so the reference choice is the only thing an
ordering changes, and a poor reference can wreck a whole trajectory (validation: eth3d desk_3 29.9 AUC@30 with the
first frame as reference, 81-85 with the last frame or DA3's own `saddle_balanced` pick). Each choice fails on
different sequences.

One forward shares the reference-independent per-frame blocks (< alt_start). It then runs the remaining blocks once per
reference frame (frames rolled so that frame leads; rolled back afterwards) and decodes one camera trajectory per
reference with DA3's camera decoder. The depth head runs once, on the first reference's features. The output
trajectory is the consensus:
  - medoid under an alignment-free disagreement: median over frame pairs of the angle between the two trajectories'
    relative rotations R_i^T R_j;
  - averaged with the members within tau degrees of it: similarity alignment to the medoid, chordal rotation mean,
    linear centres, equal weights.
With ray pose (`-rayp<s>-mref...`, section 26.3) every reference contributes two members, the camera-decoder
trajectory and the ray-head trajectory (DA3's use_ray_pose solve on that reference's ray map).
`-vr` (section 26.5, "vote all, ray output"): every member votes, but only ray-head trajectories can be the medoid or
enter the average (the ray head is the more precise of the two; the camera decoder still helps expose a bad reference).
Nothing here sees ground truth."""
import numpy as np
import torch


def rel_dis(cA, cB):
    """median angle (deg) between the relative rotations R_i^T R_j of two c2w trajectories [S, 4, 4]"""
    RA, RB = cA[:, :3, :3], cB[:, :3, :3]
    i, j = np.triu_indices(len(RA), 1)
    rA = np.einsum("nji,njk->nik", RA[i], RA[j])
    rB = np.einsum("nji,njk->nik", RB[i], RB[j])
    c = (np.einsum("nij,nij->n", rA, rB) - 1) / 2
    return float(np.median(np.degrees(np.arccos(np.clip(c, -1, 1)))))


def auc_dis(cA, cB):
    """section 30 '-ta': translation-aware, alignment-free disagreement of two c2w trajectories [S, 4, 4]: every frame
    pair's error exactly as the pose metric scores it (max of the relative-rotation angle and the angle between the
    relative-translation directions, sign-free) with one trajectory as reference; returns (100 - AUC@30) / 10"""
    i, j = np.triu_indices(len(cA), 1)
    rel = []
    for c in (cA, cB):
        R, t = c[:, :3, :3], c[:, :3, 3]
        rel.append((np.einsum("nji,njk->nik", R[j], R[i]), np.einsum("nji,nj->ni", R[j], t[i] - t[j])))
    (rA, tA), (rB, tB) = rel
    r = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", rA, rB) - 1) / 2, -1, 1)))
    ct = np.abs((tA * tB).sum(1)) / (np.linalg.norm(tA, axis=1) * np.linalg.norm(tB, axis=1) + 1e-12)
    e = np.maximum(r, np.degrees(np.arccos(np.clip(ct, -1, 1))))
    return float(100 - np.mean([(e < th).mean() for th in range(1, 31)]) * 100) / 10


def scale_free_dis(cam, ray):
    """29.4 gate statistic: rel_dis(cam, ray) / the 90th percentile rotation angle (deg) of the ray trajectory w.r.t.
    its first frame (the sequence's own rotation extent), so that one threshold transfers across datasets"""
    R = ray[:, :3, :3]
    c = (np.einsum("ij,nij->n", R[0], R) - 1) / 2
    ext = float(np.percentile(np.degrees(np.arccos(np.clip(c, -1, 1))), 90))
    return rel_dis(cam, ray) / max(ext, 1e-9)


def rot_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def align(cA, cB):
    """similarity transform of trajectory cA onto cB (c2w [S, 4, 4]): rotation = chordal mean, then scale / shift of
    the camera centres by least squares"""
    R = rot_mean(np.einsum("kij,klj->kil", cB[:, :3, :3], cA[:, :3, :3]))
    pa = cA[:, :3, 3] @ R.T
    ma, mb = pa.mean(0), cB[:, :3, 3].mean(0)
    s = float(np.sum((pa - ma) * (cB[:, :3, 3] - mb)) / max(np.sum((pa - ma) ** 2), 1e-12))
    s = s if s > 0 else 1.0
    out = cA.copy()
    out[:, :3, :3] = np.einsum("ij,sjk->sik", R, cA[:, :3, :3])
    out[:, :3, 3] = s * pa + (mb - s * ma)
    return out


def median_fuse(c2ws, m, use, w, iters=8):
    """section 29 '-med': per-frame robust fusion. Every trajectory in `use` is similarity-aligned to the medoid m; per
    frame, the weighted geodesic-L1 median of the rotations (Weiszfeld on the chordal distance, projected with rot_mean)
    and the weighted geometric median of the camera centres. A member that fails on part of the sequence only loses
    those frames. w: per-member weights (the -wv votes)."""
    al = [c2ws[m]] + [align(c2ws[b], c2ws[m]) for b in use if b != m]
    ww = np.array([w[m]] + [w[b] for b in use if b != m], dtype=float)
    R = np.stack([a[:, :3, :3] for a in al])
    C = np.stack([a[:, :3, 3] for a in al])
    out = c2ws[m].copy()
    for f in range(R.shape[1]):
        Rf, cf = R[:, f], C[:, f]
        est, ce = rot_mean(Rf * ww[:, None, None]), np.average(cf, 0, ww)
        for _ in range(iters):
            d = np.linalg.norm((Rf - est).reshape(len(Rf), -1), axis=1)
            est = rot_mean(Rf * (ww / np.maximum(d, 1e-4))[:, None, None])
            ce = np.average(cf, 0, ww / np.maximum(np.linalg.norm(cf - ce, axis=1), 1e-6))
        out[f, :3, :3], out[f, :3, 3] = est, ce
    return out


def consensus(c2ws, tau=3.0, cand=None, pairs=None, med=None, dis="rot", soft=None):
    """c2ws: list of K trajectories [S, 4, 4] -> (fused c2w in the medoid's frame, info).
    cand (26.5 '-vr'): the members allowed in the output. The medoid is the candidate with the least summed disagreement
    with ALL members (the others only vote), fused with the candidates within tau of it. None = every member.
    pairs (27 '-wv'): (a, b) member pairs from the same reference pass. Each member's vote then weighs
    1 / (1 + disagreement of its pass's two members) (a reference whose camera decoder and ray head disagree is likely
    a bad reference); None = equal votes.
    med (29): None = the medoid averaged with the candidates within tau (above); "cand" = per-frame median over all
    candidates; "all" = per-frame median over every member (median_fuse; tau unused).
    dis (30 '-ta'): "rot" = rel_dis (rotation only), "auc" = auc_dis (translation-aware) for the medoid and the votes.
    soft (30 '-ta', with med): each member's median weight is further divided by 1 + D[medoid, member] / soft."""
    K = len(c2ws)
    D = np.zeros((K, K))
    f = {"rot": rel_dis, "auc": auc_dis}[dis]
    for a in range(K):
        for b in range(a + 1, K):
            D[a, b] = D[b, a] = f(c2ws[a], c2ws[b])
    w = np.ones(K)
    for a, b in pairs or ():
        w[a] = w[b] = 1.0 / (1.0 + D[a, b])
    cand = list(range(K)) if cand is None else [int(c) for c in cand]
    m = min(cand, key=lambda a: float(np.sum(w * D[a])))
    if med:
        use = cand if med == "cand" else list(range(K))
        if soft is not None:
            w = w / (1.0 + D[m] / soft)
        return median_fuse(c2ws, m, use, w), dict(medoid=m, members=list(use), D=np.round(D, 3).tolist(), med=med)
    mem = [b for b in cand if b != m and D[m, b] <= tau]
    out = c2ws[m].copy()
    if mem:
        al = [c2ws[m]] + [align(c2ws[b], c2ws[m]) for b in mem]
        for f in range(len(out)):
            out[f, :3, :3] = rot_mean(np.stack([a[f, :3, :3] for a in al]))
            out[f, :3, 3] = np.mean([a[f, :3, 3] for a in al], 0)
    return out, dict(medoid=m, members=[m] + mem, D=np.round(D, 3).tolist())


def cross_family(c2ws, X, s=2.0, c=0.5):
    """section 31 'A3mX': A3m mixed with the trajectory X [S, 4, 4] (c2w) of another model (Pi3X).
    c2ws: A3m's six members [cam_mid, ray_mid, cam_25r88, ray_25r88, cam_75r88, ray_75r88]; F = A3m's fusion (-vr: ray
    members are the candidates, -wv pair votes, per-frame median over all members). A median cannot move away from six
    members that drift together; a mean of the two families can. X is Sim(3)-aligned to F; per frame, the rotation is
    the chordal mean of (1 - a) F and a X and the camera centre (1 - a) F + a X, with a = c / (1 + D / s), D = rel_dis
    (A3m's medoid, X): the further the two families disagree, the more the output stays with A3m."""
    F, info = consensus(c2ws, 1.0, cand=range(1, 6, 2), pairs=[(0, 1), (2, 3), (4, 5)], med="all")
    D = rel_dis(c2ws[info["medoid"]], X)
    a = c / (1.0 + D / s)
    Xa = align(X, F)
    out = F.copy()
    for f in range(len(F)):
        out[f, :3, :3] = rot_mean(np.stack([F[f, :3, :3] * (1.0 - a), Xa[f, :3, :3] * a]))
        out[f, :3, 3] = (1.0 - a) * F[f, :3, 3] + a * Xa[f, :3, 3]
    return out, dict(info, D_x=float(D), a=float(a), F=F)


def scale_route(c2ws, X, T=20.0, s=2.0, mix=False):
    """section 31.5 'A3mR': label-free routing by scene scale. Pi3X predicts metric poses (its metric head), so the
    extent of its trajectory (largest camera distance from frame 0) separates room-scale from driving-scale sequences
    (dev: rooms <= 7.3 m, KITTI windows >= 72 m). extent > T metres -> Pi3X alone (on driving dev data no mix with A3m
    or with Pi3 / Pi3-r75 beat it; A3m need not run); else A3m's own fusion (mix=False, the 31.5 choice: A3mX lost on
    Replica/ICL, where Pi3X's camera centres are wrong) or A3mX = cross_family(c2ws, X, s) (mix=True, the 31.4 design).
    Returns (c2w, info with route / extent)."""
    ext = float(np.linalg.norm(X[:, :3, 3] - X[0, :3, 3], axis=1).max())
    if ext > T:
        return X.copy(), dict(route="pi3x", extent=ext)
    if mix:
        out, info = cross_family(c2ws, X, s=s)
        return out, dict(info, route="a3mx", extent=ext)
    F, info = consensus(c2ws, 1.0, cand=range(1, 6, 2), pairs=[(0, 1), (2, 3), (4, 5)], med="all")
    return F, dict(info, route="a3m", extent=ext)


def vit_multiref(vit, x, out_layers, refs):
    """DinoVisionTransformer._get_intermediate_layers_not_chunked (DA3 @3d835ec; no camera condition, no exported
    layers) for several reference frames.

    x [B, S, 3, H, W] normalized images. refs: frame positions in percent of S - 1, or 'sb' / 'ssr' (DA3's
    saddle_balanced / saddle_sim_range selectors, evaluated where DA3 evaluates them: before block alt_start - 1).
    Returns:
      outs: list of (cam, out_x) of the first reference for out_layers, identical to the original with the 'first'
        strategy when refs[0] == 0;
      cams: per reference, the last out layer's camera token [B, S, C'], in the original frame order;
      idx: the reference frame indices."""
    outs, cams, idx = [], [], []
    for j, _, idx, oj in multiref_iter(vit, x, out_layers, refs):
        if j == 0:
            outs = oj
        cams.append(oj[-1][0])
    return outs, cams, idx


def multiref_iter(vit, x, out_layers, refs, full=False):
    """vit_multiref as a generator, one reference at a time (the caller runs its heads and frees the features before
    the next reference's pass): yields (j, k, idx, outs_j), outs_j = [(cam, out_x)] in the original frame order for
    every out layer when `full` or j == 0, else for the last out layer only."""
    from depth_anything_3.model.reference_view_selector import select_reference_view
    B, S, _, H, W = x.shape
    a = vit.alt_start
    out_layers = list(out_layers)
    assert a > 0 and min(out_layers) >= a and S >= 3, "multi-reference needs global blocks after every tapped layer"
    x = vit.prepare_tokens_with_masks(x)
    pos, pos_nodiff = vit._prepare_rope(B, S, H, W, x.device)

    def step(i, x, local_x):
        blk = vit.blocks[i]
        g_pos, l_pos = (None, None) if (i < vit.rope_start or vit.rope is None) else (pos_nodiff, pos)
        if i == a:
            x = x.clone()
            ref_token = vit.camera_token[:, :1].expand(B, -1, -1)
            src_token = vit.camera_token[:, 1:].expand(B, S - 1, -1)
            x[:, :, 0] = torch.cat([ref_token, src_token], dim=1)
        if i >= a and i % 2 == 1:
            x = vit.process_attention(x, blk, "global", pos=g_pos)
        else:
            x = vit.process_attention(x, blk, "local", pos=l_pos)
            local_x = x
        return x, local_x

    local_x = x
    for i in range(a - 1):
        x, local_x = step(i, x, local_x)
    idx = []
    for r in refs:
        if r in ("sb", "ssr"):
            idx.append(int(select_reference_view(x, {"sb": "saddle_balanced", "ssr": "saddle_sim_range"}[r])[0]))
        elif r == "mid":  # DA3's own 'middle' strategy: S // 2
            idx.append(S // 2)
        else:
            idx.append(int(round(float(r) / 100 * (S - 1))))
    for j in range(len(idx)):  # a selector may land on a frame already listed: take the next unused fallback position
        if idx[j] in idx[:j]:
            idx[j] = next(int(round(p / 100 * (S - 1))) for p in (50, 25, 75, 12, 88, 37, 63)
                          if int(round(p / 100 * (S - 1))) not in idx)
    x, local_x = step(a - 1, x, local_x)  # a local (per-frame) block: rolling before or after it is the same
    for j, k in enumerate(idx):
        xk, lk = (x.roll(-k, 1), local_x.roll(-k, 1)) if k else (x, local_x)
        outs_j = []
        for i in range(a, len(vit.blocks)):
            xk, lk = step(i, xk, lk)
            if i in out_layers and (full or j == 0 or i == out_layers[-1]):
                out_x = torch.cat([lk, xk], dim=-1) if vit.cat_token else xk
                if k:
                    out_x = out_x.roll(k, 1)
                outs_j.append((out_x[:, :, 0], out_x))
        del xk, lk
        yield j, k, idx, outs_j
        del outs_j
