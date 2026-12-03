"""Pilot: heterogeneous-resolution (anchor / satellite) inference with the frozen VGGT-1B weights.

Anchors (frame 0 + frames spread evenly in time) run at full resolution; satellites run at a lower resolution
(fewer tokens through DINO, every frame block, every global block and the DPT head). All frames still share the
global attention. No weight is changed.

Configs (name -> dict):
  B1            original model forward (tfvggt exact optimizations only)
  MR-all        this forward with every frame an anchor (sanity check: must reproduce B1)
  U<s>          every frame (frame 0 included) at scale s           -> "just lower the resolution" baseline
  A<k>-s<s>-<r> 1 of every k frames is a full-res anchor, the rest at scale s, RoPE coordinates r:
                  native = each frame's own patch grid; scaled = satellite positions mapped to the full-res grid;
                  dual = native in frame attention, scaled in global attention
  ...-asym      anchors attend to anchors only (they are exactly VGGT on the anchors); satellites attend to all
"""
import argparse
import json
import os
import sys
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # project root locally; on Kaggle tfvggt is pip-installed, data downloaded
if (ROOT / "flashvggt").is_dir():
    os.environ.setdefault("FLASHVGGT_ROOT", str(ROOT / "flashvggt"))
if (ROOT / "tfvggt-repo" / "src").is_dir():
    sys.path.insert(0, str(ROOT / "tfvggt-repo" / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tfvggt.core import build_model, _project_qkv, uniform_extra, _sdpa_key_bias, configure, _autocast_dtype  # noqa: E402
from tfvggt.configs import CONFIGS  # noqa: E402

# AVU + the query's own frame at full resolution in global attention (exact intra-frame part, as in VGGT): the tfvggt
# neighbourhood path with one neighbour = the frame itself
CONFIGS.setdefault("AVU-u5-own", ("vggt", dict(CONFIGS["AVU-u5"][1], nbr=1, nbr_self=True)))
# density-interleaved keys (this round): coarser per-frame grids in layers 9-23 whose phase changes from frame to frame
# ('spread' order), so a few consecutive frames together still cover every patch position. g<k>: k x k grid.
for _g in (2, 3, 4):
    for _sfx, _sh in (("", False), ("S", "spread"), ("R", True)):
        _nm = f"AVU-u5-g{_g}{_sfx}"
        CONFIGS.setdefault(_nm, ("vggt", dict(CONFIGS["AVU-u5"][1], sub=(_g, _g), r=_g * _g, shift=_sh)))
        _nm = f"AVU-c40-g{_g}{_sfx}"
        CONFIGS.setdefault(_nm, ("vggt", dict(CONFIGS["AVU-c40"][1], sub=(_g, _g), r=_g * _g, shift=_sh)))
        _nm = f"AVU-c24-g{_g}{_sfx}"
        CONFIGS.setdefault(_nm, ("vggt", dict(CONFIGS["AVU-c40"][1], keyframe_count=24, sub=(_g, _g), r=_g * _g,
                                              shift=_sh)))
    # mass-neutral keyframes: whole frames' patch logits - log(g*g) (W: every grid layer; Wf: fine layers 9-23 only)
    for _sfx, _frm in (("W", 0), ("Wf", 9)):
        for _base in ("AVU-u5", "AVU-c24", "AVU-c40"):
            _src = dict(CONFIGS["AVU-c40"][1], keyframe_count=24) if _base == "AVU-c24" else CONFIGS[_base][1]
            CONFIGS.setdefault(f"{_base}-g{_g}{_sfx}", ("vggt", dict(_src, sub=(_g, _g), r=_g * _g, kfw="g",
                                                                      kfw_from=_frm)))
# exact special-token queries (this round): camera ('c') / all camera+register ('s') queries see every key exactly,
# patch queries keep the AVU shared key set
for _m in ("s", "c"):
    CONFIGS.setdefault(f"AVU-u5-spq{_m}", ("vggt", dict(CONFIGS["AVU-u5"][1], spq=_m)))
    CONFIGS.setdefault(f"AVE-s4e36-spq{_m}", ("vggt", dict(CONFIGS["AVE-s4e36"][1], spq=_m)))
# + every query of the whole frames exact: in the correspondence core 13-18 (w13) or the whole fine band (w9)
CONFIGS.setdefault("AVU-u5-spqw13", ("vggt", dict(CONFIGS["AVU-u5"][1], spq="w", spq_from=13, spq_to=18)))
CONFIGS.setdefault("AVU-u5-spqw9", ("vggt", dict(CONFIGS["AVU-u5"][1], spq="w", spq_from=9, spq_to=23)))
# long sequences (this round): c<m> = frame 0 + m uniform whole keyframes, g<g> = g x g grid in layers 9-23 (early layers
# keep the 6x6 grid); suffix k9 = the keyframes are whole only from layer 9 (early layers: grid only)
for _m in (12, 24):
    for _g in (4, 6, 8):
        _cfg = dict(CONFIGS["AVU-c40"][1], keyframe_count=_m, sub=(_g, _g), r=_g * _g)
        CONFIGS.setdefault(f"AVU-c{_m}-g{_g}", ("vggt", _cfg))
        CONFIGS.setdefault(f"AVU-c{_m}-g{_g}k9", ("vggt", dict(_cfg, kf_from=9)))
        CONFIGS.setdefault(f"AVU-c{_m}-g{_g}k9s", ("vggt", dict(_cfg, kf_from=9, spq="s")))  # + exact specials
# long sequences v2 (after lg-*: phase-interleaved grids are what makes sparse grids work at N=800): S = 'spread' grid
# phases, k9 = keyframes whole only from layer 9, s = exact special queries; c<k> = denser k x k spread grid in the
# correspondence core 13-18; -kb<b> = consensus prior log b on the whole keyframes in layers 9-23
for _m in (12, 24):
    for _g in (3, 4, 6, 8):
        _base = dict(CONFIGS["AVU-c40"][1], keyframe_count=_m, sub=(_g, _g), r=_g * _g, shift="spread", kf_from=9,
                     spq="s")
        CONFIGS.setdefault(f"AVU-c{_m}-g{_g}Sk9s", ("vggt", _base))
        for _cg in (2, 3):
            if _cg < _g:
                CONFIGS.setdefault(f"AVU-c{_m}-g{_g}Sc{_cg}k9s", ("vggt", dict(_base, full_layers=range(13, 19),
                                                                               band_sub=(_cg, _cg))))
                for _b in (2, 4):
                    CONFIGS.setdefault(f"AVU-c{_m}-g{_g}Sc{_cg}k9s-kb{_b}", ("vggt", dict(
                        _base, full_layers=range(13, 19), band_sub=(_cg, _cg), kfw=math.log(_b), kfw_from=9)))
        for _b in (2, 4):
            CONFIGS.setdefault(f"AVU-c{_m}-g{_g}Sk9s-kb{_b}", ("vggt", dict(_base, kfw=math.log(_b), kfw_from=9)))
# keyframe-boosted attention (this round): logit bias +log(b) on the whole frames' patch keys in global layers >= 9.
# FULL-*: exact full attention otherwise (1x1 grid), i.e. VGGT with a consensus prior; FULL-kb1 (no bias) must equal B1
_KFU = dict(keyframe_every=10, keyframe_unif=5, kmeans=False)
CONFIGS.setdefault("FULL-kb1", ("vggt", dict(r=1, sub=(1, 1), diag=False, mean=False, **_KFU)))
for _b in (2, 4):
    CONFIGS.setdefault(f"FULL-kb{_b}", ("vggt", dict(r=1, sub=(1, 1), diag=False, mean=False, kfw=math.log(_b),
                                                     kfw_from=9, **_KFU)))
    CONFIGS.setdefault(f"AVU-u5-kb{_b}", ("vggt", dict(CONFIGS["AVU-u5"][1], kfw=math.log(_b), kfw_from=9)))
# consensus-prior sweep: bias strength, which frames (f0 = frame 0 only, u10 = S//10), which layers (a = all 0-23,
# c = core 13-18 only)
def _full_kb(b, frm=9, to=None, **kf):
    d = dict(r=1, sub=(1, 1), diag=False, mean=False, kfw=math.log(b), kfw_from=frm, **dict(_KFU, **kf))
    return ("vggt", d)


for _b in (8, 16):
    CONFIGS.setdefault(f"FULL-kb{_b}", _full_kb(_b))
CONFIGS.setdefault("FULL-kb4a", _full_kb(4, frm=0))
CONFIGS.setdefault("FULL-f0b4", _full_kb(4, keyframe_unif=0))
CONFIGS.setdefault("FULL-f0b16", _full_kb(16, keyframe_unif=0))
CONFIGS.setdefault("FULL-kb4u10", _full_kb(4, keyframe_unif=10))
CONFIGS.setdefault("FULL-kb8u10", _full_kb(8, keyframe_unif=10))
CONFIGS.setdefault("FULL-kb4c", ("vggt", dict(_full_kb(4, frm=13)[1], kfw_to=18)))  # prior in the core 13-18 only
CONFIGS.setdefault("FULL-kb4d", CONFIGS["FULL-kb4"])  # same config; T4 timing of the disjoint-key prior (section 16)
# content-diverse reference frames: k-means over the frames' mean input tokens, S//5 clusters (+ frame 0), as tfvggt's
# AVEK keyframes, instead of evenly spaced ones
for _b in (4, 8):
    CONFIGS.setdefault(f"FULL-kb{_b}km", ("vggt", dict(r=1, sub=(1, 1), diag=False, mean=False, keyframe_every=5,
                                                       keyframe_unif=0, kmeans=True, kfw=math.log(_b), kfw_from=9)))
# hybrid: AVU grid everywhere except the correspondence core 13-18, which keeps exact full attention (1x1 grid) with
# (fc<b>) or without (fc1) the consensus prior on the same whole frames (frame 0 + S//5)
for _b in (1, 4, 8):
    _h = dict(CONFIGS["AVU-u5"][1], full_layers=range(13, 19), band_sub=(1, 1))
    if _b > 1:
        _h.update(kfw=math.log(_b), kfw_from=13, kfw_to=18)
    CONFIGS.setdefault(f"AVU-u5-fc{_b}", ("vggt", _h))
CONFIGS.setdefault("AVU-u5-fc4s", ("vggt", dict(CONFIGS["AVU-u5-fc4"][1], spq="s")))  # + exact special queries
# cheaper hybrids: a narrower exact core (c14 = 14-18, c15 = 15-18, c1417 = 14-17), or a half-density core (fh<b>: 1x2
# grid in 13-18, whole frames + bias log b)
for _a, _z, _nm in ((14, 18, "c14"), (15, 18, "c15"), (14, 17, "c1417")):
    CONFIGS.setdefault(f"AVU-u5-fc4{_nm}", ("vggt", dict(CONFIGS["AVU-u5"][1], full_layers=range(_a, _z + 1),
                                                         band_sub=(1, 1), kfw=math.log(4), kfw_from=_a, kfw_to=_z)))
for _b in (2, 4):
    CONFIGS.setdefault(f"AVU-u5-fh{_b}", ("vggt", dict(CONFIGS["AVU-u5"][1], full_layers=range(13, 19), band_sub=(1, 2),
                                                       kfw=math.log(_b), kfw_from=13, kfw_to=18)))
CONFIGS.setdefault("AVU-u5-fh2s", ("vggt", dict(CONFIGS["AVU-u5-fh2"][1], spq="s")))
# bridge keyframes (section 16): + every frame whose DINO content overlap with the previous frame is below tau/100
for _t in (80, 85):
    for _nm in ("AVU-u5-spqs", "AVU-u5-fc4s", "AVU-u5-fh2s"):
        CONFIGS.setdefault(f"{_nm}-b{_t}", ("vggt", dict(CONFIGS[_nm][1], kf_bridge=_t / 100)))
        CONFIGS.setdefault(f"{_nm}-b{_t}m5", ("vggt", dict(CONFIGS[_nm][1], kf_bridge=_t / 100, kf_bridge_max=0.2)))
# wider exact core (w11 = 11-18) with the prior, + exact special queries in the compressed layers
CONFIGS.setdefault("AVU-u5-fc4w11s", ("vggt", dict(CONFIGS["AVU-u5"][1], full_layers=range(11, 19), band_sub=(1, 1),
                                                   kfw=math.log(4), kfw_from=11, kfw_to=18, spq="s")))
# section 20.3, pi3 ablations (VGGT-equivalent indices floor(24 j / 18) of pi3's global layers): pd = AVU only in pi3's
# diffuse layers (exact in its matching layers 11-15 = 14, 16, 17, 18, 20); pm = AVU only in the matching layers;
# nm = AVU without the mean key/value fill
_PI3_MATCH = (14, 16, 17, 18, 20)
CONFIGS.setdefault("AVU-u5-pd", ("vggt", dict(CONFIGS["AVU-u5"][1], full_layers=_PI3_MATCH)))
CONFIGS.setdefault("AVU-u5-pm", ("vggt", dict(CONFIGS["AVU-u5"][1],
                                              full_layers=tuple(i for i in range(24) if i not in _PI3_MATCH))))
CONFIGS.setdefault("AVU-u5-nm", ("vggt", dict(CONFIGS["AVU-u5"][1], mean=False)))
from tfvggt.evaluation import load_sequence, depth_metrics, point_metrics, umeyama, _rot_angle  # noqa: E402
from tfvggt.evaluation import predict as tf_predict  # noqa: E402
from flashvggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402
from flashvggt.utils.geometry_cuda import unproject_depth_map_to_point_map  # noqa: E402

def _rope_forward_float(self, tokens, positions):
    """RotaryPositionEmbedding2D.forward that also accepts fractional (float) positions: angles computed directly
    instead of looked up in the integer table. Integer positions take the original path (bit-identical)."""
    if not torch.is_floating_point(positions):
        return _ROPE_FORWARD(self, tokens, positions)
    d = tokens.size(-1) // 2
    inv = 1.0 / (self.base_frequency ** (torch.arange(0, d, 2, device=tokens.device).float() / d))

    def rot(x, p):
        ang = p.float()[..., None] * inv
        ang = torch.cat((ang, ang), -1)
        cos, sin = ang.cos().to(x.dtype)[:, None], ang.sin().to(x.dtype)[:, None]
        return x * cos + self._rotate_features(x) * sin

    v, h = tokens.chunk(2, dim=-1)
    return torch.cat((rot(v, positions[..., 0]), rot(h, positions[..., 1])), dim=-1)


from flashvggt.layers.rope import RotaryPositionEmbedding2D  # noqa: E402

_ROPE_FORWARD = RotaryPositionEmbedding2D.forward
RotaryPositionEmbedding2D.forward = _rope_forward_float

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# ---- global-attention temperature (config suffix ~T<spec>): every global-attention logit q.k is multiplied by tau.
# VGGT was trained on <= 24 frames; at N frames each softmax spreads over N/24 times more keys. Spec: ~T110 (tau=1.10
# in every global layer), ~T110f (fine layers 9-23 only), ~Tlog (tau = log(#keys) / log(24 frames' keys), per layer
# from the key count actually attended, so K/V compression lowers it), ~Tlogf (same, fine layers only).
import tfvggt.core as _tfcore  # noqa: E402

_PROJECT_QKV = _tfcore._project_qkv


def _project_qkv_temp(self, x, pos):
    q, k, v = _PROJECT_QKV(self, x, pos)
    t = getattr(self, "temp", 1.0)
    if t != 1.0:
        q = q.mul_(t) if not q.requires_grad else q * t
    return q, k, v


_tfcore._project_qkv = _project_qkv_temp


def set_temp(model, spec, S, P=1041, keys_frac=None):
    """spec '' (plain), '<int>[f]' (tau = int/100) or 'log[f]'. keys_frac[l]: fraction of the S*P keys that global
    layer l attends (1 for full attention); used by 'log'."""
    blocks = model.aggregator.global_blocks
    for blk in blocks:
        blk.attn.temp = 1.0
    if not spec:
        return
    fine = spec.endswith("f")
    body = spec[:-1] if fine else spec
    for l, blk in enumerate(blocks):
        if fine and l < 9:
            continue
        if body == "log":
            n = S * P * (keys_frac[l] if keys_frac else 1.0)
            blk.attn.temp = max(1.0, float(np.log(n) / np.log(24 * P)))
        else:
            blk.attn.temp = int(body) / 100


def set_skip(model, spec, gspec=""):
    """Depth pruning (this round). spec '' (none) or 'l1.l2...': the frame and global blocks of those aggregator layers
    become the identity (their residual updates are dropped); gspec: the same for the global block only."""
    agg = model.aggregator
    for blk in list(agg.frame_blocks) + list(agg.global_blocks):
        blk.__dict__.pop("forward", None)
    for l in (int(v) for v in spec.split(".") if v):
        for blk in (agg.frame_blocks[l], agg.global_blocks[l]):
            blk.forward = lambda x, *a, **k: x
    for l in (int(v) for v in gspec.split(".") if v):
        agg.global_blocks[l].forward = lambda x, *a, **k: x


# ----------------------------------------------------------------------------------------------------------- metrics
def pose_metrics_multi(pred_w2c, gt_c2w, sat=None):
    gt_w2c = np.linalg.inv(gt_c2w)
    S = len(gt_w2c)
    i, j = np.triu_indices(S, 1)

    def rel(w2c):
        return w2c[j] @ np.linalg.inv(w2c[i])

    rp, rg = rel(pred_w2c), rel(gt_w2c)
    r_err = _rot_angle(rp[:, :3, :3] @ np.transpose(rg[:, :3, :3], (0, 2, 1)))
    tp, tg = rp[:, :3, 3], rg[:, :3, 3]
    cos = (tp * tg).sum(1) / (np.linalg.norm(tp, axis=1) * np.linalg.norm(tg, axis=1) + 1e-9)
    t_err = np.degrees(np.arccos(np.clip(np.abs(cos), -1, 1)))
    err = np.maximum(r_err, t_err)

    def auc(e, k):
        return float(np.mean([(e < th).mean() for th in range(1, k + 1)]) * 100) if len(e) else float("nan")

    cp = np.linalg.inv(pred_w2c)[:, :3, 3]
    cg = gt_c2w[:, :3, 3]
    s, R, t = umeyama(cp, cg)
    ate = float(np.sqrt((((s * cp @ R.T + t) - cg) ** 2).sum(1).mean()))
    out = dict(auc30=auc(err, 30), auc10=auc(err, 10), auc5=auc(err, 5), auc3=auc(err, 3), ate=ate)
    if sat is not None and sat.any() and (~sat).sum() > 1:
        aa = ~sat[i] & ~sat[j]
        out.update(auc30_aa=auc(err[aa], 30), auc30_sat=auc(err[~aa], 30), auc5_sat=auc(err[~aa], 5))
    return out


# ------------------------------------------------------------------------------------------ mixed-resolution forward
def _custom_global(blk, x, pos, na, key_bias):
    """Global block with (a) na > 0: the first `na` tokens (anchors) attend to anchors only, the others to everything;
    (b) key_bias [N] (or None): additive logit bias per key (area correction for satellite keys)."""
    h = blk.norm1(x)
    q, k, v = _project_qkv(blk.attn, h, pos)
    dt = _autocast_dtype() if torch.is_autocast_enabled() else v.dtype
    q, k, v = (t.to(dt).contiguous() for t in (q, k, v))

    def attend(qq, kk, vv, bias):
        if bias is None or not bool((bias != 0).any()):
            return F.scaled_dot_product_attention(qq, kk, vv)
        return _sdpa_key_bias(qq, kk, vv, bias)

    if na:
        oa = attend(q[:, :, :na], k[:, :, :na], v[:, :, :na], None)
        os_ = attend(q[:, :, na:], k, v, key_bias)
        o = torch.cat([oa, os_], 2)
    else:
        o = attend(q, k, v, key_bias)
    B, Hh, N, D = o.shape
    o = blk.attn.proj(o.transpose(1, 2).reshape(B, N, Hh * D))
    x = x + blk.ls1(o)
    return x + blk.ls2(blk.mlp(blk.norm2(x)))


@torch.no_grad()
def mixres_forward(model, images, sat, scale, rope="scaled", asym=False, prof=None, pool=False, bias=False,
                   exact=False):
    """images [S,3,H,W] in [0,1] on GPU; sat bool [S] (True = satellite).
    pool: satellites get full-resolution DINO tokens average-pooled 2x2 (instead of DINO on a downsampled image).
    bias: satellite patch keys get +log(area ratio) in global attention (each stands for several full-res patches)."""
    agg = model.aggregator
    dev = images.device
    S, _, H, W = images.shape
    ps, P0 = agg.patch_size, agg.patch_start_idx
    pH0, pW0 = H // ps, W // ps
    mean, std = MEAN.to(dev), STD.to(dev)
    sat_t = torch.as_tensor(sat, device=dev)

    def tick(name):
        if prof is not None:
            torch.cuda.synchronize()
            now = time.time()
            prof[name] = prof.get(name, 0.0) + now - prof["_t"]
            prof["_t"] = now

    if prof is not None:
        torch.cuda.synchronize()
        prof["_t"] = time.time()
    groups = []
    with torch.amp.autocast("cuda", dtype=model.amp_dtype):
        for is_sat in (False, True):
            idx = (sat_t == is_sat).nonzero().squeeze(1)
            if len(idx) == 0:
                continue
            if is_sat and pool:  # full-res DINO, then 2x2 average pooling of the patch tokens
                pt = agg.patch_embed((images[idx] - mean) / std)
                if isinstance(pt, dict):
                    pt = pt["x_norm_patchtokens"]
                pH, pW = (pH0 // 2, pW0 // 2) if scale == 0.5 else (max(1, round(pH0 * scale)), max(1, round(pW0 * scale)))
                dt0 = pt.dtype
                pt = F.adaptive_avg_pool2d(pt.transpose(1, 2).reshape(len(idx), -1, pH0, pW0).float(), (pH, pW))
                pt = pt.flatten(2).transpose(1, 2).contiguous().to(dt0)
                Hg, Wg = pH * ps, pW * ps
                img = F.interpolate(images[idx], size=(Hg, Wg), mode="bilinear", align_corners=False,
                                    antialias=True).clamp(0, 1)  # only its size is used (DPT output size)
            else:
                if is_sat and scale != 1.0:
                    Hg, Wg = max(1, round(H * scale / ps)) * ps, max(1, round(W * scale / ps)) * ps
                    img = F.interpolate(images[idx], size=(Hg, Wg), mode="bilinear", align_corners=False,
                                        antialias=True).clamp(0, 1)
                else:
                    Hg, Wg, img = H, W, images[idx]
                pH, pW = Hg // ps, Wg // ps
                pt = agg.patch_embed((img - mean) / std)
                if isinstance(pt, dict):
                    pt = pt["x_norm_patchtokens"]
            Sg = len(idx)
            cam = agg.camera_token[0, 1].unsqueeze(0).expand(Sg, -1, -1).clone()
            reg = agg.register_token[0, 1].unsqueeze(0).expand(Sg, -1, -1).clone()
            z = (idx == 0).nonzero()
            if len(z):  # the reference frame keeps its own camera / register tokens wherever it sits
                cam[z[0, 0]] = agg.camera_token[0, 0]
                reg[z[0, 0]] = agg.register_token[0, 0]
            tok = torch.cat([cam.to(pt.dtype), reg.to(pt.dtype), pt], 1)
            grid = agg.position_getter(Sg, pH, pW, device=dev)
            zeros = torch.zeros(Sg, P0, 2, dtype=grid.dtype, device=dev)
            native = torch.cat([zeros, grid + 1], 1)
            if (pH, pW) != (pH0, pW0):
                fy, fx = pH0 / pH, pW0 / pW
                if exact:  # centre of the full-res area the satellite patch covers (fractional RoPE position)
                    gy = grid[..., 0].float() * fy + (fy - 1) / 2
                    gx = grid[..., 1].float() * fx + (fx - 1) / 2
                    scaled = torch.cat([zeros.float(), torch.stack([gy, gx], -1) + 1], 1)
                else:
                    gy = torch.floor(grid[..., 0].float() * fy + fy / 2).long()
                    gx = torch.floor(grid[..., 1].float() * fx + fx / 2).long()
                    scaled = torch.cat([zeros, torch.stack([gy, gx], -1) + 1], 1)
            else:
                scaled = native.float() if exact else native
            pos_f = scaled if rope == "scaled" else native
            pos_g = native if rope == "native" else scaled
            kb = torch.zeros(Sg, tok.shape[1], device=dev)
            if bias and (pH, pW) != (pH0, pW0):
                kb[:, P0:] = float(np.log(pH0 * pW0 / (pH * pW)))
            groups.append(dict(idx=idx, img=img, tok=tok, pos_f=pos_f, pos_g=pos_g, H=Hg, W=Wg, sat=is_sat, kb=kb))
        tick("dino")

        C = groups[0]["tok"].shape[-1]
        inter = [dict() for _ in groups]
        na = groups[0]["tok"].numel() // C if (asym and not groups[0]["sat"] and len(groups) > 1) else 0
        key_bias = torch.cat([g["kb"].flatten() for g in groups]) if bias else None
        for l in range(agg.depth):
            fouts = []
            for g in groups:
                g["tok"] = agg.frame_blocks[l](g["tok"], pos=g["pos_f"])
                fouts.append(g["tok"])
            tick("frame")
            x = torch.cat([g["tok"].reshape(1, -1, C) for g in groups], 1)
            p = torch.cat([g["pos_g"].reshape(1, -1, 2) for g in groups], 1)
            if na or key_bias is not None:
                x = _custom_global(agg.global_blocks[l], x, p, na, key_bias)
            else:
                x = agg.global_blocks[l](x, pos=p)
            off = 0
            for gi, g in enumerate(groups):
                n = g["tok"].shape[0] * g["tok"].shape[1]
                g["tok"] = x[:, off:off + n].reshape(g["tok"].shape)
                off += n
                if l in agg.intermediate_layer_idx:
                    inter[gi][l] = torch.cat([fouts[gi], g["tok"]], -1).unsqueeze(0)
            tick("global")

    with torch.amp.autocast("cuda", enabled=False):
        cam_tok = torch.zeros(1, S, 2 * C, device=dev, dtype=inter[0][agg.depth - 1].dtype)
        for gi, g in enumerate(groups):
            cam_tok[0, g["idx"]] = inter[gi][agg.depth - 1][0, :, 0]
        pose_enc = model.camera_head([cam_tok[:, :, None, :]])[-1]
        tick("camera_head")
        depth = torch.empty(S, H, W, device=dev)
        conf = torch.empty(S, H, W, device=dev)
        for gi, g in enumerate(groups):
            lst = [None] * agg.depth
            for l in agg.intermediate_layer_idx:
                lst[l] = inter[gi][l]
            d, c = model.depth_head(lst, images=g["img"][None], patch_start_idx=P0)
            d, c = d[0, ..., 0].float(), c[0].float()
            if (g["H"], g["W"]) != (H, W):
                d = F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                c = F.interpolate(c[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            depth[g["idx"]], conf[g["idx"]] = d, c
        tick("depth_head")
        extr, intr = pose_encoding_to_extri_intri(pose_enc, (H, W))
        pts = unproject_depth_map_to_point_map(depth[..., None], extr[0], intr[0])
    tokens = sum(g["tok"].shape[0] * g["tok"].shape[1] for g in groups)
    return pose_enc, depth, conf, pts, tokens


@torch.no_grad()
def band_forward(model, images, sat, band, prof=None, dptfull=False, kv=None):
    """kv: None, 'AVE-s4e36' or 'AVU-u5' -> inside the full-resolution band (when every frame is full resolution),
    global attention uses that tfvggt grid K/V compression; pooled layers keep plain attention on pooled tokens."""
    tf_kv = kv if kv and not kv.startswith("cpool") else None
    if tf_kv:
        configure(model, **CONFIGS[tf_kv][1])
    try:
        return _band_forward(model, images, sat, band, prof, dptfull, kv)
    finally:
        if tf_kv:
            configure(model)


def _band_forward(model, images, sat, band, prof, dptfull, kv):
    def tick(name):
        if prof is not None:
            torch.cuda.synchronize()
            now = time.time()
            prof[name] = prof.get(name, 0.0) + now - prof["_t"]
            prof["_t"] = now

    if prof is not None:
        torch.cuda.synchronize()
        prof["_t"] = time.time()
    """Layer-wise token resolution for satellites: full resolution in global/frame layers band[0] <= l < band[1],
    2x2-pooled elsewhere (fractional centre RoPE coordinates). DINO always runs at full resolution; when a satellite
    goes back to full resolution its patch tokens are DINO tokens + the upsampled coarse update (detail transfer).
    Anchors (sat=False) stay full resolution everywhere. Satellites' DPT runs on the pooled grid."""
    agg = model.aggregator
    dev = images.device
    S, _, H, W = images.shape
    ps, P0 = agg.patch_size, agg.patch_start_idx
    pH0, pW0 = H // ps, W // ps
    pH1, pW1 = pH0 // 2, pW0 // 2
    mean, std = MEAN.to(dev), STD.to(dev)
    sat_t = torch.as_tensor(sat, device=dev)
    fy, fx = pH0 / pH1, pW0 / pW1

    def pool(t):  # [Sg, pH0*pW0, C] -> [Sg, pH1*pW1, C]
        Sg, _, C = t.shape
        p = F.adaptive_avg_pool2d(t.transpose(1, 2).reshape(Sg, C, pH0, pW0).float(), (pH1, pW1))
        return p.flatten(2).transpose(1, 2).to(t.dtype)

    def up(t):  # [Sg, pH1*pW1, C] -> [Sg, pH0*pW0, C] (nearest)
        Sg, _, C = t.shape
        u = F.interpolate(t.transpose(1, 2).reshape(Sg, C, pH1, pW1).float(), size=(pH0, pW0), mode="nearest")
        return u.flatten(2).transpose(1, 2).to(t.dtype)

    def phase_ops(py, px):  # 2x2 windows shifted by (py, px) patches; border windows hold 1-2 patches
        yy, xx = torch.meshgrid(torch.arange(pH0, device=dev), torch.arange(pW0, device=dev), indexing="ij")
        nW = (pW0 - 1 + px) // 2 + 1
        asg = (((yy + py) // 2) * nW + (xx + px) // 2).flatten()
        n = int(asg.max()) + 1
        cnt = torch.bincount(asg, minlength=n).float()
        cen = torch.stack([torch.zeros(n, device=dev).index_add_(0, asg, yy.flatten().float()) / cnt,
                           torch.zeros(n, device=dev).index_add_(0, asg, xx.flatten().float()) / cnt], -1)

        def poolf(t):
            o = torch.zeros(t.shape[0], n, t.shape[2], device=dev).index_add_(1, asg, t.float())
            return (o / cnt[None, :, None]).to(t.dtype)
        return poolf, (lambda t: t[:, asg]), cen

    if PHASE_POOL:
        assert dptfull and not RP_LAYERS and not BAND_BRIDGE, "-po needs -dpt (full-res DPT) and no -rp / -br"
    groups = []
    with torch.amp.autocast("cuda", dtype=model.amp_dtype):
        dino_all = None
        if BAND_BRIDGE:  # bridge frames (low DINO overlap with the previous frame) become anchors (section 16)
            outs = []
            for i in range(0, S, 8):
                o = agg.patch_embed((images[i:i + 8] - mean) / std)
                outs.append(o["x_norm_patchtokens"] if isinstance(o, dict) else o)
            dino_all = torch.cat(outs)
            br = _tfcore.bridge_frames(dino_all, S, dino_all.shape[1], BAND_BRIDGE, P0=0)
            sat_t = sat_t.clone()
            if br:
                sat_t[torch.tensor(br, device=dev)] = False
            anchors = (~sat_t).nonzero().squeeze(1).tolist()
            uni = set((~torch.as_tensor(sat, device=dev)).nonzero().squeeze(1).tolist())
            # attention frame order = anchors first: tell tfvggt which of them are bridges (whole keys, no prior)
            _tfcore._BRIDGES[:] = [r for r, f in enumerate(anchors) if f not in uni]
        parts_ = [((sat_t == False).nonzero().squeeze(1), False, None)]  # noqa: E712 (anchors first)
        sidx = sat_t.nonzero().squeeze(1)
        if PHASE_POOL:
            parts_ += [(sidx[ph::4], True, pp) for ph, pp in enumerate(((0, 0), (1, 1), (0, 1), (1, 0)))]
        else:
            parts_.append((sidx, True, None))
        for idx, is_sat, phase in parts_:
            if len(idx) == 0:
                continue
            if dino_all is not None:
                pt = dino_all[idx]
            else:
                pt = agg.patch_embed((images[idx] - mean) / std)
                if isinstance(pt, dict):
                    pt = pt["x_norm_patchtokens"]
            Sg = len(idx)
            cam = agg.camera_token[0, 1].unsqueeze(0).expand(Sg, -1, -1).clone()
            reg = agg.register_token[0, 1].unsqueeze(0).expand(Sg, -1, -1).clone()
            z = (idx == 0).nonzero()
            if len(z):
                cam[z[0, 0]] = agg.camera_token[0, 0]
                reg[z[0, 0]] = agg.register_token[0, 0]
            special = torch.cat([cam.to(pt.dtype), reg.to(pt.dtype)], 1)
            zeros = torch.zeros(Sg, P0, 2, device=dev)
            g0 = agg.position_getter(Sg, pH0, pW0, device=dev).float()
            pos_full = torch.cat([zeros, g0 + 1], 1)
            g1 = agg.position_getter(Sg, pH1, pW1, device=dev).float()
            gpool, gup = pool, up
            if phase is not None:
                gpool, gup, cen = phase_ops(*phase)
                pos_pool = torch.cat([zeros, cen[None].expand(Sg, -1, -1) + 1], 1)
            elif NATIVE_POOL_POS:  # ablation: pooled tokens keep the coarse grid's own coordinates
                pos_pool = torch.cat([zeros, g1 + 1], 1)
            else:
                pos_pool = torch.cat([zeros, torch.stack([g1[..., 0] * fy + (fy - 1) / 2,
                                                          g1[..., 1] * fx + (fx - 1) / 2], -1) + 1], 1)
            g = dict(idx=idx, sat=is_sat, dino=pt, special=special, pos_full=pos_full, pos_pool=pos_pool,
                     img=images[idx], mode="full", tok=torch.cat([special, pt], 1), taps={}, pool=gpool, up=gup)
            groups.append(g)
        C = groups[0]["tok"].shape[-1]
        kf_idx = None
        if kv and kv.startswith("cpool"):  # coordinate-consistent pooled K/V (frame 0 [+ S//5 uniform] whole)
            kf_list = [0] + (uniform_extra(S, S // 5, {0}) if kv == "cpoolu" else [])
            kf_idx = torch.tensor(kf_list, device=dev)
            cpos = torch.cat([g["pos_pool"][:, P0:] for g in groups])
        elif kv and len(groups) > 1 and not groups[0]["sat"]:
            # anchors (full-res in every layer) are also the whole-K/V keyframes: they come first in the concatenation
            kf_idx = torch.arange(len(groups[0]["idx"]), device=dev)[None]
        elif kv:  # whole (full-res K/V) frames for the grid path, chosen exactly as tfvggt does (concatenation order)
            from tfvggt.core import _select_keyframes_extra
            full0 = torch.cat([torch.cat([g["special"], g["dino"]], 1) for g in groups])
            kf_idx = _select_keyframes_extra(full0, 1, S, full0.shape[1], C, agg.keyframe_every)
        tick("dino")

        def set_mode(g, want):
            if g["mode"] == want:
                return
            sp, patch = g["tok"][:, :P0], g["tok"][:, P0:]
            if want == "pool":
                patch = g["pool"](patch)
            else:  # detail transfer: full-res DINO tokens + upsampled coarse update
                patch = g["dino"] + g["up"](patch - g["pool"](g["dino"]))
            g["tok"], g["mode"] = torch.cat([sp, patch], 1), want

        for l in range(agg.depth):
            for g in groups:
                if g["sat"]:
                    set_mode(g, "full" if band[0] <= l < band[1] else "pool")
            if l in RP_LAYERS and all(g["mode"] == "full" for g in groups):
                # residual-preserving coarse layer: block on pooled tokens of the full-res state, upsampled update
                # added to the full-res state (keeps all detail accumulated so far)
                xs = [torch.cat([g["tok"][:, :P0], pool(g["tok"][:, P0:])], 1) for g in groups]
                fp = [agg.frame_blocks[l](xp, pos=g["pos_pool"]) for xp, g in zip(xs, groups)]
                xg = torch.cat([f.reshape(1, -1, C) for f in fp], 1)
                pg = torch.cat([g["pos_pool"].reshape(1, -1, 2) for g in groups], 1)
                xg = agg.global_blocks[l](xg, pos=pg)
                off = 0
                for gi, g in enumerate(groups):
                    n = xs[gi].shape[0] * xs[gi].shape[1]
                    gp = xg[:, off:off + n].reshape(xs[gi].shape)
                    off += n
                    full = g["tok"]
                    fout = torch.cat([fp[gi][:, :P0], full[:, P0:] + up(fp[gi][:, P0:] - xs[gi][:, P0:])], 1)
                    g["tok"] = torch.cat([gp[:, :P0], full[:, P0:] + up(gp[:, P0:] - xs[gi][:, P0:])], 1)
                    if l in agg.intermediate_layer_idx:
                        tap = torch.cat([fout, g["tok"]], -1)
                        if g["sat"] and not dptfull:
                            tap = torch.cat([tap[:, :P0], pool(tap[:, P0:])], 1)
                        g["taps"][l] = (tap.unsqueeze(0), "full")
                tick("rp_layers")
                continue
            fouts = []
            for g in groups:
                pos = g["pos_full"] if g["mode"] == "full" else g["pos_pool"]
                g["tok"] = agg.frame_blocks[l](g["tok"], pos=pos)
                fouts.append(g["tok"])
            stage = "fine" if all(g["mode"] == "full" for g in groups) else "coarse"
            tick("frame_" + stage)
            x = torch.cat([g["tok"].reshape(1, -1, C) for g in groups], 1)
            p = torch.cat([(g["pos_full"] if g["mode"] == "full" else g["pos_pool"]).reshape(1, -1, 2)
                           for g in groups], 1)
            if FRAME_GLOBAL and not (agg.global_start_idx <= l <= agg.global_end_idx):
                # FlashVGGT weights: global blocks outside its cross-frame range act as frame attention
                outs = []
                for g in groups:
                    gpos = g["pos_full"] if g["mode"] == "full" else g["pos_pool"]
                    outs.append(agg.global_blocks[l](g["tok"], pos=gpos).reshape(1, -1, C))
                x = torch.cat(outs, 1)
            elif stage == "fine" and l in HUB_LAYERS and kv and len(groups) > 1 and not groups[0]["sat"]:
                x = _hub_global_block(agg.global_blocks[l], x, p, S, P0 + pH0 * pW0, P0, len(groups[0]["idx"]),
                                      pH0, pW0)
            elif stage == "fine" and l in KFOWN_LAYERS:  # keyframes + own frame only (role-aware non-core layer)
                n_kf = len(groups[0]["idx"]) if (len(groups) > 1 and not groups[0]["sat"]) else 1
                x = _kfown_global_block(agg.global_blocks[l], x, p, S, P0 + pH0 * pW0, P0, n_kf)
            elif kv and kv.startswith("cpool") and stage == "fine":
                x = _cpool_global_block(agg.global_blocks[l], x, p, S, P0 + pH0 * pW0, pH0, pW0, P0, kf_idx, cpos)
            elif kv and stage == "fine":  # tfvggt grid K/V compression (frame order = concat order)
                x = agg.global_blocks[l](x, pos=p, pH=pH0, pW=pW0, patch_start_idx=P0, keyframe_indices=kf_idx)
            else:
                x = agg.global_blocks[l](x, pos=p)
            off = 0
            for gi, g in enumerate(groups):
                n = g["tok"].shape[0] * g["tok"].shape[1]
                g["tok"] = x[:, off:off + n].reshape(g["tok"].shape)
                off += n
                if l in agg.intermediate_layer_idx:
                    tap = torch.cat([fouts[gi], g["tok"]], -1)
                    if g["sat"] and not dptfull and g["mode"] == "full":  # satellites' DPT on the pooled grid
                        tap = torch.cat([tap[:, :P0], pool(tap[:, P0:])], 1)
                    g["taps"][l] = (tap.unsqueeze(0), g["mode"])  # pooled taps are unpooled chunk-wise below
            tick("global_" + stage)

    with torch.amp.autocast("cuda", enabled=False):
        last = agg.depth - 1
        cam_tok = torch.zeros(1, S, 2 * C, device=dev, dtype=groups[0]["taps"][last][0].dtype)
        for g in groups:
            t, mode = g["taps"][last]
            cam_tok[0, g["idx"]] = t[0, :, 0]
        pose_enc = model.camera_head([cam_tok[:, :, None, :]])[-1]
        tick("camera_head")
        depth = torch.empty(S, H, W, device=dev)
        conf = torch.empty(S, H, W, device=dev)
        chunk = 8
        for g in groups:
            full_dpt = (not g["sat"]) or dptfull
            img_all = g["img"] if full_dpt else F.interpolate(
                g["img"], size=(pH1 * ps, pW1 * ps), mode="bilinear", align_corners=False, antialias=True)
            for i in range(0, len(g["idx"]), chunk):
                sl = slice(i, i + chunk)
                lst = [None] * agg.depth
                for l in agg.intermediate_layer_idx:
                    t, mode = g["taps"][l]
                    t = t[:, sl]
                    if full_dpt and g["sat"] and mode == "pool":  # detail transfer for a pooled tap
                        dn = g["dino"][sl]
                        det = dn - g["up"](g["pool"](dn))
                        t = torch.cat([t[:, :, :P0], g["up"](t[0, :, P0:])[None] + torch.cat([det, det], -1)[None]],
                                      2)
                    lst[l] = t
                with torch.amp.autocast("cuda", dtype=model.amp_dtype, enabled=DPT_HALF):
                    d, c = model.depth_head(lst, images=img_all[sl][None], patch_start_idx=P0)
                d, c = d[0, ..., 0].float(), c[0].float()
                if d.shape[-2:] != (H, W):
                    d = F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                    c = F.interpolate(c[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                depth[g["idx"][sl]], conf[g["idx"][sl]] = d, c
        tick("depth_head")
        extr, intr = pose_encoding_to_extri_intri(pose_enc, (H, W))
        pts = unproject_depth_map_to_point_map(depth[..., None], extr[0], intr[0])
    return pose_enc, depth, conf, pts, -1


BAND_BRIDGE = 0.0  # band mode (suffix -br<tau*100>): bridge frames become anchors, see _band_forward
FRAME_GLOBAL = False  # --weights flash: global blocks outside [global_start_idx, global_end_idx] run per frame
DPT_HALF = False  # run the DPT head under half-precision autocast (set from the config suffix -h16)
NATIVE_POOL_POS = False  # band mode ablation (suffix -nat): pooled tokens use the coarse grid's own coordinates
PHASE_POOL = False  # band mode (suffix -po, section 21): satellite j pools 2x2 windows shifted by phase j mod 4
RP_LAYERS = set()  # band mode (suffix -rp<l>.<l>...): residual-preserving coarse layers inside the full-res band
KFOWN_LAYERS = set()  # band mode (suffix -kfoall / -kfonc / -kfolate): global attention = keyframes + own frame only
NON_CORE = {9, 10, 11, 12, 19, 20, 22, 23}  # fine layers the sensitivity probe found insensitive (core: 13-18, 21)


HUB_LAYERS = set()  # band mode (suffix -hub / -hubnc): hub-and-spoke global attention, see _hub_global_block
HUB_WIN = 0  # suffix -hubw<m>: spokes also see the 2x2 grid of their m previous and m next spokes


def _hub_global_block(blk, x, pos, S, P, P0, n_kf, pH, pW):
    """Hub-and-spoke global attention on top of the AVU grid path (blk.attn.tf must hold the grid config).
    Hubs = the keyframes (first n_kf frames of the concatenation): their queries keep the full AVU key set (specials of
    every frame, keyframes whole, 2x2 grid of every other frame, mean key), so the keyframes stay connected through
    every frame. Spokes = the other frames: their queries drop the OTHER spokes' grid patches and see specials of every
    frame + keyframes whole + their own frame on the same 2x2 grid (own-frame density as in AVU, no inflation) + the
    mean key + their own key (diagonal). One softmax per query (log-sum-exp merge)."""
    attn = blk.attn
    o = _hub_attn(attn, blk.norm1(x), x, pos, S, P, P0, n_kf, pH, pW)
    N, H, D = x.shape[1], o.shape[1], o.shape[3]
    o = attn.proj(o[0].transpose(0, 1).reshape(1, N, H * D))
    x = x + blk.ls1(o)
    return x + blk.ls2(blk.mlp(blk.norm2(x)))


def _hub_attn(attn, h, x, pos, S, P, P0, n_kf, pH, pW):
    """Attention output [1, H, N, D] (before the projection) of _hub_global_block."""
    from tfvggt.core import _attn_lse
    q, k, v = _project_qkv(attn, h, pos)
    dt = _autocast_dtype()
    q, k, v = (t.to(dt).contiguous() for t in (q, k, v))
    _, H, N, D = q.shape
    dev = q.device
    nh = n_kf * P
    q4, k4, v4 = (t[0].reshape(H, S, P, D) for t in (q, k, v))
    Sn = S - n_kf
    g = torch.zeros(pH, pW, dtype=torch.bool, device=dev)
    g[::attn.tf["sub"][0], ::attn.tf["sub"][1]] = True
    g = g.flatten()
    gidx = g.nonzero().squeeze(1)
    scale = D ** -0.5
    if attn.tf.get("mean"):
        km = k4[:, n_kf:, P0:][:, :, ~g].float().mean((1, 2)).to(dt)  # [H, D] mean of every dropped patch
        vm = v4[:, n_kf:, P0:][:, :, ~g].float().mean((1, 2)).to(dt)
    # hubs: exactly the AVU key set (specials of every frame, keyframes whole, grid of every other frame, mean key;
    # whole frames have no dropped patches, so their diagonal term is empty)
    qh = q[:, :, :nh].contiguous()
    ck = torch.cat([k4[:, :, :P0].reshape(H, -1, D), k4[:, :n_kf, P0:].reshape(H, -1, D),
                    k4[:, n_kf:, P0:][:, :, gidx].reshape(H, -1, D)], 1)[None].contiguous()
    cv = torch.cat([v4[:, :, :P0].reshape(H, -1, D), v4[:, :n_kf, P0:].reshape(H, -1, D),
                    v4[:, n_kf:, P0:][:, :, gidx].reshape(H, -1, D)], 1)[None].contiguous()
    o_h, l_h = _attn_lse(qh, ck, cv)
    if attn.tf.get("mean"):
        lm = (qh[0] @ km[:, :, None]).squeeze(-1).float()[None] * scale
        w = torch.softmax(torch.stack([l_h.float(), lm]), 0)[..., None]
        o_h = (o_h.float() * w[0] + vm[None, :, None].float() * w[1]).to(o_h.dtype)
    del ck, cv
    # spokes
    qs = q4[:, n_kf:].reshape(1, H, Sn * P, D).contiguous()
    shared_k = torch.cat([k4[:, :, :P0].reshape(H, -1, D), k4[:, :n_kf, P0:].reshape(H, -1, D)], 1)[None].contiguous()
    shared_v = torch.cat([v4[:, :, :P0].reshape(H, -1, D), v4[:, :n_kf, P0:].reshape(H, -1, D)], 1)[None].contiguous()
    terms = [_attn_lse(qs, shared_k, shared_v)]
    kg = k4[:, n_kf:, P0:][:, :, gidx].transpose(0, 1)  # [Sn, H, ng, D] grid patches of every spoke
    vg = v4[:, n_kf:, P0:][:, :, gidx].transpose(0, 1)
    if HUB_WIN > 0 and Sn > 1:  # each spoke also sees the grid of its 2*HUB_WIN nearest spokes (window shifted at
        w = min(2 * HUB_WIN + 1, Sn)  # the ends so every spoke sees the same number of keys); same density as AVU
        start = (torch.arange(Sn, device=dev) - HUB_WIN).clamp(0, Sn - w)
        win = start[:, None] + torch.arange(w, device=dev)[None]  # [Sn, w] (concat order = time order of spokes)
        kg = kg[win].transpose(1, 2).reshape(Sn, H, -1, D)  # [Sn, w, H, ng, D] -> [Sn, H, w*ng, D]
        vg = vg[win].transpose(1, 2).reshape(Sn, H, -1, D)
    og, lg = _attn_lse(q4[:, n_kf:].transpose(0, 1).contiguous(), kg.contiguous(), vg.contiguous())  # frames as batch
    terms.append((og.transpose(0, 1).reshape(1, H, Sn * P, D), lg.transpose(0, 1).reshape(1, H, Sn * P)))
    if attn.tf.get("mean"):
        terms.append((vm[None, :, None], (qs[0] @ km[:, :, None]).squeeze(-1).float()[None] * scale))
    if attn.tf.get("diag"):
        drop = torch.zeros(P, dtype=torch.bool, device=dev)
        drop[P0:] = ~g
        ks = k4[:, n_kf:].reshape(1, H, Sn * P, D)
        s = (qs * ks).sum(-1, dtype=torch.float32) * scale
        s = s.masked_fill(~drop.repeat(Sn)[None, None], -float("inf"))
        terms.append((v4[:, n_kf:].reshape(1, H, Sn * P, D), s))
    o_s = torch.empty_like(terms[0][0])
    for i in range(0, Sn * P, 16384):
        sl = slice(i, i + 16384)
        w = torch.softmax(torch.stack([l[..., sl].float() for _, l in terms]), 0)
        acc = sum((o if o.shape[-2] == 1 else o[..., sl, :]).float() * wt[..., None] for (o, _), wt in zip(terms, w))
        o_s[..., sl, :] = acc.to(o_s.dtype)
    return torch.cat([o_h.to(o_s.dtype), o_s], 2)


KFO_CAL = ""  # "" plain keyframes + own frame; "ht": frame-sampled estimator (suffix -ht), see _kfown_ht


def _kfown_ht(q, k4, v4, S, P, P0, n_kf):
    """Frame-sampled global attention (Horvitz-Thompson re-weighting). mass_probe.py shows VGGT's global attention
    gives every frame about the same softmax mass (1/S) in most layers, frame 0 more in the correspondence core. So the
    keyframes stand for all the frames that are not keys: one softmax over
        special tokens of every frame (x1) + frame 0 patches (x1) + own-frame patches (x1)
        + patches of the other keyframes (x (#frames they stand for) / (#such keyframes)).
    Keyframe queries see their own frame inside the shared keyframe part; it is taken out exactly with a signed
    coefficient (c * T_kf + (1 - c) * T_own). Every query keeps the same key set (plus its own frame)."""
    from tfvggt.core import _attn_lse
    H, D = q.shape[1], q.shape[3]
    dev = q.device
    q4 = q[0].reshape(H, S, P, D)
    sp = (k4[:, :, :P0].reshape(H, -1, D)[None].contiguous(), v4[:, :, :P0].reshape(H, -1, D)[None].contiguous())
    parts = [_attn_lse(q, *sp)]
    parts.append(_attn_lse(q, k4[:, 0, P0:][None].contiguous(), v4[:, 0, P0:][None].contiguous()))  # frame 0
    if n_kf > 1:
        parts.append(_attn_lse(q, k4[:, 1:n_kf, P0:].reshape(H, -1, D)[None].contiguous(),
                               v4[:, 1:n_kf, P0:].reshape(H, -1, D)[None].contiguous()))
    o2, l2 = _attn_lse(q4.transpose(0, 1).contiguous(), k4[:, :, P0:].transpose(0, 1).contiguous(),
                       v4[:, :, P0:].transpose(0, 1).contiguous())  # own frame, frames as the batch
    parts.append((o2.transpose(0, 1).reshape(1, H, S * P, D), l2.transpose(0, 1).reshape(1, H, S * P)))
    # per query-frame coefficients: specials, frame 0, other keyframes, own frame
    f = torch.arange(S, device=dev)
    c_sp = torch.ones(S, device=dev)
    c_0 = torch.ones(S, device=dev)
    c_own = torch.ones(S, device=dev)
    c_k = torch.zeros(S, device=dev)
    if n_kf > 1:
        c_k[:] = (S - 2) / (n_kf - 1)  # non-keyframes: the n_kf-1 keyframes stand for the S-2 other non-ref frames
        c_k[0] = (S - 1) / (n_kf - 1)  # frame-0 queries
        if n_kf > 2:
            c = (S - 2) / (n_kf - 2)  # keyframe g != 0: n_kf-2 other keyframes stand for S-2 frames
            c_k[1:n_kf], c_own[1:n_kf] = c, 1 - c
        else:
            c_k[1:n_kf], c_own[1:n_kf] = 0.0, 1.0
    c_own[0] = 0.0  # frame 0's own patches are the frame-0 part
    coefs = [c_sp, c_0] + ([c_k] if n_kf > 1 else []) + [c_own]
    coefs = [c.repeat_interleave(P) for c in coefs]  # [N]
    N = S * P
    out = torch.empty_like(parts[0][0])
    for i in range(0, N, 16384):
        sl = slice(i, i + 16384)
        ls = torch.stack([l[..., sl].float() for _, l in parts])  # [T, 1, H, n]
        m = ls.max(0).values
        a = torch.stack([c[sl] for c in coefs])[:, None, None, :] * torch.exp(ls - m)  # signed weights
        den = a.sum(0).clamp_min(1e-20)
        acc = sum(o[..., sl, :].float() * w[..., None] for (o, _), w in zip(parts, a))
        out[..., sl, :] = (acc / den[..., None]).to(out.dtype)
    return out


def _kfown_global_block(blk, x, pos, S, P, P0, n_kf):
    """Global block whose keys are: special tokens of every frame + all patches of the keyframes (the first n_kf frames
    of the concatenation) + the query's own frame at full resolution. Non-keyframes' patches are not keys for other
    frames. One shared softmax over the two parts (log-sum-exp merge); keyframe queries do not count their frame twice.
    With KFO_CAL == "ht" the keyframes are re-weighted to stand for the dropped frames (_kfown_ht)."""
    from tfvggt.core import _attn_lse
    attn = blk.attn
    h = blk.norm1(x)
    q, k, v = _project_qkv(attn, h, pos)
    dt = _autocast_dtype()
    q, k, v = (t.to(dt) for t in (q, k, v))
    _, H, N, D = q.shape
    k4, v4, q4 = k[0].reshape(H, S, P, D), v[0].reshape(H, S, P, D), q[0].reshape(H, S, P, D)
    if KFO_CAL == "ht":
        o = _kfown_ht(q.contiguous(), k4, v4, S, P, P0, n_kf)
        o = attn.proj(o[0].transpose(0, 1).reshape(1, N, H * D))
        x = x + blk.ls1(o)
        return x + blk.ls2(blk.mlp(blk.norm2(x)))
    ks = torch.cat([k4[:, :, :P0].reshape(H, -1, D), k4[:, :n_kf, P0:].reshape(H, -1, D)], 1)[None].contiguous()
    vs = torch.cat([v4[:, :, :P0].reshape(H, -1, D), v4[:, :n_kf, P0:].reshape(H, -1, D)], 1)[None].contiguous()
    o1, l1 = _attn_lse(q.contiguous(), ks, vs)  # [1, H, N, D], [1, H, N]
    # own-frame patches, frames as the batch dimension
    o2, l2 = _attn_lse(q4.transpose(0, 1).contiguous(), k4[:, :, P0:].transpose(0, 1).contiguous(),
                       v4[:, :, P0:].transpose(0, 1).contiguous())  # [S, H, P, D], [S, H, P]
    l2 = l2.float().clone()
    l2[:n_kf] = -float("inf")  # keyframe queries already see their own frame in the shared part
    o2 = o2.transpose(0, 1).reshape(1, H, N, D)
    l2 = l2.transpose(0, 1).reshape(1, H, N)
    w = torch.softmax(torch.stack([l1.float(), l2]), 0)
    o = o1 * w[0][..., None].to(o1.dtype) + o2.to(o1.dtype) * w[1][..., None].to(o1.dtype)
    o = attn.proj(o[0].transpose(0, 1).reshape(1, N, H * D))
    x = x + blk.ls1(o)
    return x + blk.ls2(blk.mlp(blk.norm2(x)))


@torch.no_grad()
def adaptive_forward(model, images, s, ratio, prof=None, dptfull=True):
    """CoFi-A: layers < s on 2x2-pooled tokens (as CoFi); from layer s on, only the `ratio` fraction of cells with the
    largest DINO high-frequency energy are split back into their 4 full-res children (detail transfer); the other
    cells stay one coarse token. Every frame keeps the same token count (same number of split cells), so frame
    attention stays batched. The leftmost cell column (3 children under the nearest map) never splits.
    Global attention is full over the mixed token set. DPT gets full-res taps (unsplit cells by detail transfer)."""
    agg = model.aggregator
    dev = images.device
    S, _, H, W = images.shape
    ps, P0 = agg.patch_size, agg.patch_start_idx
    pH0, pW0 = H // ps, W // ps
    pH1, pW1 = pH0 // 2, pW0 // 2
    mean, std = MEAN.to(dev), STD.to(dev)

    def tick(name):
        if prof is not None:
            torch.cuda.synchronize()
            now = time.time()
            prof[name] = prof.get(name, 0.0) + now - prof["_t"]
            prof["_t"] = now

    if prof is not None:
        torch.cuda.synchronize()
        prof["_t"] = time.time()

    def pool(t):
        Sg, _, C = t.shape
        p = F.adaptive_avg_pool2d(t.transpose(1, 2).reshape(Sg, C, pH0, pW0).float(), (pH1, pW1))
        return p.flatten(2).transpose(1, 2).to(t.dtype)

    def up(t):
        Sg, _, C = t.shape
        u = F.interpolate(t.transpose(1, 2).reshape(Sg, C, pH1, pW1).float(), size=(pH0, pW0), mode="nearest")
        return u.flatten(2).transpose(1, 2).to(t.dtype)

    # parent cell of every full-res patch under the nearest map, and each cell's children
    parent = up(torch.arange(pH1 * pW1, device=dev, dtype=torch.float32).view(1, -1, 1))[0, :, 0].round().long()
    n_child = torch.bincount(parent, minlength=pH1 * pW1)
    splittable = n_child == 4
    children = torch.full((pH1 * pW1, 4), -1, dtype=torch.long, device=dev)
    order = torch.argsort(parent, stable=True)
    starts = torch.cumsum(n_child, 0) - n_child
    for c in splittable.nonzero().squeeze(1).tolist():
        children[c] = order[starts[c]:starts[c] + 4]
    with torch.amp.autocast("cuda", dtype=model.amp_dtype):
        D = agg.patch_embed((images - mean) / std)
        if isinstance(D, dict):
            D = D["x_norm_patchtokens"]
        C = D.shape[-1]
        cam = agg.camera_token[0, 1].unsqueeze(0).expand(S, -1, -1).clone()
        reg = agg.register_token[0, 1].unsqueeze(0).expand(S, -1, -1).clone()
        cam[0], reg[0] = agg.camera_token[0, 0], agg.register_token[0, 0]
        special = torch.cat([cam.to(D.dtype), reg.to(D.dtype)], 1)
        zeros = torch.zeros(S, P0, 2, device=dev)
        g0 = agg.position_getter(S, pH0, pW0, device=dev).float()  # [S, pH0*pW0, 2]
        pos_full = g0 + 1
        g1 = agg.position_getter(S, pH1, pW1, device=dev).float()
        fy, fx = pH0 / pH1, pW0 / pW1
        pos_cell = torch.stack([g1[..., 0] * fy + (fy - 1) / 2, g1[..., 1] * fx + (fx - 1) / 2], -1) + 1
        Dp = pool(D)
        det = D - up(Dp)  # high-frequency detail of DINO
        tick("dino")
        # coarse stage
        x = torch.cat([special, Dp], 1)
        pos_c = torch.cat([zeros, pos_cell], 1)
        taps = {}
        for l in range(s):
            f = agg.frame_blocks[l](x, pos=pos_c)
            x = agg.global_blocks[l](f.reshape(1, -1, C), pos=pos_c.reshape(1, -1, 2)).reshape(x.shape)
            if l in agg.intermediate_layer_idx:
                taps[l] = ("coarse", torch.cat([f, x], -1))
        tick("coarse")
        # choose split cells per frame: largest DINO detail energy among the splittable cells
        energy = torch.zeros(S, pH1 * pW1, device=dev)
        energy.index_add_(1, parent, det.float().pow(2).sum(-1))
        energy[:, ~splittable] = -1
        k = int(round(ratio * int(splittable.sum())))
        split = energy.topk(k, dim=1).indices  # [S, k]
        keep_mask = torch.ones(S, pH1 * pW1, dtype=torch.bool, device=dev)
        keep_mask.scatter_(1, split, False)
        keep = keep_mask.nonzero()[:, 1].view(S, -1)  # unsplit cells [S, n_keep]
        ch = children[split]  # [S, k, 4] full-res patch indices
        ch_flat = ch.reshape(S, -1)
        # build the mixed token set: specials, unsplit cell tokens, children of split cells (detail transfer)
        cells = x[:, P0:]
        upd = cells - Dp  # coarse update of every cell
        child_tok = torch.gather(D, 1, ch_flat[..., None].expand(-1, -1, C)) + \
            torch.gather(upd, 1, split.repeat_interleave(4, 1)[..., None].expand(-1, -1, C))
        x = torch.cat([x[:, :P0], torch.gather(cells, 1, keep[..., None].expand(-1, -1, C)), child_tok], 1)
        pos_m = torch.cat([zeros, torch.gather(pos_cell, 1, keep[..., None].expand(-1, -1, 2)),
                           torch.gather(pos_full, 1, ch_flat[..., None].expand(-1, -1, 2))], 1)
        n_keep = keep.shape[1]
        for l in range(s, agg.depth):
            f = agg.frame_blocks[l](x, pos=pos_m)
            x = agg.global_blocks[l](f.reshape(1, -1, C), pos=pos_m.reshape(1, -1, 2)).reshape(x.shape)
            if l in agg.intermediate_layer_idx:
                taps[l] = ("mixed", torch.cat([f, x], -1))
        tick("fine")

    with torch.amp.autocast("cuda", enabled=False):
        pose_enc = model.camera_head([taps[agg.depth - 1][1][:, 0][None, :, None, :]])[-1]
        depth = torch.empty(S, H, W, device=dev)
        conf = torch.empty(S, H, W, device=dev)
        for i in range(0, S, 8):
            sl = slice(i, i + 8)
            lst = [None] * agg.depth
            for l in agg.intermediate_layer_idx:
                kind, t = taps[l]
                t = t[sl]
                if kind == "coarse":
                    d2 = torch.cat([det[sl], det[sl]], -1).to(t.dtype)
                    t = torch.cat([t[:, :P0], up(t[:, P0:]) + d2], 1)
                else:
                    t = _to_full_slice(t, sl, keep, ch_flat, det, up, pH1, pW1, P0, n_keep)
                lst[l] = t[None]
            with torch.amp.autocast("cuda", dtype=model.amp_dtype, enabled=DPT_HALF):
                d, c = model.depth_head(lst, images=images[sl][None], patch_start_idx=P0)
            depth[sl], conf[sl] = d[0, ..., 0].float(), c[0].float()
        tick("depth_head")
        extr, intr = pose_encoding_to_extri_intri(pose_enc, (H, W))
        pts = unproject_depth_map_to_point_map(depth[..., None], extr[0], intr[0])
    tokens = S * (P0 + n_keep + 4 * k)
    return pose_enc, depth, conf, pts, tokens


def _to_full_slice(t, sl, keep, ch_flat, det, up, pH1, pW1, P0, n_keep):
    """Mixed-token tap of a slice of frames -> full-res tap (unsplit cells: upsampled cell token + DINO detail)."""
    Sg, _, Cc = t.shape
    kp, cf, dt_ = keep[sl], ch_flat[sl], det[sl]
    dd = dt_ if Cc == dt_.shape[-1] else torch.cat([dt_, dt_], -1)
    cell_full = torch.zeros(Sg, pH1 * pW1, Cc, device=t.device, dtype=t.dtype)
    cell_full.scatter_(1, kp[..., None].expand(-1, -1, Cc), t[:, P0:P0 + n_keep])
    out = up(cell_full) + dd.to(t.dtype)
    out.scatter_(1, cf[..., None].expand(-1, -1, Cc), t[:, P0 + n_keep:])
    return torch.cat([t[:, :P0], out], 1)


def run_adaptive(model, images, s, ratio, prof=None):
    images = images.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pose_enc, depth, conf, pts, tokens = adaptive_forward(model, images, s, ratio, prof)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    extr, _ = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
    w2c = np.tile(np.eye(4), (extr.shape[1], 1, 1))
    w2c[:, :3] = extr[0].float().cpu().numpy()
    out = dict(w2c=w2c, depth=depth.cpu().numpy(), conf=conf.cpu().numpy(), points=pts.float().cpu().numpy(),
               time=elapsed, peak_gb=torch.cuda.max_memory_allocated() / 1024**3, tokens=tokens)
    del images, depth, conf, pts
    torch.cuda.empty_cache()
    return out


def _cpool_global_block(blk, x, pos, S, P, pH0, pW0, P0, kf, cpos, prenorm=True):
    """Global block whose keys/values of non-whole frames are 2x2-pooled BEFORE RoPE (and before the key norm if
    prenorm) and then rotated at the cell centre (cpos) -- coordinate-consistent K/V pooling. Whole frames (kf) keep
    full-res keys; every query also sees its own key (diagonal); all parts share one softmax (log-sum-exp merge).
    x [1, S*P, C], pos [1, S*P, 2] (float), cpos [S, pH1*pW1, 2] (float), kf: LongTensor of whole frames."""
    from tfvggt.core import _attn_lse
    attn = blk.attn
    h = blk.norm1(x)
    B, N, C = h.shape
    H, D = attn.num_heads, attn.head_dim
    dt = _autocast_dtype()
    qkv = attn.qkv(h).reshape(B, N, 3, H, D).permute(2, 0, 3, 1, 4)
    q, k_raw, v = qkv.unbind(0)  # [1, H, N, D]
    q = attn.rope(attn.q_norm(q), pos)
    k = attn.rope(attn.k_norm(k_raw), pos)
    pH1, pW1 = pH0 // 2, pW0 // 2
    whole = torch.zeros(S, dtype=torch.bool, device=x.device)
    whole[kf] = True
    r_idx, w_idx = (~whole).nonzero().squeeze(1), whole.nonzero().squeeze(1)

    def pool_frames(t):  # [1, H, N, D] -> pooled patch part of the non-whole frames [H, R, pH1*pW1, D]
        t4 = t[0].reshape(H, S, P, D)[:, r_idx, P0:]
        R = t4.shape[1]
        t4 = t4.reshape(H * R, pH0, pW0, D).permute(0, 3, 1, 2).float()
        return F.adaptive_avg_pool2d(t4, (pH1, pW1)).permute(0, 2, 3, 1).reshape(H, R, pH1 * pW1, D)

    kp = pool_frames(k_raw if prenorm else attn.k_norm(k_raw))
    if prenorm:
        kp = attn.k_norm(kp.to(k_raw.dtype))
    kp = attn.rope(kp.reshape(1, H, -1, D).to(dt), cpos[r_idx].reshape(1, -1, 2))
    vp = pool_frames(v).reshape(1, H, -1, D).to(dt)
    k4, v4 = k.reshape(H, S, P, D), v.reshape(H, S, P, D)
    kc = torch.cat([k4[:, :, :P0].reshape(1, H, -1, D).to(dt), k4[:, w_idx, P0:].reshape(1, H, -1, D).to(dt), kp], 2)
    vc = torch.cat([v4[:, :, :P0].reshape(1, H, -1, D).to(dt), v4[:, w_idx, P0:].reshape(1, H, -1, D).to(dt), vp], 2)
    q = q.to(dt).contiguous()
    o, l = _attn_lse(q, kc.contiguous(), vc.contiguous())
    # diagonal: each patch query of a non-whole frame also sees its own (full-res) key
    dropped = torch.zeros(S, P, dtype=torch.bool, device=x.device)
    dropped[r_idx, P0:] = True
    s = (q[0] * k[0].to(dt)).sum(-1, dtype=torch.float32) * D ** -0.5  # [H, N]
    s = s.masked_fill(~dropped.flatten()[None], -float("inf"))
    w = torch.softmax(torch.stack([l[0].float(), s]), 0)  # [2, H, N]
    o = o[0] * w[0][..., None].to(o.dtype) + v[0].to(o.dtype) * w[1][..., None].to(o.dtype)
    o = attn.proj(o.transpose(0, 1).reshape(1, N, H * D))
    x = x + blk.ls1(o)
    return x + blk.ls2(blk.mlp(blk.norm2(x)))


# ------------------------------------------------------------------------------- keyframe-context inference (KC<k>)
# Two tiers of frames, same weights. Pass 1 ("map"): plain VGGT on the keyframes only (frame 0 + S//k - 1 uniform),
# caching every global layer's keys/values. Pass 2 ("registration"): every other frame, in batches of independent
# frames, runs the whole network with global attention over [cached keyframe keys + its own frame] in one softmax: for
# that frame this is exactly VGGT on the input (keyframes + this frame) when the keyframes do not look back at it.
# Every frame is therefore processed in (nearly) the same context, the keyframe set, of K+1 <= ~25 frames (VGGT was
# trained on <= 24), unlike the role-aware / hub variants (section 13) where keyframes saw all S frames and the other
# frames only K. Cost: K^2 + (S-K)K frame pairs instead of S^2; memory bounded by the batch. The camera head (which
# attends across frames) runs once on all S camera tokens; DPT runs per batch.
KC_BATCH = 16
KC_COFI = False  # suffix -cofi: pass-2 frames run CoFi (2x2-pooled tokens in layers 0-8, detail transfer at 9)


def _kc_embed(model, images, first):
    agg = model.aggregator
    dev = images.device
    pt = agg.patch_embed((images - MEAN.to(dev)) / STD.to(dev))
    if isinstance(pt, dict):
        pt = pt["x_norm_patchtokens"]
    n = images.shape[0]
    cam = agg.camera_token[0, 1].unsqueeze(0).expand(n, -1, -1).clone()
    reg = agg.register_token[0, 1].unsqueeze(0).expand(n, -1, -1).clone()
    if first:
        cam[0], reg[0] = agg.camera_token[0, 0], agg.register_token[0, 0]
    ps, P0 = agg.patch_size, agg.patch_start_idx
    pH, pW = images.shape[-2] // ps, images.shape[-1] // ps
    pos = agg.position_getter(n, pH, pW, device=dev) + 1
    pos = torch.cat([torch.zeros(n, P0, 2, device=dev, dtype=pos.dtype), pos], 1)
    return torch.cat([cam.to(pt.dtype), reg.to(pt.dtype), pt], 1), pos, pt


def _kc_map_global(blk, x, pos):
    """plain global block on the keyframes ([1, K*P, C]) that also returns its keys / values"""
    attn = blk.attn
    q, k, v = _project_qkv(attn, blk.norm1(x), pos)
    dt = _autocast_dtype()
    q, k, v = (t.to(dt).contiguous() for t in (q, k, v))
    _, H, N, D = q.shape
    o = F.scaled_dot_product_attention(q, k, v)
    x = x + blk.ls1(attn.proj(o.transpose(1, 2).reshape(1, N, H * D)))
    return x + blk.ls2(blk.mlp(blk.norm2(x))), k, v


def _kc_reg_global(blk, x, pos, kk, vv):
    """global block for B independent frames ([B, P, C]): each frame's queries see the cached keyframe keys/values
    (kk, vv: [1, H, K*P, D]) and their own frame, merged into one softmax through the log-sum-exps"""
    from tfvggt.core import _attn_lse
    attn = blk.attn
    q, k, v = _project_qkv(attn, blk.norm1(x), pos)
    dt = _autocast_dtype()
    q, k, v = (t.to(dt).contiguous() for t in (q, k, v))
    B, H, P, D = q.shape
    o1, l1 = _attn_lse(q.transpose(0, 1).reshape(1, H, B * P, D).contiguous(), kk, vv)
    o2, l2 = _attn_lse(q, k, v)
    o1 = o1[0].reshape(H, B, P, D).transpose(0, 1)
    l1 = l1[0].reshape(H, B, P).transpose(0, 1)
    w = torch.softmax(torch.stack([l1.float(), l2.float()]), 0)[..., None]
    o = (o1.float() * w[0] + o2.float() * w[1]).to(dt)
    x = x + blk.ls1(attn.proj(o.transpose(1, 2).reshape(B, P, H * D)))
    return x + blk.ls2(blk.mlp(blk.norm2(x)))


def _kc_heads(model, imgs, taps, idx, depth, conf, cam_tok, P0):
    agg = model.aggregator
    last = agg.depth - 1
    with torch.amp.autocast("cuda", enabled=False):
        cam_tok[0, idx] = taps[last][0, :, 0].to(cam_tok.dtype)
        for i in range(0, len(idx), 8):
            lst = [None] * agg.depth
            for l in agg.intermediate_layer_idx:
                lst[l] = taps[l][:, i:i + 8]
            with torch.amp.autocast("cuda", dtype=model.amp_dtype, enabled=DPT_HALF):
                d, c = model.depth_head(lst, images=imgs[i:i + 8][None], patch_start_idx=P0)
            depth[idx[i:i + 8]], conf[idx[i:i + 8]] = d[0, ..., 0].float(), c[0].float()


@torch.no_grad()
def kc_forward(model, images, kf_mask, prof=None):
    agg = model.aggregator
    dev = images.device
    S, _, H, W = images.shape
    ps, P0 = agg.patch_size, agg.patch_start_idx
    pH0, pW0 = H // ps, W // ps
    kf = [int(i) for i in np.nonzero(kf_mask)[0]]
    assert kf[0] == 0, "frame 0 must be a keyframe"
    rest = [i for i in range(S) if not kf_mask[i]]
    depth = torch.empty(S, H, W, device=dev)
    conf = torch.empty(S, H, W, device=dev)
    cache = []
    # ---- pass 1: VGGT on the keyframes
    with torch.amp.autocast("cuda", dtype=model.amp_dtype):
        x, pos, _ = _kc_embed(model, images[kf], first=True)
        K, P, C = x.shape
        cam_tok = torch.zeros(1, S, 2 * C, device=dev)
        taps = {}
        for l in range(agg.depth):
            x = agg.frame_blocks[l](x, pos=pos)
            fo = x
            xg, kk, vv = _kc_map_global(agg.global_blocks[l], x.reshape(1, K * P, C), pos.reshape(1, K * P, 2))
            cache.append((kk, vv))
            x = xg.reshape(K, P, C)
            if l in agg.intermediate_layer_idx:
                taps[l] = torch.cat([fo, x], -1)[None]
    _kc_heads(model, images[kf], taps, torch.tensor(kf, device=dev), depth, conf, cam_tok, P0)
    del taps, x, xg
    # ---- pass 2: register the other frames against the keyframe cache
    pH1, pW1 = pH0 // 2, pW0 // 2
    fy, fx = pH0 / pH1, pW0 / pW1

    def pool(t):
        n, _, c = t.shape
        p = F.adaptive_avg_pool2d(t.transpose(1, 2).reshape(n, c, pH0, pW0).float(), (pH1, pW1))
        return p.flatten(2).transpose(1, 2).to(t.dtype)

    def up(t):
        n, _, c = t.shape
        u = F.interpolate(t.transpose(1, 2).reshape(n, c, pH1, pW1).float(), size=(pH0, pW0), mode="nearest")
        return u.flatten(2).transpose(1, 2).to(t.dtype)

    for b0 in range(0, len(rest), KC_BATCH):
        bi = rest[b0:b0 + KC_BATCH]
        n = len(bi)
        with torch.amp.autocast("cuda", dtype=model.amp_dtype):
            x, pos, dino = _kc_embed(model, images[bi], first=False)
            coarse = KC_COFI
            if coarse:  # CoFi: pooled patch tokens at the patch-centre coordinates of the full-res grid
                g1 = agg.position_getter(n, pH1, pW1, device=dev).float()
                pos_c = torch.cat([torch.zeros(n, P0, 2, device=dev), torch.stack(
                    [g1[..., 0] * fy + (fy - 1) / 2, g1[..., 1] * fx + (fx - 1) / 2], -1) + 1], 1)
                x = torch.cat([x[:, :P0], pool(x[:, P0:])], 1)
            taps = {}
            for l in range(agg.depth):
                if coarse and l == 9:  # detail transfer back to full resolution
                    x = torch.cat([x[:, :P0], dino + up(x[:, P0:] - pool(dino))], 1)
                    coarse = False
                p = pos_c if coarse else pos
                x = agg.frame_blocks[l](x, pos=p)
                fo = x
                # (coarse queries see the full-res keyframe cache; their positions are full-res coordinates)
                x = _kc_reg_global(agg.global_blocks[l], x, p, *cache[l])
                if l in agg.intermediate_layer_idx:
                    t = torch.cat([fo, x], -1)
                    if coarse:  # pooled tap -> full res by detail transfer (as CoFi -dpt)
                        det = dino - up(pool(dino))
                        t = torch.cat([t[:, :P0], up(t[:, P0:]) + torch.cat([det, det], -1)], 1)
                    taps[l] = t[None]
        _kc_heads(model, images[bi], taps, torch.tensor(bi, device=dev), depth, conf, cam_tok, P0)
        del taps, x
    del cache
    with torch.amp.autocast("cuda", enabled=False):
        pose_enc = model.camera_head([cam_tok[:, :, None, :]])[-1]
        extr, intr = pose_encoding_to_extri_intri(pose_enc, (H, W))
        pts = unproject_depth_map_to_point_map(depth[..., None], extr[0], intr[0])
    return pose_enc, depth, conf, pts


def run_kc(model, images, kf_mask, prof=None):
    images = images.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pose_enc, depth, conf, pts = kc_forward(model, images, kf_mask, prof)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    extr, _ = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
    w2c = np.tile(np.eye(4), (extr.shape[1], 1, 1))
    w2c[:, :3] = extr[0].float().cpu().numpy()
    out = dict(w2c=w2c, depth=depth.cpu().numpy(), conf=conf.cpu().numpy(),
               points=pts.float().cpu().numpy() if torch.is_tensor(pts) else np.asarray(pts, dtype=np.float32),
               time=elapsed, peak_gb=torch.cuda.max_memory_allocated() / 1024**3, tokens=len(images) * 1041)
    del images, depth, conf, pts
    torch.cuda.empty_cache()
    return out


def run_band(model, images, sat, band, dptfull=False, kv=None, prof=None):
    images = images.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pose_enc, depth, conf, pts, _ = band_forward(model, images, sat, band, prof=prof, dptfull=dptfull, kv=kv)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    extr, _ = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
    w2c = np.tile(np.eye(4), (extr.shape[1], 1, 1))
    w2c[:, :3] = extr[0].float().cpu().numpy()
    n_full = band[1] - band[0]
    S_sat = int(np.asarray(sat).sum())
    tok = (len(sat) - S_sat) * 1041 + S_sat * (5 + (images.shape[-2] // 28) * (images.shape[-1] // 28))
    out = dict(w2c=w2c, depth=depth.cpu().numpy(), conf=conf.cpu().numpy(), points=pts.float().cpu().numpy(),
               time=elapsed, peak_gb=torch.cuda.max_memory_allocated() / 1024**3, tokens=tok, full_layers=n_full)
    del images, depth, conf, pts
    torch.cuda.empty_cache()
    return out


def run_mixres(model, images, sat, scale, rope, asym, prof=None, pool=False, bias=False, exact=False):
    images = images.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pose_enc, depth, conf, pts, tokens = mixres_forward(model, images, sat, scale, rope, asym, prof, pool, bias,
                                                        exact)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    extr, _ = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
    w2c = np.tile(np.eye(4), (extr.shape[1], 1, 1))
    w2c[:, :3] = extr[0].float().cpu().numpy()
    out = dict(w2c=w2c, depth=depth.cpu().numpy(), conf=conf.cpu().numpy(), points=pts.float().cpu().numpy(),
               time=elapsed, peak_gb=torch.cuda.max_memory_allocated() / 1024**3, tokens=tokens)
    del images, depth, conf, pts
    torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------------------------------------- configs
def parse_cfg(name, S):
    """-> dict(kind, sat, scale, rope, asym, pool, bias)"""
    c = dict(kind="mr", sat=None, scale=1.0, rope="native", asym=False, pool=False, bias=False, exact=False)
    if name == "B1":
        return dict(c, kind="b1")
    if name.startswith("ext:"):  # an external baseline in the same harness (ext_baselines.py, section 17); first, so
        return dict(c, kind="ext")  # that ext:<model>@<tfvggt config> never reaches the band parser below
    if name.startswith("Adapt"):  # Adapt<s>-r<percent of cells split in the fine stage>[-h16]
        parts = name.split("-")
        return dict(c, kind="adapt", s=int(parts[0][5:]), ratio=int(parts[1][1:]) / 100, h16="h16" in parts,
                    sat=np.ones(S, bool))
    if "band" in name:  # Uband<a>-<b>[-dpt][-h16][-ave|-avu][@<tfvggt config>]  (A<k>-band...: anchors stay full res)
        base, _, kvname = name.partition("@")
        head, _, rng = base.partition("band")
        parts = rng.split("-")
        a, b = int(parts[0]), int(parts[1])
        c["bridge"] = next((int(p[2:]) / 100 for p in parts[2:] if p.startswith("br") and p[2:].isdigit()), 0.0)
        c["dptfull"] = "dpt" in parts[2:]
        c["h16"] = "h16" in parts[2:]
        c["nat"] = "nat" in parts[2:]
        c["po"] = "po" in parts[2:]
        c["rp"] = next((set(int(v) for v in p[2:].split(".")) for p in parts[2:] if p.startswith("rp")), set())
        c["kfown"] = (set(range(9, 24)) if "kfoall" in parts[2:] else NON_CORE if "kfonc" in parts[2:]
                      else {19, 20, 22, 23} if "kfolate" in parts[2:] else set())
        c["kfocal"] = "ht" if "ht" in parts[2:] else ""  # frame-sampled (Horvitz-Thompson) keyframe attention
        hubw = next((int(p[4:]) for p in parts[2:] if p.startswith("hubw") and p[4:].isdigit()), 0)
        c["hub"] = set(range(9, 24)) if ("hub" in parts[2:] or hubw) else NON_CORE if "hubnc" in parts[2:] else set()
        c["hubw"] = hubw
        named = {"ave": "AVE-s4e36", "avu": "AVU-u5", "cpool": "cpool", "cpoolu": "cpoolu"}
        c["kv"] = kvname or next((named[p] for p in parts[2:] if p in named), None)
        if head == "U":
            sat = np.ones(S, bool)
        else:
            k = int(head.strip("-")[1:])
            sat = np.ones(S, bool)
            sat[[0] + uniform_extra(S, max(0, S // k - 1), {0})] = False
        return dict(c, kind="band", sat=sat, band=(a, b))
    if name.startswith("KC"):  # KC<k>[-cofi][-h16]: keyframe-context inference (frame 0 + S//k - 1 uniform keyframes)
        parts = name.split("-")
        kfm = np.zeros(S, bool)
        kfm[[0] + uniform_extra(S, max(0, S // int(parts[0][2:]) - 1), {0})] = True
        return dict(c, kind="kc", sat=~kfm, cofi="cofi" in parts, h16="h16" in parts)
    if name.startswith("tf:"):  # a tfvggt configuration (AVGGT re-implementation, AVE, AVU, ...)
        return dict(c, kind="tf")
    if name == "MR-all":
        return dict(c, sat=np.zeros(S, bool))
    if name.startswith("Upool"):  # every frame: full-res DINO, pooled aggregator tokens (Upool = 0.5, Upool70 = 0.7)
        digits = name[5:].split("-")[0]
        return dict(c, sat=np.ones(S, bool), scale=int(digits) / 100 if digits else 0.5, rope="scaled", pool=True,
                    exact=name.endswith("exact"))
    if name.startswith("U"):  # U50: every frame at 0.5, own grid; U50s: same with full-res (scaled) coordinates
        sc = name.endswith("s")
        return dict(c, sat=np.ones(S, bool), scale=int(name[1:].rstrip("s")) / 100, rope="scaled" if sc else "native")
    parts = name.split("-")  # A<k>-s<s>-<rope>[-asym][-pool][-bias][-exact]
    k = int(parts[0][1:])
    anchors = [0] + uniform_extra(S, max(0, S // k - 1), {0})
    sat = np.ones(S, bool)
    sat[anchors] = False
    return dict(c, sat=sat, scale=int(parts[1][1:]) / 100, rope=parts[2], asym="asym" in parts,
                pool="pool" in parts, bias="bias" in parts, exact="exact" in parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--frames", nargs="+", type=int, default=[50])
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--no-vggt", action="store_true", help="do not load VGGT (only ext: configurations)")
    ap.add_argument("--weights", default="vggt", choices=["vggt", "flash"],
                    help="flash: fine-tuned FlashVGGT weights for band/tf configs (CoFi etc. plugged into FlashVGGT)")
    ap.add_argument("--lowmem", action="store_true",
                    help="tf: configs use the streaming forward of tfvggt.longseq (long sequences on a 16 GB T4)")
    ap.add_argument("--shuffle", type=int, default=None,
                    help="seed: present the frames in a random order (images, depth and poses permuted together): "
                         "unordered-collection test of order-dependent choices (anchors, keyframes, phases)")
    ap.add_argument("--warmup", type=int, default=0,
                    help="K > 0: before the timed runs, every configuration runs once on the first sequence with K "
                         "frames, untimed and not recorded (CUDA/cuBLAS start-up costs stay out of the first timing)")
    ap.add_argument("--save-poses", action="store_true", help="section 26: store w2c + gt_c2w per row (no --arb-scores)")
    ap.add_argument("--ctx", type=int, default=1,
                    help="section 25: K > 1 = the model sees (N-1)*K+1 frames spread over the sequence (the N "
                         "evaluated frames plus K-1 in-between frames per gap); every metric is computed on the N "
                         "evaluated frames only (exactly the frames of a plain N-frame run); time = the whole run")
    ap.add_argument("--arb-scores", action="store_true",
                    help="section 23: label-free arbitration scores of every prediction (arbiter_scores.py, on the "
                         "GPU, stride-4 grid) in the row as `arb`, their cost as `arb_time` (not part of `time`)")
    args = ap.parse_args()

    done = set()
    if Path(args.out).exists():
        for line in open(args.out, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["seq"], r["N"], r["config"]))
    global FRAME_GLOBAL
    FRAME_GLOBAL = args.weights == "flash"
    model = None if args.no_vggt else build_model(args.weights)
    if model is not None:
        model.lowmem = args.lowmem
    data_root = ROOT / "tfvggt" / "data"
    for seq in args.seqs:
        if ":" in seq:  # dataset spec (tum:<name>, 7scenes:<scene>/<seq>): found in /kaggle/input or downloaded
            from tfvggt.datasets import resolve
            seq_dir = resolve(seq)
        else:
            seq_dir = data_root / seq
        warm = [(args.warmup, False)] if args.warmup and seq == args.seqs[0] else []
        for N, record in warm + [(n, True) for n in args.frames]:
            images, gt_depth, gt_c2w, K = load_sequence(seq_dir, N)
            keep = None
            if args.ctx > 1:  # denser temporal context, same evaluated frames
                assert args.shuffle is None, "--ctx and --shuffle do not combine"
                L = len(list(Path(seq_dir).glob("*.pose.txt")))
                ids = lambda n: np.unique(np.linspace(0, L - 1, n).round().astype(int))  # noqa: E731
                M = (N - 1) * args.ctx + 1
                if len(ids(M)) != M or not np.array_equal(ids(M)[::args.ctx], ids(N)):
                    print(f"{seq:28s} N={N:3d} ctx={args.ctx}: sequence too short for the context ({L} frames)")
                    continue
                images, gt_depth, gt_c2w, K = load_sequence(seq_dir, M)
                keep = np.arange(0, M, args.ctx)
                gt_depth, gt_c2w = gt_depth[keep], gt_c2w[keep]
            S = len(images)
            if args.shuffle is not None:
                perm = np.random.default_rng(args.shuffle).permutation(S)
                images, gt_depth, gt_c2w = images[torch.as_tensor(perm)], gt_depth[perm], gt_c2w[perm]
            ref = None
            for name in args.configs:
                # optional suffixes: ~T<temperature spec>, ~K<l1.l2..> (depth pruning), ~H (fp16 DPT on the lowmem path)
                base, *segs = name.split("~")
                opts = {g[0]: g[1:] for g in segs if g}
                tspec, kspec = opts.get("T", ""), opts.get("K", "")
                if model is not None:
                    model.dpt_half = "H" in opts
                c = parse_cfg(base, S)
                sat = c["sat"]
                if record and (seq, N, name) in done and name != "B1":
                    continue
                prof = {} if args.profile else None
                if c["kind"] in ("b1", "tf"):
                    if c["kind"] == "tf":
                        configure(model, **CONFIGS[base[3:]][1])
                    set_temp(model, tspec, S)
                    set_skip(model, kspec, opts.get("G", ""))
                    try:
                        pred = tf_predict(model, images)
                    finally:
                        configure(model)  # back to plain full attention
                        set_temp(model, "", S)
                        set_skip(model, "")
                    pred["tokens"] = S * (5 + (images.shape[-2] // 14) * (images.shape[-1] // 14))
                elif c["kind"] == "ext":
                    import ext_baselines
                    torch.cuda.empty_cache()  # cached blocks of the previous config (untimed): no fragmentation OOM
                    try:
                        pred = ext_baselines.predict(base[4:], images)
                    except torch.cuda.OutOfMemoryError:  # a memory limit is a result too: log it, go on
                        print(f"{seq:28s} N={N:3d} {name:22s} OOM (does not fit on this GPU)", flush=True)
                        torch.cuda.empty_cache()
                        continue
                    pred["tokens"] = S * (5 + (images.shape[-2] // 14) * (images.shape[-1] // 14))
                elif c["kind"] in ("band", "adapt"):
                    global DPT_HALF, NATIVE_POOL_POS, RP_LAYERS, KFOWN_LAYERS, KFO_CAL, HUB_LAYERS, HUB_WIN, BAND_BRIDGE
                    global PHASE_POOL
                    PHASE_POOL = c.get("po", False)
                    DPT_HALF = c.get("h16", False)
                    BAND_BRIDGE = c.get("bridge", 0.0)
                    NATIVE_POOL_POS = c.get("nat", False)
                    RP_LAYERS = c.get("rp", set())
                    KFOWN_LAYERS = c.get("kfown", set())
                    KFO_CAL = c.get("kfocal", "")
                    HUB_LAYERS = c.get("hub", set())
                    HUB_WIN = c.get("hubw", 0)
                    set_temp(model, tspec, S)
                    try:
                        if c["kind"] == "band":
                            pred = run_band(model, images, sat, c["band"], c.get("dptfull", False), c.get("kv"), prof)
                        else:
                            pred = run_adaptive(model, images, c["s"], c["ratio"], prof)
                    finally:
                        set_temp(model, "", S)
                elif c["kind"] == "kc":
                    global KC_COFI
                    KC_COFI, DPT_HALF = c["cofi"], c["h16"]
                    set_temp(model, tspec, S)
                    try:
                        pred = run_kc(model, images, ~sat, prof)
                    finally:
                        set_temp(model, "", S)
                else:
                    pred = run_mixres(model, images, sat, c["scale"], c["rope"], c["asym"], prof, c["pool"], c["bias"],
                                      c["exact"])
                if not record:  # warm-up pass: nothing is kept
                    print(f"{seq:28s} N={S:3d} {name:22s} warm-up {pred['time']:6.2f}s (not recorded)", flush=True)
                    del pred
                    continue
                if name == "B1":
                    ref = pred
                    if (seq, N, name) in done:
                        continue
                ev_images = images
                if keep is not None:  # metrics on the evaluated frames only
                    pred = {k: (v[keep] if hasattr(v, "shape") and len(getattr(v, "shape", ())) and v.shape[0] == S
                                else v) for k, v in pred.items()}
                    sat = sat[keep] if sat is not None else None
                    ev_images = images[torch.as_tensor(keep)]
                m = dict(seq=seq, N=len(keep) if keep is not None else S, config=name, time=pred["time"],
                         peak_gb=pred["peak_gb"], tokens=pred["tokens"])
                if keep is not None:
                    m["ctx"] = args.ctx
                if args.shuffle is not None:
                    m["shuffle"] = args.shuffle
                if "mref" in pred:  # section 26 multi-reference consensus: reference frames, medoid, members' poses
                    m["mref"] = {k: v for k, v in pred["mref"].items() if k != "w2c_all" or args.save_poses or args.arb_scores}
                if "sparsity" in pred:  # Block-Sparse re-implementation: effective sparsity of its block map
                    m["sparsity"] = pred["sparsity"]
                m.update(pose_metrics_multi(pred["w2c"], gt_c2w, sat))
                m.update(depth_metrics(pred["depth"], gt_depth))
                if sat is not None and sat.any() and (~sat).any():
                    m["absrel_anchor"] = depth_metrics(pred["depth"][~sat], gt_depth[~sat])["absrel"]
                    m["absrel_sat"] = depth_metrics(pred["depth"][sat], gt_depth[sat])["absrel"]
                m.update(point_metrics(pred["points"], pred["conf"], gt_depth, K, gt_c2w))
                if args.arb_scores:
                    import arbiter_scores
                    t_arb = time.time()
                    gray = (0.299 * ev_images[:, 0] + 0.587 * ev_images[:, 1] + 0.114 * ev_images[:, 2]).float().cpu().numpy()
                    st = arbiter_scores.ST
                    m["arb"] = {k: round(v, 5) for k, v in arbiter_scores.scores(dict(
                        w2c=np.asarray(pred["w2c"], dtype=np.float32), stride=st,
                        points=np.asarray(pred["points"])[:, ::st, ::st], depth=np.asarray(pred["depth"])[:, ::st, ::st],
                        conf=np.asarray(pred["conf"])[:, ::st, ::st]), gray, dev="cuda").items()}
                    w2c_t = torch.tensor(np.asarray(pred["w2c"]), device="cuda").float()
                    pc = torch.einsum("sij,shwj->shwi", w2c_t[:, :3, :3],
                                      torch.tensor(np.asarray(pred["points"])[:, ::st, ::st], device="cuda").float()) \
                        + w2c_t[:, :3, 3][:, None, None]
                    kfit = arbiter_scores.fit_K(pc, st)
                    torch.cuda.synchronize()
                    m["arb_time"] = time.time() - t_arb
                    # the expert's poses and fitted intrinsics: epipolar arbitration offline (arbiter_scores.py)
                    m["w2c"] = np.round(np.asarray(pred["w2c"], dtype=np.float64)[:, :3], 5).tolist()
                    m["kfit"] = np.round(kfit.cpu().numpy().astype(np.float64), 3).tolist()
                    # ground-truth poses of the same frames: fused / cascaded systems are scored offline, no local data
                    m["gt_c2w"] = np.round(np.asarray(gt_c2w, dtype=np.float64)[:, :3], 5).tolist()
                elif args.save_poses:  # section 26: poses only (offline fusion / consensus), no arbitration scores
                    m["w2c"] = np.round(np.asarray(pred["w2c"], dtype=np.float64)[:, :3], 5).tolist()
                    m["gt_c2w"] = np.round(np.asarray(gt_c2w, dtype=np.float64)[:, :3], 5).tolist()
                if ref is not None and name != "B1":
                    m["fid_pose"] = pose_metrics_multi(pred["w2c"], np.linalg.inv(ref["w2c"]))["auc30"]
                    d = pred["depth"] * np.median(ref["depth"]) / np.median(pred["depth"])
                    m["fid_depth"] = float(np.mean(np.abs(d - ref["depth"]) / ref["depth"]))
                if prof:
                    m["prof"] = {k: round(v, 3) for k, v in prof.items() if not k.startswith("_")}
                m = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(m) + "\n")
                print(f"{seq:28s} N={S:3d} {name:22s} auc30={m['auc30']:6.2f} auc5={m['auc5']:6.2f} "
                      f"absrel={m['absrel']:.4f} cd={m['chamfer']:.4f} t={m['time']:6.2f}s tok={m['tokens']} "
                      f"fid={m.get('fid_pose', float('nan')):6.2f}", flush=True)
                del pred
            del images


if __name__ == "__main__":
    main()
