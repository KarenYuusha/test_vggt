"""External baselines in the same harness as every other configuration (section 17): same sequences, same image
preprocessing, same GPU, same autocast dtype, same timing (images on the GPU -> predictions, synchronized), same
metrics. Points always come from depth + predicted camera (no point head), as for B1.

  ext:flashvggt         FlashVGGT with its fine-tuned weights (Ref-flash: r=3 K/V descriptors, layers 9-18 cross-frame)
  ext:flashvggt-k100    official code default (r=3, keyframe_every=100); -r4k100: the paper's evaluation setting (r=4)
                        suffix -spqs: + exact camera/register queries (our component plugged into FlashVGGT)
  ext:fastvggt[-r<pct>] FastVGGT (ICLR'26, training-free token merging), official code, same VGGT-1B weights as B1;
                        merge ratio pct/100 (default 0.9 as in the paper), merging from block 0
  ext:pi3               pi3 (permutation-equivariant VGGT successor, retrained): the accuracy reference
  ext:pi3x              Pi3X (the authors' improved release, recommended in their README)
                        suffix -lm: same outputs, low memory (no unused multimodal branch, per-frame heads
                        on 8-frame chunks): N=100 fits a T4
  ext:pi3@<tfvggt cfg>  pi3 with our training-free global attention (this work, section 18): every global layer of the
                        pi3 decoder runs the tfvggt grid attention of the VGGT layer at the same relative depth
                        (configure() on a stand-in 24-layer aggregator), keyframes = frame 0 + uniform extras

FastVGGT and pi3 run their authors' code from BASELINES_ROOT (cloned from GitHub)."""
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent  # Kaggle payload: ./baselines next to this file; locally: <project>/baselines
BASE = Path(os.environ.get("BASELINES_ROOT") or next(
    (p for p in (_HERE / "baselines", _HERE.parents[1] / "baselines") if p.is_dir()), _HERE / "baselines"))
_CACHE = {}


def _dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def build(name):
    name = name.partition("@")[0]  # ext:pi3@<cfg>: one pi3 model, the attention config is set per forward
    if name.startswith(("da3", "pi3-", "pi3x-")):  # ext:da3l-sb, ext:pi3-r75 etc.: options are per forward, one model
        name = name.split("-")[0]
    if name.startswith("flashvggt"):  # -r<pct> is an input option, not a FlashVGGT config
        name = "-".join(o for o in name.split("-") if not re.fullmatch(r"r\d+", o))
    if name in _CACHE:
        return _CACHE[name]
    for k in list(_CACHE):  # one external model on the GPU at a time
        del _CACHE[k]
    import gc
    gc.collect()  # hub-mixin models sit in reference cycles: free them before loading the next one
    torch.cuda.empty_cache()
    if name.startswith("flashvggt"):  # flashvggt[-k100|-r4k100][-spqs] -> tfvggt config Ref-flash[...]
        from tfvggt.configs import CONFIGS
        from tfvggt.core import build_model, configure
        m = build_model("flash")
        configure(m, **CONFIGS["Ref-flash" + name[len("flashvggt"):]][1])
    elif name.startswith("fastvggt"):
        sys.path.insert(0, str(BASE / "FastVGGT"))
        from vggt.models.vggt import VGGT
        from tfvggt.paths import checkpoint
        ratio = int(name.split("-r")[1]) / 100 if "-r" in name else 0.9
        m = VGGT(merging=0, merge_ratio=ratio, enable_point=False, enable_track=False)
        sd = torch.load(str(checkpoint("vggt")), map_location="cpu", mmap=True, weights_only=False)
        for key in ("state_dict", "model"):
            if isinstance(sd, dict) and isinstance(sd.get(key), dict):
                sd = sd[key]
        missing, _ = m.load_state_dict(sd, strict=False)
        assert not missing, f"missing keys: {missing[:5]}"
        m.aggregator.to(_dtype())  # as B1: aggregator in half precision, heads under autocast
        m.eval().cuda()
        m.amp_dtype = _dtype()
    elif name in ("pi3", "pi3x"):  # weights: model.safetensors from HuggingFace (no pickle)
        sys.path.insert(0, str(BASE / "Pi3"))
        if name == "pi3":
            from pi3.models.pi3 import Pi3 as Net
        else:
            from pi3.models.pi3x import Pi3X as Net
        m = Net.from_pretrained("yyfz233/" + ("Pi3" if name == "pi3" else "Pi3X")).eval().cuda()
        # pi3's bf16 path forces the FlashAttention SDPA backend (absent from Windows torch builds and from T4/sm75);
        # its fp16 path (MATH / mem-efficient SDPA) is what the authors use on pre-Ampere GPUs -> fp16 everywhere
        m.amp_dtype = torch.float16
        if os.environ.get("PI3_FP32_WEIGHTS") != "1":  # as B1's aggregator: half-precision trunk weights (-2 GB);
            for cname, child in m.named_children():    # the *_head modules stay fp32 (the authors run them with
                if not cname.endswith("_head"):         # autocast disabled)
                    child.half()
        if name == "pi3":
            _pi3_patch(m)
            _pi3_rope_float(m)
        else:  # section 31 '-lm': exact low-memory Pi3X heads (_pi3x_head_lm); plain ext:pi3x keeps the authors'
            m._head_chunk = 64  # forward_head (64 = their conv-head chunk); the chunk is set per forward
            orig_head = m.forward_head
            m.forward_head = lambda *a: orig_head(*a) if m._head_chunk >= 64 else _pi3x_head_lm(m, *a)
    elif name.split("-")[0] in ("da3l", "da3g", "da3b"):  # Depth Anything 3 (2511.10647), refreshed -1.1 weights
        sys.path.insert(0, str(BASE / "Depth-Anything-3" / "src"))
        os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        size = {"da3l": "large", "da3g": "giant", "da3b": "base"}[name.split("-")[0]]
        cfg = load_config(MODEL_REGISTRY["da3-" + size])
        for k in ("gs_head", "gs_adapter"):  # 3DGS branch (giant): not used for depth / pose, needs extra packages
            cfg.pop(k, None)
        m = create_object(cfg)
        repo = f"depth-anything/DA3-{size.upper()}" + ("" if size == "base" else "-1.1")
        sd = load_file(hf_hub_download(repo, "model.safetensors"))  # safetensors only (no pickle)
        sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
        sd = {k: v for k, v in sd.items() if not k.startswith(("gs_head.", "gs_adapter."))}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        # the checkpoint has no LayerNorm weights for aux (ray) levels 1-3: default init, as the authors' strict=False load
        missing = [k for k in missing if not re.fullmatch(r"head\.scratch\.output_conv2_aux\.[1-3]\.2\.(weight|bias)", k)]
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        m.eval().cuda()
        m.backbone.half()  # as pi3: half-precision trunk, heads in fp32 with autocast disabled (the authors' code)
        m.amp_dtype = torch.float16
        _da3_patch(m)
        _da3_rope_float(m)
    else:
        raise ValueError(name)
    _CACHE[name] = m
    return m


_IMNET = (torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))


def _da3_rope_float(m):
    """DA3's RoPE (VGGT-style) looks the angles up in an integer table; pooled satellite tokens sit at fractional
    window centres. Float positions: angles computed directly; integer positions: the original lookup."""
    import types
    rope = m.backbone.pretrained.rope
    if rope is None or getattr(rope, "_float_ok", False):
        return
    orig = rope.forward

    def fwd(self, tokens, positions):
        if not positions.is_floating_point():
            return orig(tokens, positions)
        d = tokens.size(-1) // 2
        inv = 1.0 / (self.base_frequency ** (torch.arange(0, d, 2, device=tokens.device).float() / d))

        def one(t, p):  # t [B, h, N, d], p [B, N]
            ang = p.float()[..., None] * inv
            ang = torch.cat((ang, ang), -1)[:, None]
            return (t * ang.cos().to(t.dtype)) + (self._rotate_features(t) * ang.sin().to(t.dtype))
        v, h = tokens.chunk(2, dim=-1)
        return torch.cat((one(v, positions[..., 0]), one(h, positions[..., 1])), dim=-1)
    rope.forward = types.MethodType(fwd, rope)
    rope._float_ok = True


def _cam_query(blk, xf, pos, keys=None, kpos=None):
    """One DA3 block for the special (camera) token only: query = token 0 of xf [B, 1+P, C], keys / values = all tokens
    of xf (or of `keys`). Returns the token's block output [B, 1, C]."""
    import torch.nn.functional as F
    a = blk.attn
    kx = xf if keys is None else keys
    kp = pos if keys is None else kpos
    B, N, C = kx.shape
    Hh = a.num_heads
    D = C // Hh
    w, b = a.qkv.weight, a.qkv.bias
    q = F.linear(blk.norm1(xf[:, :1]), w[:C], None if b is None else b[:C]).reshape(B, 1, Hh, D).transpose(1, 2)
    kv = F.linear(blk.norm1(kx), w[C:], None if b is None else b[C:]).reshape(B, N, 2, Hh, D).permute(2, 0, 3, 1, 4)
    k, v = kv[0], kv[1]
    q, k = a.q_norm(q), a.k_norm(k)
    if a.rope is not None and pos is not None:
        q, k = a.rope(q, pos[:, :1]), a.rope(k, kp)
    o = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype)).transpose(1, 2).reshape(B, 1, C)
    x0 = xf[:, :1] + blk.ls1(a.proj(o))
    return x0 + blk.ls2(blk.mlp(blk.norm2(x0)))


def _phase_pick_ops(pH0, pW0, py, px, dev):
    """As _phase_pool_ops, but the coarse token of a window is one of its real tokens (the first patch of the window)
    instead of the mean: in-distribution token statistics, integer positions. up = the window's kept token."""
    yy, xx = torch.meshgrid(torch.arange(pH0, device=dev), torch.arange(pW0, device=dev), indexing="ij")
    nW = (pW0 - 1 + px) // 2 + 1
    asg = (((yy + py) // 2) * nW + (xx + px) // 2).flatten()
    n = int(asg.max()) + 1
    first = torch.full((n,), asg.numel(), device=dev, dtype=torch.long).scatter_reduce(
        0, asg, torch.arange(asg.numel(), device=dev), reduce="amin")
    cen = torch.stack([yy.flatten()[first], xx.flatten()[first]], -1)
    return (lambda t: t[:, first]), (lambda t: t[:, asg]), cen


def _phase_pool_ops(pH0, pW0, py, px, dev):
    """2x2 windows shifted by (py, px) patches: window of patch (y, x) = ((y+py)//2, (x+px)//2) (border windows hold
    1-2 patches). Returns pool [Sg, P, C] -> [Sg, n, C], up (gather), window centres [n, 2] (patch units)."""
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


def _da3_band(m, images, k_anchor, b0, b1, kv, opts=""):
    """CoFi on DA3 (ext:da3l@A<k>-cb<b0>-<b1>[-po][@<tfvggt cfg>]). Anchors = frame 0 + S//k - 1 frames spread evenly,
    full resolution everywhere. Satellites run 2x2-pooled patch tokens in ViT blocks b0 <= i < b1 (local blocks on the
    coarse grid with window-centre RoPE; global blocks joint with the anchors' full tokens), then go back to full
    resolution with detail transfer: x = d + up(coarse - pool(d)), d = the satellite's full-res tokens entering block b0.
    A DPT tap layer inside the band gets the same detail-transferred tokens. Global blocks after the band use the tfvggt
    config kv with the anchors as whole keyframes. Heads unchanged (all frames, full resolution)."""
    from tfvggt.core import uniform_extra
    vit = m.backbone.pretrained
    S, _, H, W = images.shape
    dev = images.device
    pH0, pW0 = H // 14, W // 14
    x = (images[None] - _IMNET[0].to(images)) / _IMNET[1].to(images)
    tok = vit.prepare_tokens_with_masks(x)[0]  # [S, 1+P, C]
    pos, pos_nd = vit._prepare_rope(1, S, H, W, dev)
    pos, pos_nd = (None, None) if pos is None else (pos[0], pos_nd[0])
    C = tok.shape[-1]
    amask = torch.zeros(S, dtype=torch.bool, device=dev)
    amask[[0] + uniform_extra(S, max(0, S // k_anchor - 1), {0})] = True
    sat_idx = (~amask).nonzero().squeeze(1)
    parts = [(amask.nonzero().squeeze(1), None)]
    phases = ((0, 0), (1, 1), (0, 1), (1, 0)) if "po" in opts.split("-") else ((0, 0),)
    for ph, phase in enumerate(phases):
        parts.append((sat_idx[ph::len(phases)], phase))
    groups = []
    for idx, phase in parts:
        if len(idx) == 0:
            continue
        g = dict(idx=idx, sat=phase is not None, mode="full", tok=tok[idx])
        if phase is not None:
            pick = "pick" in opts.split("-")  # -pick: keep one real token per window instead of the mean
            pf, uf, cen = (_phase_pick_ops if pick else _phase_pool_ops)(pH0, pW0, *phase, dev)
            if "id" in opts.split("-"):  # debug: identity "pooling" (must reproduce the dense model)
                yy, xx = torch.meshgrid(torch.arange(pH0, device=dev), torch.arange(pW0, device=dev), indexing="ij")
                pf, uf, cen = (lambda t: t), (lambda t: t), torch.stack([yy.flatten(), xx.flatten()], -1)
            g.update(pool=pf, up=uf, pos_pool=torch.cat([torch.zeros(len(idx), 1, 2, device=dev, dtype=cen.dtype),
                                                         cen[None].expand(len(idx), -1, -1) + 1], 1))
            g["pos_nd_pool"] = torch.cat([torch.zeros(len(idx), 1, 2, dtype=torch.long, device=dev),
                                          torch.ones(len(idx), cen.shape[0], 2, dtype=torch.long, device=dev)], 1)
        groups.append(g)
    del tok
    n_anchor = len(groups[0]["idx"])
    kf_cat = torch.arange(n_anchor, device=dev)
    cfgs = _pi3_global_cfgs(kv, m._da3_nglobal)[0] if kv else None
    ctq = "ctq" in opts.split("-")
    _tick("_start")

    def full_tokens(g, t):  # satellite's current tokens at full resolution (detail transfer when pooled)
        if g["mode"] == "full":
            return t
        d = g["d"].to(t.dtype)
        return torch.cat([t[:, :1], d[:, 1:] + g["up"](t[:, 1:] - g["pool"](d[:, 1:]))], 1)

    def set_mode(g, want):
        if g["mode"] == want:
            return
        if want == "pool":
            g["d"] = g["tok"]
            g["tok"] = torch.cat([g["tok"][:, :1], g["pool"](g["tok"][:, 1:])], 1)
            g["local"] = None if g.get("local") is None else torch.cat([g["local"][:, :1], g["pool"](g["local"][:, 1:])], 1)
        else:
            g["tok"] = full_tokens(g, g["tok"])
            if g.get("local") is not None:  # the local stream of a tap layer: same transfer
                g["local"] = full_tokens(g, g["local"])
            g["d"] = None
        g["mode"] = want

    outs = []
    for i, blk in enumerate(vit.blocks):
        for g in groups:
            if g["sat"]:
                set_mode(g, "pool" if b0 <= i < b1 else "full")
        use_rope = not (i < vit.rope_start or vit.rope is None)
        if vit.alt_start != -1 and i == vit.alt_start:
            for g in groups:
                ct = vit.camera_token[0, (g["idx"] != 0).long()]  # ref token for frame 0, src token otherwise
                g["tok"] = torch.cat([ct[:, None].to(g["tok"].dtype), g["tok"][:, 1:]], 1)
        stage = "coarse" if any(g["mode"] == "pool" for g in groups) else "fine"
        if vit.alt_start != -1 and i >= vit.alt_start and i % 2 == 1:
            xg = torch.cat([g["tok"].reshape(1, -1, C) for g in groups], 1)
            pg = None
            if use_rope:
                pg = torch.cat([(pos_nd[g["idx"]] if g["mode"] == "full" else g["pos_nd_pool"]).reshape(1, -1, 2)
                                for g in groups], 1)
            if stage == "fine" and cfgs is not None:
                _PI3_CTX.update(cfgs=cfgs, pH=pH0, pW=pW0, kf=kf_cat)
            try:
                xg = blk(xg, pos=pg)
            finally:
                _PI3_CTX.clear()
            off = 0
            for g in groups:
                n = g["tok"].shape[0] * g["tok"].shape[1]
                g["tok"] = xg[:, off:off + n].reshape(g["tok"].shape)
                off += n
            _tick(f"global_{stage}")
        else:
            for g in groups:
                p = None
                if use_rope:
                    p = pos[g["idx"]] if g["mode"] == "full" else g["pos_pool"]
                xin = g["tok"]
                g["tok"] = blk(xin, pos=p)
                if ctq and g["mode"] == "pool":  # -ctq: camera token attends to the frame's full-res tokens
                    g["tok"][:, :1] = _cam_query(blk, full_tokens(g, xin), pos[g["idx"]] if use_rope else None)
                g["local"] = g["tok"]
            _tick(f"local_{stage}")
        if i in vit_out_layers(m):
            o = torch.empty(S, 1 + pH0 * pW0, 2 * C, dtype=groups[0]["tok"].dtype, device=dev)
            for g in groups:
                lx, xx = full_tokens(g, g["local"]), full_tokens(g, g["tok"])
                o[g["idx"]] = torch.cat([lx, xx], -1) if vit.cat_token else xx
            outs.append(o)
    del groups
    feats = []
    for o in outs:  # as DinoVisionTransformer.get_intermediate_layers (B = 1)
        cam = o[:, 0]
        o = torch.cat([o[..., :C], vit.norm(o[..., C:])], -1) if o.shape[-1] == 2 * C else vit.norm(o)
        feats.append((o[None, :, 1:].float(), cam[None].float()))
    del outs
    with torch.autocast(device_type="cuda", enabled=False):  # -ray: pose from the ray branch; -na / -h16: _da3_heads
        out = _da3_heads(m, feats, H, W, tuple(opts.split("-")), "ray" in opts.split("-"))
    _tick("heads")
    return out


def _da3_mr(m, images, k_anchor, sat_pct, hopts=()):
    """Mixed-resolution DA3 (ext:da3g[-r75]@A<k>-mr<pct>): anchors (frame 0 + S//k - 1 uniform frames) at the input
    resolution, the other frames tokenised from images at pct% of it (in-distribution DINO features at their own
    resolution). Local blocks run per group on its own grid; global blocks see every token (DA3's global attention has
    no positional term). Heads per group; the satellites' depth / confidence are upsampled bilinearly and their
    intrinsics rescaled. Returns DepthAnything3Net-like outputs at the input resolution."""
    import torch.nn.functional as F
    from addict import Dict
    from tfvggt.core import uniform_extra
    vit = m.backbone.pretrained
    S, _, H, W = images.shape
    dev = images.device
    h1, w1 = max(14, round(H * sat_pct / 1400) * 14), max(14, round(W * sat_pct / 1400) * 14)
    amask = torch.zeros(S, dtype=torch.bool, device=dev)
    amask[[0] + uniform_extra(S, max(0, S // k_anchor - 1), {0})] = True
    norm = (lambda t: (t[None] - _IMNET[0].to(t)) / _IMNET[1].to(t))
    groups = []
    for idx, (hh, ww) in ((amask.nonzero().squeeze(1), (H, W)), ((~amask).nonzero().squeeze(1), (h1, w1))):
        if len(idx) == 0:
            continue
        img = images[idx] if (hh, ww) == (H, W) else F.interpolate(images[idx], size=(hh, ww), mode="bilinear",
                                                                   align_corners=False, antialias=True)
        tok = vit.prepare_tokens_with_masks(norm(img))[0]
        pos, pos_nd = vit._prepare_rope(1, len(idx), hh, ww, dev)
        groups.append(dict(idx=idx, hw=(hh, ww), tok=tok, local=tok,
                           pos=None if pos is None else pos[0], pos_nd=None if pos_nd is None else pos_nd[0], outs=[]))
    C = groups[0]["tok"].shape[-1]
    _tick("_start")
    for i, blk in enumerate(vit.blocks):
        use_rope = not (i < vit.rope_start or vit.rope is None)
        if vit.alt_start != -1 and i == vit.alt_start:
            for g in groups:
                ct = vit.camera_token[0, (g["idx"] != 0).long()]
                g["tok"] = torch.cat([ct[:, None].to(g["tok"].dtype), g["tok"][:, 1:]], 1)
        if vit.alt_start != -1 and i >= vit.alt_start and i % 2 == 1:
            xg = torch.cat([g["tok"].reshape(1, -1, C) for g in groups], 1)
            pg = torch.cat([g["pos_nd"].reshape(1, -1, 2) for g in groups], 1) if use_rope else None
            xg = blk(xg, pos=pg)
            off = 0
            for g in groups:
                n = g["tok"].shape[0] * g["tok"].shape[1]
                g["tok"] = xg[:, off:off + n].reshape(g["tok"].shape)
                off += n
        else:
            for g in groups:
                g["tok"] = blk(g["tok"], pos=g["pos"] if use_rope else None)
                g["local"] = g["tok"]
        if i in m.backbone.out_layers:
            for g in groups:
                g["outs"].append(torch.cat([g["local"], g["tok"]], -1) if vit.cat_token else g["tok"])
    _tick("backbone")
    depth = torch.empty(S, H, W, device=dev)
    dconf = torch.empty(S, H, W, device=dev)
    extr = torch.empty(S, 3, 4, device=dev)
    intr = torch.empty(S, 3, 3, device=dev)
    for g in groups:
        feats = []
        for o in g["outs"]:
            cam = o[:, 0]
            o = torch.cat([o[..., :C], vit.norm(o[..., C:]).to(o.dtype)], -1) if o.shape[-1] == 2 * C else vit.norm(o)
            feats.append((o[None, :, 1:] if "h16" in hopts else o[None, :, 1:].float(), cam[None].float()))
        g["outs"] = None
        hh, ww = g["hw"]
        with torch.autocast(device_type="cuda", enabled=False):
            out = _da3_heads(m, feats, hh, ww, hopts)
        d, c = out.depth[0].float(), out.depth_conf[0].float()
        K = out.intrinsics[0].float().clone()
        if (hh, ww) != (H, W):
            d = F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            c = F.interpolate(c[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            K[:, 0] *= W / ww
            K[:, 1] *= H / hh
        depth[g["idx"]], dconf[g["idx"]] = d, c
        extr[g["idx"]], intr[g["idx"]] = out.extrinsics[0][:, :3].float(), K
    _tick("heads")
    return Dict(depth=depth[None], depth_conf=dconf[None], extrinsics=extr[None], intrinsics=intr[None])


def vit_out_layers(m):
    return m.backbone.out_layers


def _dualdpt_main(head, feats, H, W, chunk_size=8, ray=False, main=True):
    """DualDPT.forward without the auxiliary (ray) branch: identical depth / depth_conf (the ray outputs are computed
    and then deleted by DepthAnything3Net when the pose comes from the camera decoder).
    ray=True (section 26): also the ray map / ray_conf, the aux branch in fp32 whatever the caller's autocast (under fp16
    its conf overflows to inf), and only its last pyramid level: DualDPT runs output_conv1_aux on all 4 levels but
    returns the last one only, so the result is the same. main=False (with ray): the ray outputs only."""
    assert main or ray
    from addict import Dict
    from depth_anything_3.model.utils.head_utils import custom_interpolate
    B, S, N, C = feats[0][0].shape
    fs = [f[0].reshape(B * S, N, C) for f in feats]
    ph, pw = H // head.patch_size, W // head.patch_size
    outs = []
    for s0 in range(0, B * S, chunk_size):
        rf = []
        for stage_idx, take_idx in enumerate(head.intermediate_layer_idx):
            x = head.norm(fs[take_idx][s0:s0 + chunk_size])
            x = x.permute(0, 2, 1).reshape(x.shape[0], C, ph, pw)
            x = head.projects[stage_idx](x)
            if head.pos_embed:
                x = head._add_pos_embed(x, W, H)
            rf.append(head.resize_layers[stage_idx](x))
        sc = head.scratch
        l1, l2, l3, l4 = sc.layer1_rn(rf[0]), sc.layer2_rn(rf[1]), sc.layer3_rn(rf[2]), sc.layer4_rn(rf[3])
        o = []
        if main:
            out = sc.refinenet4(l4, size=l3.shape[2:])
            out = sc.refinenet3(out, l3, size=l2.shape[2:])
            out = sc.refinenet2(out, l2, size=l1.shape[2:])
            out = sc.output_conv1(sc.refinenet1(out, l1))
            out = custom_interpolate(out, (int(ph * head.patch_size / head.down_ratio),
                                           int(pw * head.patch_size / head.down_ratio)), mode="bilinear",
                                     align_corners=True)
            if head.pos_embed:
                out = head._add_pos_embed(out, W, H)
            fmap = sc.output_conv2(out).permute(0, 2, 3, 1)
            o = [head._apply_activation_single(fmap[..., :-1], head.activation).squeeze(-1),
                 head._apply_activation_single(fmap[..., -1], head.conf_activation)]
        if ray:
            with torch.autocast(device_type="cuda", enabled=False):
                a = sc.refinenet4_aux(l4.float(), size=l3.shape[2:])
                a = sc.refinenet3_aux(a, l3.float(), size=l2.shape[2:])
                a = sc.refinenet2_aux(a, l2.float(), size=l1.shape[2:])
                a = sc.output_conv1_aux[-1](sc.refinenet1_aux(a, l1.float()))
                if head.pos_embed:
                    a = head._add_pos_embed(a, W, H)
                fa = sc.output_conv2_aux[-1](a).permute(0, 2, 3, 1)
                o += [fa[..., :-1], head._apply_activation_single(fa[..., -1], head.conf_activation)]
        outs.append(o)
    names = ([head.head_main, f"{head.head_main}_conf"] if main else []) + (
        [head.head_aux, f"{head.head_aux}_conf"] if ray else [])
    return Dict({n: torch.cat([o[i] for o in outs]).reshape(B, S, *outs[0][i].shape[1:]) for i, n in enumerate(names)})


def _da3_heads(m, feats, H, W, opts, ray=False):
    """Depth head + pose. opts: 'na' = no aux (ray) branch when the pose comes from the camera decoder (exact);
    'h16' = depth head under fp16 autocast (the authors run it in fp32)."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled="h16" in opts):
        if ray and any(re.fullmatch(r"rayp\d+", o) for o in opts):  # section 26 fast ray pose: fp32 aux, last level
            out = _dualdpt_main(m.head, feats, H, W, ray=True)
        elif "na" in opts and not ray:
            out = _dualdpt_main(m.head, feats, H, W)
        else:
            out = m._process_depth_head(feats, H, W)
    out = type(out)({k: v.float() for k, v in out.items()})
    with torch.autocast(device_type="cuda", enabled=False):
        rp = [int(o[4:]) for o in opts if re.fullmatch(r"rayp\d+", o)]
        if ray and rp and rp[0] > 1:
            _pool_ray(out, rp[0])
        out = m._process_ray_pose_estimation(out, H, W) if ray else m._process_camera_estimation(feats, H, W, out)
    return out


def _pool_ray(out, s):
    """section 26 '-rayp<s>': confidence-weighted s x s average pooling of the ray map before DA3's ray -> camera solve
    (RANSAC homography on every ray map cell). The pooled grid spans the same image, so the solver's normalized cell
    centres stay exact when s divides the map; the conf-weighted mean of the ray origins (the camera centre) is unchanged."""
    import torch.nn.functional as F
    r, c = out.ray, out.ray_conf
    *lead, h, w, C = r.shape
    assert h % s == 0 and w % s == 0, f"-rayp{s}: ray map {h}x{w} not divisible"
    x = r.reshape(-1, h, w, C).permute(0, 3, 1, 2)
    cw = c.reshape(-1, 1, h, w)
    cp = F.avg_pool2d(cw, s)
    x = F.avg_pool2d(x * cw, s) / cp.clamp_min(1e-12)
    out.ray = x.permute(0, 2, 3, 1).reshape(*lead, h // s, w // s, C)
    out.ray_conf = cp.reshape(*c.shape[:-2], h // s, w // s) if c.shape[-2:] == (h, w) else         cp.reshape(*lead, h // s, w // s, *c.shape[len(lead) + 2:])


def _da3_forward(m, images, strategy="first", ray=False, hopts=()):
    """DepthAnything3Net.forward without the GS / sky branches: backbone under autocast, depth (DualDPT, incl. its
    ray branch as in the authors' default path) and camera decoder in fp32. ref view strategy 'first' = the
    authors' benchmark setting (EVAL_REF_VIEW_STRATEGY); '-sb' = their API default 'saddle_balanced'."""
    x = (images[None] - _IMNET[0].to(images)) / _IMNET[1].to(images)
    H, W = x.shape[-2:]
    if "h16" in hopts:  # fp16 head: tap features kept in fp16, normalised one layer at a time (memory, N=200 on T4)
        vit = m.backbone.pretrained
        outs, _ = vit._get_intermediate_layers_not_chunked(x, m.backbone.out_layers, export_feat_layers=[],
                                                           cam_token=None, ref_view_strategy=strategy)
        C = vit.embed_dim
        feats = []
        while outs:
            cam, o = outs.pop(0)
            o = torch.cat([o[..., :C], vit.norm(o[..., C:]).to(o.dtype)], -1) if o.shape[-1] == 2 * C                 else vit.norm(o).to(o.dtype)
            feats.append((o[..., 1:, :], cam.float()))
            del o
    else:
        feats, _ = m.backbone(x, cam_token=None, export_feat_layers=[], ref_view_strategy=strategy)
        feats = [(f.float(), c.float()) for f, c in feats]
    _tick("backbone")
    with torch.autocast(device_type="cuda", enabled=False):
        out = _da3_heads(m, feats, H, W, hopts, ray)
    _tick("heads")
    return out


def _da3_forward_mref(m, images, refs, hopts=(), tau=3.0, ray=False, vote=False, wvote=False, gate=None, med=None,
                      aux=None, ngate=None, ta=False):
    """section 26 '-mref<r1>.<r2>...': multi-reference consensus (mref.py). Reference-independent blocks once, the rest
    once per reference; depth (and intrinsics) from the first reference's pass, poses = consensus of the per-reference
    camera-decoder trajectories. The members' poses are kept in out.mref for offline analysis.
    ray (26.3, '-rayp<s>-mref...'): every reference also gives its ray-head trajectory (aux branch only, pooled s x s,
    DA3's ray solve); members = [cam_0, ray_0, cam_1, ray_1, ...]; depth / intrinsics from the first reference's
    ray-mode heads (DA3 use_ray_pose); output aligned to ray_0. Each reference's heads run right after its pass and
    its features are freed before the next one (same peak memory as one reference).
    vote (26.5, '-vr', needs ray): every member votes, only the ray members (odd indices) can be the medoid / be fused.
    wvote (27, '-wv', needs ray): each reference's two members vote with weight 1 / (1 + their disagreement).
    tau: '-tau<d>' (degrees, default 3).
    gate (28.4, '-gate<d>', needs ray): after the first reference's pass, stop when its two trajectories disagree by
    <= gate deg and output its ray trajectory (list the middle reference first: `-mrefmid.0.25.75.100-...-gate1`).
    med (29, '-med' / '-medall'): per-frame median fusion of the candidates / of every member (mref.median_fuse).
    aux (29, '-aux<pct>.<r1>.<r2>...'): extra references run at pct% input resolution (own reference-independent
    prefix at that size); their camera-decoder / ray-head trajectories join the members (same frames). Depth and
    intrinsics still come from the first full-resolution reference.
    ngate (29.4, '-gaten<g>', needs ray; combines with -aux): scale-free early exit after the first reference: when
    mref.scale_free_dis(cam_0, ray_0) <= g, output ray_0 and skip every other reference (aux ones included).
    ta (30, '-ta', needs -med/-medall): translation-aware disagreement mref.auc_dis for the medoid and the votes, and
    median weights divided by 1 + D[medoid, member] (mref.consensus dis="auc", soft=1)."""
    import mref
    from addict import Dict
    from depth_anything_3.model.utils.transform import pose_encoding_to_extri_intri
    from depth_anything_3.utils.geometry import affine_inverse
    x = (images[None] - _IMNET[0].to(images)) / _IMNET[1].to(images)
    H, W = x.shape[-2:]
    vit = m.backbone.pretrained
    C = vit.embed_dim
    rp = [int(o[4:]) for o in hopts if re.fullmatch(r"rayp\d+", o)]
    assert not ray or rp, "-mref with ray pose needs -rayp<s>"
    assert ray or not (vote or wvote or gate is not None), "-vr / -wv / -gate need ray members (-rayp<s>)"
    assert not (aux and gate is not None), "-aux and -gate do not combine"
    assert ray or ngate is None, "-gaten needs ray members (-rayp<s>)"
    assert med or not ta, "-ta needs -med / -medall"
    exited = False

    def norm(oj):
        feats = []
        while oj:
            cam, o = oj.pop(0)
            o = (torch.cat([o[..., :C], vit.norm(o[..., C:]).to(o.dtype)], -1) if o.shape[-1] == 2 * C
                 else vit.norm(o).to(o.dtype))
            feats.append((o[..., 1:, :] if "h16" in hopts else o[..., 1:, :].float(), cam.float()))
            del o
        return feats

    def c2w_of(w2c):  # [1, S, 3, 4] tensor -> c2w [S, 4, 4]
        T = np.tile(np.eye(4), (w2c.shape[1], 1, 1))
        T[:, :3] = w2c[0, :, :3].double().cpu().numpy()
        return np.linalg.inv(T)

    out, c2ws, idx = None, [], []
    for j, _, idx, oj in mref.multiref_iter(vit, x, m.backbone.out_layers, refs, full=ray):
        with torch.autocast(device_type="cuda", enabled=False):
            c2w, _ = pose_encoding_to_extri_intri(m.cam_dec(oj[-1][0].float()), (H, W))
            T = np.tile(np.eye(4), (c2w.shape[1], 1, 1))
            T[:, :3] = c2w[0, :, :3].double().cpu().numpy()
            c2ws.append(T)
        if j == 0 or ray:
            feats = norm(oj)
            if j == 0:
                with torch.autocast(device_type="cuda", enabled=False):
                    out = _da3_heads(m, feats, H, W, hopts, ray)
                if ray:
                    c2ws.append(c2w_of(out.extrinsics))
            else:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled="h16" in hopts):
                    o = _dualdpt_main(m.head, feats, H, W, ray=True, main=False)
                with torch.autocast(device_type="cuda", enabled=False):
                    o = Dict({kk: v.float() for kk, v in o.items()})
                    if rp[0] > 1:
                        _pool_ray(o, rp[0])
                    o = m._process_ray_pose_estimation(o, H, W)
                c2ws.append(c2w_of(o.extrinsics))
                del o
            del feats
        del oj
        if gate is not None and j == 0 and mref.rel_dis(c2ws[0], c2ws[1]) <= gate:
            break  # consistent first reference: the consensus of [cam_0, ray_0] with -vr is ray_0
        if ngate is not None and j == 0 and mref.scale_free_dis(c2ws[0], c2ws[1]) <= ngate:
            exited = True
            break
    if exited:  # 29.4: output ray_0 exactly (no fusion of the two members)
        vote, med = True, None
    if aux and not exited:  # 29: auxiliary references at a lower input resolution
        import torch.nn.functional as F
        pct, arefs = aux
        ha, wa = max(14, round(H * pct / 1400) * 14), max(14, round(W * pct / 1400) * 14)
        xa = F.interpolate(images, size=(ha, wa), mode="bilinear", align_corners=False, antialias=True)
        xa = (xa[None] - _IMNET[0].to(xa)) / _IMNET[1].to(xa)
        for j, _, aidx, oj in mref.multiref_iter(vit, xa, m.backbone.out_layers, arefs, full=ray):
            with torch.autocast(device_type="cuda", enabled=False):
                c2w, _ = pose_encoding_to_extri_intri(m.cam_dec(oj[-1][0].float()), (ha, wa))
                T = np.tile(np.eye(4), (c2w.shape[1], 1, 1))
                T[:, :3] = c2w[0, :, :3].double().cpu().numpy()
                c2ws.append(T)
            if ray:
                feats = norm(oj)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled="h16" in hopts):
                    o = _dualdpt_main(m.head, feats, ha, wa, ray=True, main=False)
                with torch.autocast(device_type="cuda", enabled=False):
                    o = Dict({kk: v.float() for kk, v in o.items()})
                    if rp[0] > 1:
                        _pool_ray(o, rp[0])
                    o = m._process_ray_pose_estimation(o, ha, wa)
                c2ws.append(c2w_of(o.extrinsics))
                del o, feats
            del oj
        idx = list(idx) + [f"{k}@r{pct}" for k in aidx]
    _tick("mref")
    fused, info = mref.consensus(c2ws, tau, cand=range(1, len(c2ws), 2) if vote else None,
                                 pairs=[(i, i + 1) for i in range(0, len(c2ws), 2)] if wvote else None, med=med,
                                 dis="auc" if ta else "rot", soft=1.0 if ta else None)
    fused = mref.align(fused, c2ws[1 if ray else 0])  # into the first pass's frame / scale: its depth stays consistent
    w2c = affine_inverse(torch.tensor(fused, device=out.extrinsics.device, dtype=torch.float32))[None]
    out.extrinsics = w2c[..., :out.extrinsics.shape[-2], :]
    info.update(idx=idx, heads="cam,ray" if ray else "cam",
                gated=exited or (len(c2ws) < 2 * len(idx) if ray else False),
                w2c_all=[np.round(np.linalg.inv(c)[:, :3], 5).tolist() for c in c2ws])
    out.mref = info
    _tick("heads")
    return out


def _pi3x_head_lm(self, hidden, pos, B, N, H, W, patch_h, patch_w):
    """section 31 '-lm': Pi3X.forward_head (authors' code, Pi3 @a65e87e) with its per-frame parts on chunks of
    self._head_chunk frames. The point / camera / conf decoders attend within a frame (hidden is [B*N, hw, C]) and their
    heads are per frame (convs + per-sample GroupNorm; camera: pool + MLP + SVD per frame), so chunking them gives the
    same outputs; the metric decoder (cross-frame) runs once on all frames as in the original. At N=50 the original's
    fp32 full-resolution heads over all frames take 11 GB and N=100 does not fit a T4."""
    import torch.nn.functional as F
    from pi3.utils.geometry import homogenize_points
    hw, ps, ch = patch_h * patch_w + self.patch_start_idx, self.patch_start_idx, self._head_chunk
    pos_hw = pos.reshape(B, N * hw, -1)
    ret_metric = self.metric_decoder(self.metric_token.repeat(B, 1, 1), hidden.reshape(B, N * hw, -1),
                                     xpos=pos_hw[:, 0:1], ypos=pos_hw)
    xy, z, cams, conf = [], [], [], []
    for i in range(0, hidden.shape[0], ch):
        h, p = hidden[i:i + ch], pos[i:i + ch]
        rp, rc, rf = self.point_decoder(h, xpos=p), self.camera_decoder(h, xpos=p), self.conf_decoder(h, xpos=p)
        with torch.amp.autocast(device_type="cuda", enabled=False):
            a, b = self.point_head(rp[:, ps:].float(), patch_h=patch_h, patch_w=patch_w)
            xy.append(a)
            z.append(b)
            cams.append(self.camera_head(rc[:, ps:].float(), patch_h, patch_w))
            conf.append(self.conf_head(rf[:, ps:].float(), patch_h=patch_h, patch_w=patch_w)[0])
        del rp, rc, rf
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xy = torch.cat(xy).permute(0, 2, 3, 1).reshape(B, N, H, W, -1)
        z = torch.cat(z).permute(0, 2, 3, 1).reshape(B, N, H, W, -1)
        z = torch.exp(z.clamp(max=15.0))
        local_points = torch.cat([xy * z, z], dim=-1)
        rays = F.normalize(torch.cat([xy, torch.ones_like(z)], dim=-1), dim=-1)
        camera_poses = torch.cat(cams).reshape(B, N, 4, 4)
        metric = self.metric_head(ret_metric.float()).reshape(B).exp()
        conf = torch.cat(conf).permute(0, 2, 3, 1).reshape(B, N, H, W, -1)
        points = torch.einsum("bnij, bnhwj -> bnhwi", camera_poses,
                              homogenize_points(local_points))[..., :3] * metric.view(B, 1, 1, 1, 1)
        camera_poses[..., :3, 3] = camera_poses[..., :3, 3] * metric.view(B, 1, 1)
        local_points = local_points * metric.view(B, 1, 1, 1, 1)
    return dict(points=points, local_points=local_points, rays=rays, conf=conf, camera_poses=camera_poses,
                metric=metric)


def _eff_hw(name, H, W):
    """input size the model actually sees (option -r<pct>: pct% of H, W, multiples of 14)"""
    rs = [int(o[1:]) for o in name.partition("@")[0].split("-")[1:] if re.fullmatch(r"[re]\d+", o)]
    if not rs:
        return H, W
    return max(14, round(H * rs[0] / 1400) * 14), max(14, round(W * rs[0] / 1400) * 14)


@torch.no_grad()
def predict(name, images):
    """images [S, 3, H, W] in [0, 1] -> dict(w2c, depth, conf, points, time, peak_gb) like tfvggt.evaluation.predict."""
    name, _, tfc = name.partition("@")
    m = build(name)
    band = None
    if tfc:
        assert name.split("-")[0] == "pi3" or name.startswith("da3"), "a tfvggt config is only wired into pi3 / da3"
    # optional logit temperature (section 20): [<cfg>+]T<tau*100><m|a>; m = pi3's matching layers 11-15, a = all
    temp = None
    mt = re.fullmatch(r"(?:(.+)\+)?T(\d+)([ma])", tfc)
    if mt:
        tfc = mt.group(1) or ""
        layers = range(11, 16) if mt.group(3) == "m" else range(len(m.decoder) // 2)
        temp = {j: int(mt.group(2)) / 100 for j in layers}
    mbs = re.fullmatch(r"BS(\d+)(?:t(\d+))?", tfc)  # Block-Sparse (CVPR'26) re-implementation: BS<rho*100>[t<tau*100>]
    if mbs:
        tfc = ""
        _PI3_CTX["bs"] = dict(rho=int(mbs.group(1)) / 100, tau=int(mbs.group(2) or 97) / 100, kept=[], pH=0)
        if name.startswith("da3"):  # patches per frame (DA3's global positions carry no grid)
            _he, _we = _eff_hw(name, images.shape[-2], images.shape[-1])
            _PI3_CTX["bs"]["pH"] = (_he // 14) * (_we // 14)
    mo = re.fullmatch(r"O(\d+)([ma])", tfc)  # dense + own-frame bias log k: O<k><m|a> (section 20.3)
    if mo:
        tfc = ""
        layers = range(11, 16) if mo.group(2) == "m" else range(len(m.decoder) // 2)
        _PI3_CTX["ownb"] = {j: float(mo.group(1)) for j in layers}
        _PI3_CTX.update(pH=images.shape[-2] // 14, pW=images.shape[-1] // 14)
    # CoFi band options (section 21): -h<c|f|cf> camera / conf decoder of the satellites on 2x2-pooled tokens;
    # -po phase-offset satellite pooling (the 4 window phases spread over the satellites); -kf<k> whole keyframes of
    # the fine layers = frame 0 + S//k uniform frames instead of the anchors; -ju<tau*100> feature-guided detail transfer
    mb = re.fullmatch(r"A(\d+)-band(\d+)-24((?:-[a-z0-9]+)*)(?:@(.+))?", tfc)
    assert not (mb and temp), "temperature is not wired into the CoFi band path"
    if temp:
        _PI3_CTX["temp"] = temp
        _PI3_CTX.update(pH=images.shape[-2] // 14, pW=images.shape[-1] // 14)
    mc = re.fullmatch(r"A(\d+)-cb(\d+)-(\d+)((?:-[a-z0-9]+)*)(?:@(.+))?", tfc) if name.startswith("da3") else None
    mm = re.fullmatch(r"A(\d+)-mr(\d+)", tfc) if name.startswith("da3") else None
    if mm:  # mixed-resolution DA3: ext:da3g[-opts]@A<k>-mr<pct>
        band = ("mr", int(mm.group(1)), int(mm.group(2)))
    elif mc:  # CoFi on DA3: ext:da3l@A<k>-cb<b0>-<b1>[-po][@<tfvggt cfg>] (ViT blocks b0 <= i < b1 coarse)
        band = ("da3", int(mc.group(1)), int(mc.group(2)), int(mc.group(3)), mc.group(5), mc.group(4) or "")
    elif mb:  # CoFi on pi3: ext:pi3@A<k>-band<lo>-24[@<tfvggt cfg>]
        band = (int(mb.group(1)), int(mb.group(2)), mb.group(4), mb.group(3) or "")
    elif tfc:
        cfgs, kfset = _pi3_global_cfgs(tfc, len(m.decoder) // 2 if name.startswith("pi3") else m._da3_nglobal)
        S = images.shape[0]
        H, W = _eff_hw(name, images.shape[-2], images.shape[-1])
        _PI3_CTX.update(cfgs=cfgs, pH=H // 14, pW=W // 14,
                        kf=torch.tensor(_pi3_keyframes(S, kfset), dtype=torch.long, device="cuda"))
    try:
        out = _predict(name, m, images, band)
        if "bs" in _PI3_CTX and _PI3_CTX["bs"]["kept"]:
            out["sparsity"] = 1.0 - float(np.mean(_PI3_CTX["bs"]["kept"]))
        return out
    finally:
        _PI3_CTX.clear()


def _predict(name, m, images, band=None):
    mref_info = None
    from flashvggt.utils.geometry_cuda import unproject_depth_map_to_point_map
    from flashvggt.utils.pose_enc import pose_encoding_to_extri_intri
    if name.startswith("flashvggt"):
        from tfvggt.evaluation import predict as tf_predict
        h1, w1 = _eff_hw(name, *images.shape[-2:])
        if (h1, w1) == tuple(images.shape[-2:]):
            return tf_predict(m, images)
        import torch.nn.functional as F  # -r<pct>: input at pct% resolution, depth / conf / points back to full size
        H, W = images.shape[-2:]
        p = tf_predict(m, F.interpolate(images.cuda(), size=(h1, w1), mode="bilinear", align_corners=False,
                                        antialias=True))
        up = (lambda a: F.interpolate(torch.as_tensor(a).float()[:, None] if a.ndim == 3 else
                                      torch.as_tensor(a).float().permute(0, 3, 1, 2), size=(H, W), mode="bilinear",
                                      align_corners=False))
        p["depth"] = up(p["depth"])[:, 0].numpy()
        p["conf"] = up(p["conf"])[:, 0].numpy()
        p["points"] = up(p["points"]).permute(0, 2, 3, 1).numpy()
        return p
    if hasattr(m, "_head_chunk"):  # ext:pi3x-lm (section 31): same outputs, low memory
        lm = "lm" in name.split("-")[1:]
        m._head_chunk = int(os.environ.get("PI3X_LM_CHUNK", 8)) if lm else 64  # per-frame heads, 8 frames a chunk
        # no prior (depth / ray / pose) is ever given here: Pi3X's multimodal branch then only adds embeddings times
        # all-False masks and its decode builds an unused bool pose-interaction mask of (N*hw)^2 (10.7 GB at N=100)
        m.use_multimodal = not lm
    images = images.cuda()
    H, W = images.shape[-2:]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.amp.autocast("cuda", dtype=m.amp_dtype):
        if name.startswith("pi3"):
            rs = [int(o[1:]) for o in name.split("-")[1:] if re.fullmatch(r"[re]\d+", o)]
            dres = any(re.fullmatch(r"e\d+", o) for o in name.split("-")[1:])
            x_in = images
            if rs and not dres:  # -r<pct>: every frame at pct% input resolution, outputs back to full resolution
                import torch.nn.functional as F
                h1, w1 = _eff_hw(name, H, W)
                x_in = F.interpolate(images, size=(h1, w1), mode="bilinear", align_corners=False, antialias=True)
            ps = "ps" in name.split("-")[1:]  # -ps: phase-shifted patch grids, frame j shifted by phase j mod 4
            if ps:
                import torch.nn.functional as F
                half = 7  # half a patch, in pixels of the model input
                shifts = [((j % 4) in (1, 3)) * half for j in range(len(x_in))],                          [((j % 4) in (1, 2)) * half for j in range(len(x_in))]
                xs = x_in.clone()
                for j in range(len(x_in)):
                    dy, dx = shifts[0][j], shifts[1][j]
                    if dy or dx:  # content moves up-left by (dy, dx); the uncovered border repeats the edge
                        xs[j] = F.pad(x_in[j:j + 1], (0, dx, 0, dy), mode="replicate")[0, :, dy:, dx:]
                x_in = xs
            if dres:  # -e<pct>: DINO encoder at full resolution, token grid resampled to pct% for decoder + heads
                r = _pi3_dres(m, images, *_eff_hw(name, H, W))
            else:
                r = _pi3_band(m, x_in, *band) if band else m(x_in[None])
            c2w = r["camera_poses"][0].float()
            w2c = torch.linalg.inv(c2w)
            depth = r["local_points"][0, ..., 2].float()
            conf = torch.sigmoid(r["conf"][0, ..., 0].float())
            pts = r["points"][0].float()
            if ps:  # shift the per-pixel outputs back (at the model's input resolution, integer pixels)
                for j in range(len(depth)):
                    dy, dx = shifts[0][j], shifts[1][j]
                    if dy or dx:
                        depth[j] = F.pad(depth[j][None, None], (dx, 0, dy, 0), mode="replicate")[0, 0, :depth.shape[1], :depth.shape[2]]
                        conf[j] = F.pad(conf[j][None, None], (dx, 0, dy, 0), mode="replicate")[0, 0, :conf.shape[1], :conf.shape[2]]
                        pts[j] = F.pad(pts[j].permute(2, 0, 1)[None], (dx, 0, dy, 0), mode="replicate")[0].permute(
                            1, 2, 0)[:pts.shape[1], :pts.shape[2]]
            if rs:
                import torch.nn.functional as F
                depth = F.interpolate(depth[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                conf = F.interpolate(conf[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                pts = F.interpolate(pts.permute(0, 3, 1, 2), size=(H, W), mode="bilinear",
                                    align_corners=False).permute(0, 2, 3, 1)
        elif name.startswith("da3"):
            rs = [int(o[1:]) for o in name.split("-")[1:] if re.fullmatch(r"r\d+", o)]
            x_in = images
            if rs:  # -r<pct>: every frame at pct% input resolution (multiple of 14), outputs back to full resolution
                import torch.nn.functional as F
                h1, w1 = _eff_hw(name, H, W)
                x_in = F.interpolate(images, size=(h1, w1), mode="bilinear", align_corners=False, antialias=True)
            # section 26 test-time views: -flip = horizontally mirrored frames (poses mapped back by conjugation with
            # F = diag(-1, 1, 1), depth / conf flipped back); -rev = reversed frame order (reference = the last frame)
            # -ref<p>: frame round(p% of S-1) takes DA3's reference camera token (frames rolled so it comes first; the
            # global attention carries no frame position, so only the reference choice changes), outputs rolled back
            flip, rev = "-flip" in name, "-rev" in name
            mrefp = [int(o[3:]) for o in name.split("-")[1:] if re.fullmatch(r"ref\d+", o)]
            k_ref = round(mrefp[0] / 100 * (x_in.shape[0] - 1)) if mrefp else 0
            assert not ((flip or rev or k_ref) and band), "-flip / -rev / -ref are wired into the plain DA3 forward only"
            strat = ("saddle_balanced" if "-sb" in name else "middle" if "-mid" in name else
                     "saddle_sim_range" if "-ssr" in name else "first")
            mrf = [o[4:] for o in name.split("-")[1:] if re.fullmatch(r"mref[0-9a-z.]+", o)]
            if flip:
                x_in = x_in.flip(-1)
            if rev:
                x_in = x_in.flip(0)
            if k_ref:
                x_in = x_in.roll(-k_ref, 0)
            if band and band[0] == "mr":
                r = _da3_mr(m, x_in, band[1], band[2], tuple(name.split("-")[1:]))
            elif band:
                r = _da3_band(m, x_in, *band[1:])
            elif mrf and x_in.shape[0] >= 3:  # DA3 picks no reference below 3 views (THRESH_FOR_REF_SELECTION)
                assert not (flip or rev or k_ref or strat != "first"), "-mref combines with -r / -h16 / -rayp<s> only"
                r = _da3_forward_mref(m, x_in, [t if t in ("sb", "ssr", "mid") else int(t) for t in mrf[0].split(".")],
                                      tuple(name.split("-")[1:]), ray="-ray" in name,
                                      vote="vr" in name.split("-")[1:], wvote="wv" in name.split("-")[1:],
                                      tau=next((float(o[3:]) for o in name.split("-")[1:]
                                                if re.fullmatch(r"tau\d+", o)), 3.0),
                                      gate=next((float(o[4:]) for o in name.split("-")[1:]
                                                 if re.fullmatch(r"gate\d+", o)), None),
                                      med="all" if "medall" in name.split("-")[1:] else
                                      "cand" if "med" in name.split("-")[1:] else None,
                                      ngate=next((float(o[5:]) for o in name.split("-")[1:]
                                                  if re.fullmatch(r"gaten\d+(\.\d+)?", o)), None),
                                      ta="ta" in name.split("-")[1:],
                                      aux=next(((int(o[3:].split(".")[0]),
                                                 [t if t in ("sb", "ssr", "mid") else int(t) for t in o[3:].split(".")[1:]])
                                                for o in name.split("-")[1:] if re.fullmatch(r"aux\d+\.[0-9a-z.]+", o)), None))
                mref_info = r.mref
            else:
                r = _da3_forward(m, x_in, strat, "-ray" in name, tuple(name.split("-")[1:]))
            extr, intr = r.extrinsics[0][:, :3].float(), r.intrinsics[0].float()
            depth = r.depth[0].float()
            conf = r.depth_conf[0].float()
            if k_ref:
                extr, intr, depth, conf = (t.roll(k_ref, 0) for t in (extr, intr, depth, conf))
            if rev:
                extr, intr, depth, conf = extr.flip(0), intr.flip(0), depth.flip(0), conf.flip(0)
            if flip:
                Fm = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=extr.device))
                extr = torch.cat([Fm @ extr[:, :, :3] @ Fm, Fm @ extr[:, :, 3:]], -1)
                intr = intr.clone()
                intr[:, 0, 2] = x_in.shape[-1] - 1 - intr[:, 0, 2]
                depth, conf = depth.flip(-1), conf.flip(-1)
            if rs:
                import torch.nn.functional as F
                sy, sx = H / x_in.shape[-2], W / x_in.shape[-1]
                intr = intr.clone()
                intr[:, 0] *= sx
                intr[:, 1] *= sy
                depth = F.interpolate(depth[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                conf = F.interpolate(conf[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            pts = unproject_depth_map_to_point_map(depth[..., None], extr, intr)
            w2c = torch.eye(4, device=depth.device).repeat(len(depth), 1, 1)
            w2c[:, :3] = extr
        else:
            p = m(images)
            extr, intr = pose_encoding_to_extri_intri(p["pose_enc"], (H, W))
            depth = p["depth"][0, ..., 0].float()
            conf = p["depth_conf"][0].float()
            pts = unproject_depth_map_to_point_map(depth[..., None], extr[0], intr[0])
            w2c = torch.eye(4, device=depth.device).repeat(len(depth), 1, 1)
            w2c[:, :3] = extr[0].float()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    to_np = (lambda t: t.float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
    res = dict(w2c=to_np(w2c), depth=to_np(depth), conf=to_np(conf), points=to_np(pts), time=elapsed,
               peak_gb=torch.cuda.max_memory_allocated() / 1024**3)
    if mref_info is not None:
        res["mref"] = mref_info
    return res


# ------------------------------------------------------------------ pi3 + training-free global attention (section 18)
_PI3_CTX = {}  # per forward: cfgs (one per pi3 global layer), pH, pW, kf (whole keyframes)
_BAND_TAP = None  # set to a dict to receive the band path's decoder output (analysis only)
_BAND_PROF = None  # set to a dict to receive per-stage times of the band path (synchronizes: analysis only)


def _tick(name):
    if _BAND_PROF is not None:
        torch.cuda.synchronize()
        now = time.time()
        _BAND_PROF[name] = _BAND_PROF.get(name, 0.0) + now - _BAND_PROF.get("_t", now)
        _BAND_PROF["_t"] = now
PI3_P0 = 5     # pi3: 5 register tokens per frame before the patch tokens (same layout as VGGT's camera + 4 registers)


def _pi3_global_cfgs(cfg_name, n_global):
    """Per-global-layer tfvggt settings for a pi3 decoder with n_global global layers. configure() runs on a stand-in
    VGGT aggregator (24 global layers); pi3 global layer j takes the settings of VGGT layer floor(24 j / n_global), i.e.
    the same relative depth. 'frame' = the layer runs as frame attention (an int `layers` without early_sub)."""
    import types
    from tfvggt import core
    from tfvggt.configs import CONFIGS
    mr = re.fullmatch(r"ROLE-d(\d+)(k?)-m(\d+)", cfg_name)
    if mr:  # layer-role config for pi3 (section 20.4): diffuse layers g x g grid [k: + whole keyframes], matching
        # layers 11-15 m x m grid + whole keyframes; both with the AVU-u5 diagonal (own frame) and mean fill
        cfgs, kfset = _pi3_global_cfgs("AVU-u5", n_global)
        d, keep, mm = int(mr.group(1)), bool(mr.group(2)), int(mr.group(3))
        for j in range(n_global):
            if 11 <= j <= 15:
                cfgs[j] = dict(cfgs[j], sub=(mm, mm), kf_off=False)
            else:
                cfgs[j] = dict(cfgs[j], sub=(d, d), kf_off=not keep)
        return cfgs, kfset
    mg = re.fullmatch(r"G([\dqp.]+)", cfg_name)
    if mg:  # per-layer grid (probe-placed, section 22): G<g_0>.<g_1>... one entry per global layer; g x g grid + whole
        # keyframes (frame 0 + S//5) + own frame (diag) + mean fill as AVU-u5; g = 1: full attention; g = 0: the layer
        # runs as frame attention (no cross-view keys)
        gs = mg.group(1).split(".")
        assert len(gs) == n_global, f"G config needs {n_global} entries, got {len(gs)}"
        base, kfset = _pi3_global_cfgs("AVU-u5", n_global)
        ref = next(c for c in base if c != "frame")
        cfgs = []
        for g in gs:
            if g.startswith("q"):  # q<g>[p]: queries pooled over g x g windows (p: phase offset per frame), all keys
                cfgs.append(dict(qpool=int(g[1:].rstrip("p")), qphase=g.endswith("p")))
                continue
            g = int(g)
            if g == 0:
                cfgs.append("frame")
            elif g == 1:
                cfgs.append(dict(ref, sub=(1, 1), kfw=None))
            else:
                cfgs.append(dict(ref, sub=(g, g), kf_off=False))
        return cfgs, kfset
    blocks = [types.SimpleNamespace(attn=types.SimpleNamespace()) for _ in range(core.DEPTH)]
    agg = types.SimpleNamespace(global_blocks=blocks)
    core.configure(types.SimpleNamespace(aggregator=agg), **CONFIGS[cfg_name][1])
    kfset = dict(core._KF_UNIF), list(core._KEYFRAME_EXTRA)
    cfgs = []
    for j in range(n_global):
        lv = core.DEPTH * j // n_global
        cfgs.append(dict(blocks[lv].attn.tf) if agg.global_start_idx <= lv <= agg.global_end_idx else "frame")
    core.configure(types.SimpleNamespace(aggregator=types.SimpleNamespace(
        global_blocks=[types.SimpleNamespace(attn=types.SimpleNamespace()) for _ in range(core.DEPTH)])))  # reset globals
    return cfgs, kfset


def _pi3_keyframes(S, kfset):
    """frame 0 + the uniform extras of the config (as tfvggt's _select_keyframes_extra with kmeans=False)."""
    from tfvggt.core import uniform_extra
    unif, extra = kfset
    if unif.get("kmeans", True) or unif.get("bridge"):
        raise NotImplementedError("pi3 adapter: k-means / bridge keyframes not wired (use kmeans=False configs)")
    extra = [i for i in extra if i < S]
    m = min(unif["count"], S - 1) if unif.get("count") else (S // unif["every"] if unif.get("every") else 0)
    if m > 0:
        extra += uniform_extra(S, m, {0} | set(extra))
    return [0] + extra


def _block_sparse(self, x, xpos, rho, tau, kept, p0=None):
    """Block-Sparse global attention (Wang et al., CVPR'26, github.com/brianwang00001/sparse-vggt), re-implemented
    from the official code for GPUs without its SpargeAttn int8 kernel: same block map, exact fp attention under it.
    Patch queries / keys in blocks of 128 / 64 (patch tokens only, frame-major order), avg-pooled, softmax(Qp Kp^T /
    sqrt(d)) per head and query block; per (head, query block) keep the top max(#blocks reaching CDF tau,
    floor(k_blk (1 - rho))) key blocks; special-token keys always kept; special-token queries attend densely to all.
    Accuracy only: the time of this path is NOT the method's speed (dense compute under a mask)."""
    import math
    import torch.nn.functional as F
    from tfvggt import core
    p0 = PI3_P0 if p0 is None else p0  # special tokens per frame (pi3 5, DA3 1)
    q, k, v = core._project_qkv(self, x, xpos)  # [1, h, N, D]
    B, Ntok, C = x.shape
    h, D = q.shape[1], q.shape[-1]
    P = p0 + _PI3_CTX["bs"]["pH"]
    S = Ntok // P
    dt = v.dtype
    q, k = q.to(dt), k.to(dt)

    def split(t):  # -> special [h, S*P0, D], patch [h, S*(P-P0), D]
        t = t[0].reshape(h, S, P, D)
        return t[:, :, :p0].reshape(h, -1, D), t[:, :, p0:].reshape(h, -1, D)
    qs, qp = split(q)
    ks, kp = split(k)
    vs, vp = split(v)
    o_spec = F.scaled_dot_product_attention(qs[None], k, v)[0]  # special queries: dense over every key
    # block map (official predict_attention + get_block_mask)
    QB, KB = 128, 64
    pq = F.avg_pool1d(qp.float().transpose(1, 2), QB, ceil_mode=True).transpose(1, 2)  # [h, qb, D]
    pk = F.avg_pool1d(kp.float().transpose(1, 2), KB, ceil_mode=True).transpose(1, 2)  # [h, kb, D]
    prob = torch.softmax(pq @ pk.transpose(1, 2) / math.sqrt(D), -1)  # [h, qb, kb]
    kb = prob.shape[-1]
    srt = torch.sort(prob, -1, descending=True)
    num = torch.searchsorted(torch.cumsum(srt.values, -1), torch.full(prob.shape[:2] + (1,), tau + 1e-5,
                                                                      device=prob.device), right=True)[..., 0]
    num = num.clamp(min=int(kb * (1 - rho)))
    rank = torch.empty_like(srt.indices)
    rank.scatter_(-1, srt.indices, torch.arange(kb, device=prob.device).expand_as(srt.indices))
    bmap = rank < num[..., None]  # [h, qb, kb] selected key blocks
    n_sink = math.ceil(qs.shape[1] / KB)
    kept.append(float((bmap.float().sum() + n_sink * bmap.shape[0] * bmap.shape[1]) /
                      (bmap.numel() + n_sink * bmap.shape[0] * bmap.shape[1])))
    kall, vall = torch.cat([kp, ks], 1), torch.cat([vp, vs], 1)  # patch keys first, specials appended (sinks)
    Np, Nk = qp.shape[1], kall.shape[1]
    o_patch = torch.empty_like(qp)
    scale = 1.0 / math.sqrt(D)
    chunk_q = max(1, int(3e8 // (h * QB * Nk)))  # query blocks per step: logits of ~3e8 half entries
    for b0 in range(0, bmap.shape[1], chunk_q):
        b1 = min(b0 + chunk_q, bmap.shape[1])
        t0, t1 = b0 * QB, min(b1 * QB, Np)
        lg = qp[:, t0:t1] @ (kall.transpose(1, 2) * scale)  # [h, nq, Nk] half (softmax accumulates in fp32)
        km = bmap[:, b0:b1].repeat_interleave(KB, -1)[..., :kp.shape[1]]  # [h, nb, Np_keys]
        km = torch.cat([km, torch.ones(h, b1 - b0, Nk - kp.shape[1], dtype=torch.bool, device=km.device)], -1)
        if (t1 - t0) == (b1 - b0) * QB:
            lg.view(h, b1 - b0, QB, Nk).masked_fill_(~km[:, :, None, :], float("-inf"))
        else:
            lg.masked_fill_(~km.repeat_interleave(QB, 1)[:, :t1 - t0], float("-inf"))
        o_patch[:, t0:t1] = torch.softmax(lg, -1) @ vall
        del lg, km
    o = torch.cat([o_spec.reshape(h, S, p0, D), o_patch.reshape(h, S, P - p0, D)], 2).reshape(1, h, Ntok, D)
    o = o.transpose(1, 2).reshape(B, Ntok, C).to(x.dtype)
    return self.proj_drop(self.proj(o))


def _mixed_sparse(self, x, xpos, meta):
    """Global attention over frames of different resolutions (mixed-resolution band path, option -mx): every query
    attends to the shared keys (every token of the high-resolution anchors, every special token, the satellites'
    patches on a fixed 2x2 grid); a satellite query also attends to the rest of its own frame. The two parts are exact
    softmax pieces merged by their log-sum-exp (no key counted twice)."""
    from tfvggt import core
    q, k, v = core._project_qkv(self, x, xpos)  # [1, h, N, D]
    B, N, C = x.shape
    h, D = q.shape[1], q.shape[-1]
    dt = v.dtype
    q, k = q.to(dt), k.to(dt)
    sel = meta["shared"]
    o1, l1 = core._attn_lse(q, k[:, :, sel].contiguous(), v[:, :, sel].contiguous())
    o1 = o1.clone()
    for start, Sg, P, ns in meta["sat_groups"]:
        sl = slice(start, start + Sg * P)
        per = (lambda t: t[0, :, sl].reshape(h, Sg, P, D).transpose(0, 1))
        qs, ks, vs = per(q).contiguous(), per(k)[:, :, ns].contiguous(), per(v)[:, :, ns].contiguous()
        o2, l2 = core._attn_lse(qs, ks, vs)  # [Sg, h, P, D], [Sg, h, P]
        o2 = o2.transpose(0, 1).reshape(1, h, Sg * P, D)
        l2 = l2.transpose(0, 1).reshape(1, h, Sg * P)
        a = l1[:, :, sl]
        mx = torch.maximum(a, l2)
        wa, wb = torch.exp(a - mx)[..., None], torch.exp(l2 - mx)[..., None]
        o1[:, :, sl] = ((wa * o1[:, :, sl].float() + wb * o2.float()) / (wa + wb)).to(o1.dtype)
    o = o1.transpose(1, 2).reshape(B, N, C).to(x.dtype)
    return self.proj_drop(self.proj(o))


def _pi3_attn(self, x, attn_bias=None, xpos=None):
    mixed = _PI3_CTX.get("mixed")
    if mixed is not None and x.shape[0] == 1:
        return _mixed_sparse(self, x, xpos, mixed)
    bs = _PI3_CTX.get("bs")
    if bs is not None and x.shape[0] == 1:
        if not bs["pH"]:
            bs["pH"] = int(xpos[0, :, 0].max()) * int(xpos[0, :, 1].max())  # patches per frame (pos = grid + 1)
        return _block_sparse(self, x, xpos, bs["rho"], bs["tau"], bs["kept"])
    cfgs = _PI3_CTX.get("cfgs")
    ob = _PI3_CTX.get("ownb", {}).get(self._pi3_j) if x.shape[0] == 1 else None
    if ob is not None and cfgs is None:  # dense attention + log(ob) on the query's own-frame keys (section 20.3)
        from tfvggt import core
        q, k, v = core._project_qkv(self, x, xpos)
        B, N, C = x.shape
        P = PI3_P0 + _PI3_CTX["pH"] * _PI3_CTX["pW"]
        S, h, D = N // P, q.shape[1], q.shape[-1]
        dt = v.dtype
        q, k = q.to(dt), k.to(dt)
        o_all, l_all = core._attn_lse(q, k, v)  # [1,h,N,D], [1,h,N]

        def per_frame(t):  # [1,h,S*P,D] -> [S,h,P,D]
            return t[0].reshape(h, S, P, D).transpose(0, 1).contiguous()
        o_own, l_own = core._attn_lse(per_frame(q), per_frame(k), per_frame(v))  # [S,h,P,D], [S,h,P]
        o_own = o_own.transpose(0, 1).reshape(1, h, N, D)
        l_own = l_own.transpose(0, 1).reshape(1, h, N) + float(np.log(ob - 1.0))  # extra weight (ob - 1) on own keys
        mx = torch.maximum(l_all, l_own)
        wa, wo = torch.exp(l_all - mx)[..., None], torch.exp(l_own - mx)[..., None]
        o = (wa * o_all.float() + wo * o_own.float()) / (wa + wo)
        o = o.transpose(1, 2).reshape(B, N, C).to(x.dtype)
        return self.proj_drop(self.proj(o))
    tau = _PI3_CTX.get("temp", {}).get(self._pi3_j) if x.shape[0] == 1 else None
    if tau is not None and (cfgs is None or cfgs[self._pi3_j] != "frame"):  # logit temperature (section 20)
        from tfvggt import core
        cfg = cfgs[self._pi3_j] if cfgs is not None else {}
        q, k, v = core._project_qkv(self, x, xpos)
        q = q * tau  # every logit of this layer times tau
        B, N, C = x.shape
        if cfg.get("sub") and not (tuple(cfg["sub"]) == (1, 1) and not cfg.get("kfw")):
            o = core._grid_attention(self, x, q, k, v, _PI3_CTX["pH"], _PI3_CTX["pW"], PI3_P0, cfg, _PI3_CTX["kf"])
        else:
            dt = v.dtype
            o = torch.nn.functional.scaled_dot_product_attention(q.to(dt), k.to(dt), v)
        o = o.transpose(1, 2).reshape(B, N, C).to(x.dtype)
        return self.proj_drop(self.proj(o))
    if cfgs is None or x.shape[0] != 1:  # no config, or a frame-attention layer (batch = frames)
        return self._pi3_orig(x, attn_bias=attn_bias, xpos=xpos)
    from tfvggt import core
    cfg = cfgs[self._pi3_j]
    pH, pW = _PI3_CTX["pH"], _PI3_CTX["pW"]
    B, N, C = x.shape
    P = PI3_P0 + pH * pW
    if cfg == "frame":
        S = N // P
        return self._pi3_orig(x.view(S, P, C), xpos=xpos.view(S, P, -1)).view(B, N, C)
    if cfg.get("qpool"):  # pooled queries, all keys (section 22)
        q, k, v = core._project_qkv(self, x, xpos)
        o = _qpool_attention(q, k, v, N // P, PI3_P0, pH, pW, cfg["qpool"], cfg.get("qphase", False))
        o = o.transpose(1, 2).reshape(B, N, C).to(x.dtype)
        return self.proj_drop(self.proj(o))
    if not cfg.get("sub") or (tuple(cfg["sub"]) == (1, 1) and not cfg.get("kfw")):  # full attention in this layer
        return self._pi3_orig(x, attn_bias=attn_bias, xpos=xpos)
    q, k, v = core._project_qkv(self, x, xpos)
    o = core._grid_attention(self, x, q, k, v, pH, pW, PI3_P0, cfg, _PI3_CTX["kf"])
    o = o.transpose(1, 2).reshape(B, N, C).to(x.dtype)
    return self.proj_drop(self.proj(o))


def _qpool_attention(q, k, v, S, P0, pH, pW, g, phase=False):
    """Global attention with pooled queries and every key: per frame, the patch queries of each g x g window are
    averaged (special-token queries stay exact), attend to all keys, and the window's output is copied back to its
    patches. Key coverage is untouched; attention cost / g^2. q, k, v [1, h, S*(P0+pH*pW), D] -> o [1, h, N, D]."""
    _, h, N, D = q.shape
    P = P0 + pH * pW
    dev = q.device
    yy, xx = torch.meshgrid(torch.arange(pH, device=dev), torch.arange(pW, device=dev), indexing="ij")
    offs = [(0, 0), (g // 2, g // 2), (0, g // 2), (g // 2, 0)] if phase else [(0, 0)]
    qf = q[0].view(h, S, P, D)
    out_sp = []
    groups = []
    for oi, (py, px) in enumerate(offs):
        fr = torch.arange(oi, S, len(offs), device=dev)
        if len(fr) == 0:
            continue
        nW = (pW - 1 + px) // g + 1
        asg = (((yy + py) // g) * nW + (xx + px) // g).flatten()
        n = int(asg.max()) + 1
        cnt = torch.bincount(asg, minlength=n).to(q.dtype)
        qp = torch.zeros(h, len(fr), n, D, device=dev, dtype=torch.float32).index_add_(
            2, asg, qf[:, fr, P0:].float()) / cnt.float()[None, None, :, None]
        groups.append((fr, asg, n, torch.cat([qf[:, fr, :P0], qp.to(q.dtype)], 2)))
    qs = torch.cat([gq.reshape(h, -1, D) for *_, gq in groups], 1)[None]
    os_ = torch.nn.functional.scaled_dot_product_attention(qs, k.to(qs.dtype), v.to(qs.dtype))[0]
    o = torch.empty(h, S, P, D, device=dev, dtype=os_.dtype)
    off = 0
    for fr, asg, n, gq in groups:
        m = len(fr) * (P0 + n)
        blk = os_[:, off:off + m].view(h, len(fr), P0 + n, D)
        o[:, fr, :P0] = blk[:, :, :P0]
        o[:, fr, P0:] = blk[:, :, P0:][:, :, asg]
        off += m
    return o.view(1, h, N, D)


def _da3_attn(self, x, pos=None, attn_mask=None):
    """DA3 global layer (batch 1, all frames' tokens) with a tfvggt grid config; local layers / no config: original.
    DA3 frames carry one special token (the camera / cls token) before the patch tokens."""
    bs = _PI3_CTX.get("bs")
    if bs is not None and x.shape[0] == 1:  # Block-Sparse (CVPR'26) re-implementation on DA3's global layers
        return _block_sparse(self, x, pos, bs["rho"], bs["tau"], bs["kept"], p0=DA3_P0)
    cfgs = _PI3_CTX.get("cfgs")
    if cfgs is None or x.shape[0] != 1 or attn_mask is not None:
        return self._pi3_orig(x, pos=pos, attn_mask=attn_mask)
    from tfvggt import core
    cfg = cfgs[self._pi3_j]
    pH, pW = _PI3_CTX["pH"], _PI3_CTX["pW"]
    B, N, C = x.shape
    P = DA3_P0 + pH * pW
    if cfg == "frame":
        S = N // P
        return self._pi3_orig(x.view(S, P, C), pos=None if pos is None else pos.view(S, P, -1)).view(B, N, C)
    if cfg.get("qpool"):
        q, k, v = core._project_qkv(self, x, pos)
        o = _qpool_attention(q, k, v, N // P, DA3_P0, pH, pW, cfg["qpool"], cfg.get("qphase", False))
        o = o.transpose(1, 2).reshape(B, N, C).to(x.dtype)
        return self.proj_drop(self.proj(o))
    if not cfg.get("sub") or (tuple(cfg["sub"]) == (1, 1) and not cfg.get("kfw")):
        return self._pi3_orig(x, pos=pos)
    q, k, v = core._project_qkv(self, x, pos)
    o = core._grid_attention(self, x, q, k, v, pH, pW, DA3_P0, cfg, _PI3_CTX["kf"])
    o = o.transpose(1, 2).reshape(B, N, C).to(x.dtype)
    return self.proj_drop(self.proj(o))


DA3_P0 = 1


def _da3_patch(m):
    """Route DA3's cross-view (global) blocks through _da3_attn: blocks i >= alt_start with odd i (vision_transformer
    _get_intermediate_layers_not_chunked)."""
    import types
    vit = m.backbone.pretrained
    j = 0
    for i, blk in enumerate(vit.blocks):
        if vit.alt_start != -1 and i >= vit.alt_start and i % 2 == 1:
            blk.attn._pi3_orig = blk.attn.forward
            blk.attn._pi3_j = j
            blk.attn.head_dim = blk.attn.qkv.in_features // blk.attn.num_heads
            blk.attn.forward = types.MethodType(_da3_attn, blk.attn)
            j += 1
    m._da3_nglobal = j


def _pi3_dres(m, images, h1, w1):
    """pi3 with the per-frame DINO encoder at full resolution and the multi-view decoder + heads on a token grid
    resampled (bilinear, antialiased) to the grid of an (h1, w1) input. Outputs at (h1, w1)."""
    import torch.nn.functional as F
    sys.path.insert(0, str(BASE / "Pi3"))
    from pi3.utils.geometry import homogenize_points
    S, _, H, W = images.shape
    x = (images - m.image_mean) / m.image_std
    pH0, pW0, pH1, pW1 = H // 14, W // 14, h1 // 14, w1 // 14
    hid = []
    for i in range(0, S, 16):
        h = m.encoder(x[i:i + 16], is_training=True)
        h = h["x_norm_patchtokens"] if isinstance(h, dict) else h
        C = h.shape[-1]
        h = F.interpolate(h.transpose(1, 2).reshape(-1, C, pH0, pW0).float(), size=(pH1, pW1), mode="bilinear",
                          align_corners=False, antialias=True)
        hid.append(h.flatten(2).transpose(1, 2).to(x.dtype if x.dtype != torch.float32 else torch.float16))
    hidden = torch.cat(hid)
    del x, hid
    _tick("encoder")
    hidden, pos = m.decode(hidden, S, h1, w1)
    _tick("decoder")
    point_hidden = m.point_decoder(hidden, xpos=pos)
    conf_hidden = m.conf_decoder(hidden, xpos=pos)
    camera_hidden = m.camera_decoder(hidden, xpos=pos)
    P0 = m.patch_start_idx
    with torch.amp.autocast(device_type="cuda", enabled=False):
        ret = m.point_head([point_hidden.float()[:, P0:]], (h1, w1)).reshape(1, S, h1, w1, -1)
        xy, z = ret.split([2, 1], dim=-1)
        z = torch.exp(z)
        local_points = torch.cat([xy * z, z], dim=-1)
        conf = m.conf_head([conf_hidden.float()[:, P0:]], (h1, w1)).reshape(1, S, h1, w1, -1)
        camera_poses = m.camera_head(camera_hidden.float()[:, P0:], pH1, pW1).reshape(1, S, 4, 4)
        points = torch.einsum("bnij, bnhwj -> bnhwi", camera_poses, homogenize_points(local_points))[..., :3]
    _tick("heads")
    return dict(points=points, local_points=local_points, conf=conf, camera_poses=camera_poses)


def _pi3_patch(m):
    """Route every global-attention layer of the pi3 decoder (odd blocks) through _pi3_attn; without a config the
    original forward runs unchanged."""
    import types
    for i, blk in enumerate(m.decoder):
        if i % 2 == 1:
            blk.attn._pi3_orig = blk.attn.forward
            blk.attn._pi3_j = i // 2
            blk.attn.forward = types.MethodType(_pi3_attn, blk.attn)


def _pi3_rope_float(m):
    """pi3's PyTorch RoPE2D looks the angles up in an integer table; the pooled satellite tokens of the CoFi path sit at
    fractional (window-centre) coordinates. Float positions: angles computed directly; integer positions: original."""
    ropes = {id(r): r for r in [m.rope] + [getattr(mod, "rope", None) for mod in m.modules()] if r is not None}
    for rope in ropes.values():  # the conf decoder is a deepcopy of the point decoder: its RoPE is another object
        _rope_float_one(rope)


def _rope_float_one(rope):
    if getattr(rope, "_float_ok", False) or not hasattr(rope, "rotate_half"):
        return
    orig = rope.forward

    def forward(tokens, positions):
        if not torch.is_floating_point(positions):
            return orig(tokens, positions)
        D = tokens.size(3) // 2
        inv = 1.0 / (rope.base ** (torch.arange(0, D, 2, device=tokens.device).float() / D))

        def rot(x, p):
            ang = p.float()[..., None] * inv
            ang = torch.cat((ang, ang), -1)
            cos, sin = ang.cos().to(x.dtype)[:, None], ang.sin().to(x.dtype)[:, None]
            return x * cos + rope.rotate_half(x) * sin

        y, x = tokens.chunk(2, dim=-1)
        return torch.cat((rot(y, positions[..., 0]), rot(x, positions[..., 1])), dim=-1)

    rope.forward = forward
    rope._float_ok = True


def _heads_lowres(m, groups, final, S, H, W, pH0, pW0, pH1, pW1, P0, dev):
    """Heads of the -lr baseline: each group runs pi3's three decoders and heads on its own tokens; the low-resolution
    satellites' point maps and confidences are upsampled bilinearly to H x W."""
    import torch.nn.functional as F
    sys.path.insert(0, str(BASE / "Pi3"))
    from pi3.utils.geometry import homogenize_points
    local_points = torch.empty(S, H, W, 3, device=dev)
    conf = torch.empty(S, H, W, 1, device=dev)
    poses = torch.empty(S, 4, 4, device=dev)
    for gi, g in enumerate(groups):
        hid = torch.cat([final[0][gi], final[1][gi]], -1)
        low = g.get("lr", False)
        pos = g["pos_pool"] if low else g["pos_full"]
        h, w = (pH1, pW1) if low else (pH0, pW0)
        ph, ch, cm = (m.point_decoder(hid, xpos=pos), m.conf_decoder(hid, xpos=pos), m.camera_decoder(hid, xpos=pos))
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ret = m.point_head([ph.float()[:, P0:]], (h * m.patch_size, w * m.patch_size))
            cf = m.conf_head([ch.float()[:, P0:]], (h * m.patch_size, w * m.patch_size))
            if low:
                ret = F.interpolate(ret.permute(0, 3, 1, 2), size=(H, W), mode="bilinear",
                                    align_corners=False).permute(0, 2, 3, 1)
                cf = F.interpolate(cf.permute(0, 3, 1, 2), size=(H, W), mode="bilinear",
                                   align_corners=False).permute(0, 2, 3, 1)
            xy, z = ret.split([2, 1], dim=-1)
            z = torch.exp(z)
            local_points[g["idx"]] = torch.cat([xy * z, z], dim=-1)
            conf[g["idx"]] = cf
            poses[g["idx"]] = m.camera_head(cm.float()[:, P0:], h, w)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        points = torch.einsum("bnij, bnhwj -> bnhwi", poses[None], homogenize_points(local_points[None]))[..., :3]
    _tick("heads")
    return dict(points=points, local_points=local_points[None], conf=conf[None], camera_poses=poses[None])


def _pi3_band(m, images, k_anchor, lo, kv, opts=""):
    """CoFi on pi3 (section 18). Anchors = frame 0 + S//k - 1 frames spread evenly in time, full resolution everywhere.
    The other frames (satellites) run 2x2-pooled patch tokens (window-centre RoPE coordinates) in the decoder layer
    pairs whose VGGT-equivalent index is < lo, then go back to full resolution with detail transfer (DINO tokens + the
    upsampled coarse update), as in the VGGT band path. Global attention of the full-resolution layers uses the tfvggt
    config kv with the anchors as the whole keyframes (they come first in the concatenation). Heads: unchanged, on
    every frame at full resolution. Returns pi3's output dict."""
    import torch.nn.functional as F
    from tfvggt.core import uniform_extra, DEPTH
    sys.path.insert(0, str(BASE / "Pi3"))
    from pi3.utils.geometry import homogenize_points
    S, _, H, W = images.shape
    dev = images.device
    P0 = m.patch_start_idx
    pH0, pW0 = H // m.patch_size, W // m.patch_size
    olr = [o for o in opts.split("-") if re.fullmatch(r"lr\d+", o)]  # -lr<pct>: satellites at pct% resolution
    if olr:
        pct = int(olr[0][2:])
        pH1, pW1 = max(1, round(pH0 * pct / 100)), max(1, round(pW0 * pct / 100))
    else:
        pH1, pW1 = pH0 // 2, pW0 // 2
    fy, fx = pH0 / pH1, pW0 / pW1
    n_dec = len(m.decoder)
    n_glob = n_dec // 2
    coarse = [DEPTH * l // n_glob < lo for l in range(n_glob)]  # per layer pair (frame block 2l, global block 2l+1)
    ocs = [o for o in opts.split("-") if re.fullmatch(r"cs\d+", o)]
    if ocs:  # -cs<j>: sandwich, satellites coarse again from pi3 layer j (after the correspondence core) to the end;
        # the heads get full-res tokens by detail transfer from the tokens entering that second band
        coarse = [c or l >= int(ocs[0][2:]) for l, c in enumerate(coarse)]
    cfgs = _pi3_global_cfgs(kv, n_glob)[0] if kv else None
    amask = torch.zeros(S, dtype=torch.bool, device=dev)
    amask[[0] + uniform_extra(S, max(0, S // k_anchor - 1), {0})] = True

    _tick("_start")
    lowres = "lr" in opts.split("-") or bool(olr)  # -lr[<pct>]: satellites at low input resolution everywhere
    x = (images - m.image_mean) / m.image_std
    if lowres:
        x = x.clone()
        xs = F.interpolate(x[~amask], size=(pH1 * m.patch_size, pW1 * m.patch_size), mode="bilinear",
                           align_corners=False, antialias=True)
    dino = []
    enc_in = x[amask] if lowres else x
    for i in range(0, len(enc_in), 16):
        h = m.encoder(enc_in[i:i + 16], is_training=True)
        dino.append(h["x_norm_patchtokens"] if isinstance(h, dict) else h)
    dino = torch.cat(dino)
    if lowres:  # dino rows follow the frame order: anchors full res, satellites low res (stored separately)
        dino_lr = torch.cat([(lambda h: h["x_norm_patchtokens"] if isinstance(h, dict) else h)(
            m.encoder(xs[i:i + 16], is_training=True)) for i in range(0, len(xs), 16)])
        full = torch.zeros(S, pH0 * pW0, dino.shape[-1], dtype=dino.dtype, device=dev)
        full[amask] = dino
        dino = full
        del xs
    del x
    _tick("encoder")

    def pool(t):  # [Sg, pH0*pW0, C] -> [Sg, pH1*pW1, C]
        Sg, _, C = t.shape
        q = F.adaptive_avg_pool2d(t.transpose(1, 2).reshape(Sg, C, pH0, pW0).float(), (pH1, pW1))
        return q.flatten(2).transpose(1, 2).to(t.dtype)

    def up(t):  # nearest
        Sg, _, C = t.shape
        u = F.interpolate(t.transpose(1, 2).reshape(Sg, C, pH1, pW1).float(), size=(pH0, pW0), mode="nearest")
        return u.flatten(2).transpose(1, 2).to(t.dtype)

    def phase_ops(py, px):
        """2x2 windows shifted by (py, px) patches (option -po): window of patch (y, x) = ((y+py)//2, (x+px)//2);
        border windows hold 1-2 patches. Returns pool, up and the window centres (y, x) in patch units."""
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
        poolf.parent, poolf.grid = asg, (n // nW, nW)
        return poolf, (lambda t: t[:, asg]), cen

    def joint_up(delta, d, pf, tau):
        """Feature-guided detail transfer (option -ju<tau*100>): fine token i takes sum_j w_ij delta_j over the 3x3
        coarse windows around its parent, w_i = softmax_j(cos(dino_i, pooled dino_j) / tau). Chunked over frames."""
        par = getattr(pf, "parent", None)
        if par is None:  # default adaptive pooling: parent = nearest coarse cell
            par = F.interpolate(torch.arange(pH1 * pW1, device=dev, dtype=torch.float32).view(1, 1, pH1, pW1),
                                size=(pH0, pW0), mode="nearest").flatten().long()
            nH, nW = pH1, pW1
        else:
            nH, nW = pf.grid
        r, c = par // nW, par % nW
        nb = torch.stack([(r + dr).clamp(0, nH - 1) * nW + (c + dc).clamp(0, nW - 1)
                          for dr in (-1, 0, 1) for dc in (-1, 0, 1)], 1)  # [Nfine, 9]
        pd = F.normalize(pf(d).float(), dim=-1)
        dn = F.normalize(d.float(), dim=-1)
        out = torch.empty(d.shape, dtype=delta.dtype, device=dev)
        for a in range(0, d.shape[0], 4):
            sim = torch.einsum("snc,snkc->snk", dn[a:a + 4], pd[a:a + 4][:, nb])
            w = torch.softmax(sim / tau, -1)
            out[a:a + 4] = torch.einsum("snk,snkc->snc", w, delta[a:a + 4].float()[:, nb]).to(delta.dtype)
        return out
    oju = [o for o in opts.split("-") if re.fullmatch(r"ju\d+", o)]
    ju_tau = int(oju[0][2:]) / 100 if oju else None
    nodt = "nodt" in opts.split("-")

    reg = m.register_token.reshape(1, P0, -1)
    sat_idx = (~amask).nonzero().squeeze(1)
    parts = [(amask.nonzero().squeeze(1), False, None)]
    if "po" in opts.split("-"):  # phase-offset satellite pooling: satellite j uses phase j mod 4
        for ph, (py, px) in enumerate(((0, 0), (1, 1), (0, 1), (1, 0))):
            parts.append((sat_idx[ph::4], True, (py, px)))
    else:
        parts.append((sat_idx, True, None))
    groups = []
    for idx, is_sat, phase in parts:  # anchors first
        if len(idx) == 0:
            continue
        Sg = len(idx)
        pt = dino[idx]
        zl = torch.zeros(Sg, P0, 2, dtype=torch.long, device=dev)
        pos_full = torch.cat([zl, m.position_getter(Sg, pH0, pW0, dev) + 1], 1)  # as pi3.decode (integer)
        if phase is None:
            pf, uf = pool, up
            g1 = m.position_getter(Sg, pH1, pW1, dev).float()
            cen = torch.stack([g1[..., 0] * fy + (fy - 1) / 2, g1[..., 1] * fx + (fx - 1) / 2], -1)
            if "nat" in opts.split("-"):  # ablation -nat: the coarse grid's own (integer) coordinates
                cen = g1
        else:
            pf, uf, cen = phase_ops(*phase)
            if "nat" in opts.split("-"):  # ablation -nat: window index (row, col) instead of the window centre
                cen = torch.floor((cen + torch.tensor(phase, device=dev, dtype=cen.dtype)) / 2)
            cen = cen[None].expand(Sg, -1, -1)
        pos_pool = torch.cat([zl.float(), cen + 1], 1)
        # pi3.decode concatenates the fp32 register parameter with the patch tokens: residual stream in fp32
        if lowres and is_sat:
            groups.append(dict(idx=idx, sat=True, lr=True, dino=None, pos_full=pos_full, pos_pool=pos_pool,
                               mode="pool", pool=pf, up=uf, tok=torch.cat([reg.expand(Sg, -1, -1), dino_lr], 1)))
            continue
        groups.append(dict(idx=idx, sat=is_sat, dino=pt, pos_full=pos_full, pos_pool=pos_pool, mode="full",
                           pool=pf, up=uf, tok=torch.cat([reg.expand(Sg, -1, -1), pt], 1)))
    C = groups[0]["tok"].shape[-1]
    n_anchor = len(groups[0]["idx"])
    kf_cat = torch.arange(n_anchor, device=dev)  # whole keyframes of the fine layers = the anchors (default)
    okf = [o for o in opts.split("-") if re.fullmatch(r"kf\d+", o)]
    if okf:  # -kf<k>: whole keyframes = frame 0 + S//k uniform frames (as pi3 + AVU), whatever the anchors are
        order = torch.cat([g["idx"] for g in groups])  # frame index at each position of the concatenation
        want = torch.tensor(_pi3_keyframes(S, ({"every": int(okf[0][2:]), "kmeans": False}, [])), device=dev)
        kf_cat = (order[:, None] == want[None]).any(1).nonzero().squeeze(1)

    def set_mode(g, want):
        if g["mode"] == want:
            return
        sp, patch = g["tok"][:, :P0], g["tok"][:, P0:]
        if want == "pool":
            if g.get("was_full"):  # second band (-cs): detail source = the tokens entering it
                g["d2"] = patch
            patch = g["pool"](patch)
        else:
            d = g.get("d2", g["dino"]).to(patch.dtype)
            if nodt:  # ablation -nodt: no detail transfer, the coarse tokens are only upsampled
                patch = g["up"](patch)
            elif ju_tau:
                patch = d + joint_up(patch - g["pool"](d), d, g["pool"], ju_tau)
            else:
                patch = d + g["up"](patch - g["pool"](d))
        g["tok"], g["mode"] = torch.cat([sp, patch], 1), want
        if want == "full":
            g["was_full"] = True

    def out_full(g):  # a group's tokens at full resolution for the heads (detail transfer inside a -cs band)
        if g["mode"] == "full" or g.get("lr"):
            return g["tok"]
        d = g["d2"].to(g["tok"].dtype)
        return torch.cat([g["tok"][:, :P0], d + g["up"](g["tok"][:, P0:] - g["pool"](d))], 1)

    mx_meta = None
    if lowres and "mx" in opts.split("-"):  # -mx: sparse global attention for the mixed-resolution token set
        sh, off = [], 0
        Pa, Ps = P0 + pH0 * pW0, P0 + pH1 * pW1
        yy, xx = torch.meshgrid(torch.arange(pH1, device=dev), torch.arange(pW1, device=dev), indexing="ij")
        grid = ((yy % 2 == 0) & (xx % 2 == 0)).flatten()
        keep = torch.cat([torch.ones(P0, dtype=torch.bool, device=dev), grid])  # per satellite frame
        ns = (~keep).nonzero().squeeze(1)
        sat_groups = []
        for g in groups:
            Sg = g["tok"].shape[0]
            if g.get("lr"):
                sh.append((off + torch.arange(Sg, device=dev)[:, None] * Ps + keep.nonzero().squeeze(1)[None]).flatten())
                sat_groups.append((off, Sg, Ps, ns))
                off += Sg * Ps
            else:
                sh.append(off + torch.arange(Sg * Pa, device=dev))
                off += Sg * Pa
        mx_meta = dict(shared=torch.cat(sh), sat_groups=sat_groups)

    final = []
    for i, blk in enumerate(m.decoder):
        l = i // 2
        for g in groups:
            if g["sat"] and not g.get("lr"):
                set_mode(g, "pool" if coarse[l] else "full")
        stage = "coarse" if any(g["mode"] == "pool" for g in groups) else "fine"
        if i % 2 == 0:  # frame attention, per group
            for g in groups:
                g["tok"] = blk(g["tok"], xpos=g["pos_full"] if g["mode"] == "full" else g["pos_pool"])
            _tick(f"frame_{stage}")
        else:
            xg = torch.cat([g["tok"].reshape(1, -1, C) for g in groups], 1)
            pg = torch.cat([(g["pos_full"] if g["mode"] == "full" else g["pos_pool"]).reshape(1, -1, 2)
                            for g in groups], 1)
            fine = all(g["mode"] == "full" for g in groups)
            if fine and cfgs is not None:
                _PI3_CTX.update(cfgs=cfgs, pH=pH0, pW=pW0, kf=kf_cat)
            if mx_meta is not None and not fine:
                _PI3_CTX["mixed"] = mx_meta
            try:
                xg = blk(xg, xpos=pg)
            finally:
                _PI3_CTX.clear()
            off = 0
            for g in groups:
                n = g["tok"].shape[0] * g["tok"].shape[1]
                g["tok"] = xg[:, off:off + n].reshape(g["tok"].shape)
                off += n
            _tick(f"global_{stage}")
        if i >= n_dec - 2:
            final.append([out_full(g) for g in groups])
    P = P0 + pH0 * pW0
    if lowres:
        return _heads_lowres(m, groups, final, S, H, W, pH0, pW0, pH1, pW1, P0, dev)
    hidden = torch.empty(S, P, 2 * C, dtype=final[1][0].dtype, device=dev)
    for gi, g in enumerate(groups):
        hidden[g["idx"]] = torch.cat([final[0][gi], final[1][gi]], -1).to(hidden.dtype)
    del final, groups, dino
    if _BAND_TAP is not None:  # analysis hook (section 21): the decoder output before the heads, and the anchor mask
        _BAND_TAP.update(hidden=hidden.float().cpu(), amask=amask.cpu())
    pos = torch.cat([torch.zeros(S, P0, 2, dtype=torch.long, device=dev), m.position_getter(S, pH0, pW0, dev) + 1], 1)

    # heads: as Pi3.forward (B = 1, N = S). Option -h<c|f>: the camera (c) / conf (f) decoder of the satellites runs
    # on 2x2-pooled final tokens (window-centre RoPE); camera = its patch average, conf = logits upsampled bilinearly
    hpool = set().union(*[set(o[1:]) for o in opts.split("-") if o.startswith("h")])
    sat = ~amask
    if hpool and sat.any():
        Ss = int(sat.sum())
        g1 = m.position_getter(Ss, pH1, pW1, dev).float()
        pos_s = torch.cat([torch.zeros(Ss, P0, 2, device=dev), torch.stack([g1[..., 0] * fy + (fy - 1) / 2,
                                                                          g1[..., 1] * fx + (fx - 1) / 2], -1) + 1], 1)
        hid_s = torch.cat([hidden[sat, :P0], pool(hidden[sat, P0:])], 1)
    point_hidden = m.point_decoder(hidden, xpos=pos)

    def run_split(dec, key):  # -> (anchors' hidden, satellites' pooled hidden) or the full hidden
        if key not in hpool or not sat.any():
            return dec(hidden, xpos=pos)
        return dec(hidden[amask], xpos=pos[amask]), dec(hid_s, xpos=pos_s)
    conf_hidden = run_split(m.conf_decoder, "f")
    camera_hidden = run_split(m.camera_decoder, "c")
    with torch.amp.autocast(device_type="cuda", enabled=False):
        point_hidden = point_hidden.float()
        ret = m.point_head([point_hidden[:, P0:]], (H, W)).reshape(1, S, H, W, -1)
        xy, z = ret.split([2, 1], dim=-1)
        z = torch.exp(z)
        local_points = torch.cat([xy * z, z], dim=-1)
        if isinstance(conf_hidden, tuple):
            conf = torch.empty(S, H, W, 1, device=dev)
            conf[amask] = m.conf_head([conf_hidden[0][:, P0:].float()], (H, W))
            cs = m.conf_head([conf_hidden[1][:, P0:].float()], (pH1 * m.patch_size, pW1 * m.patch_size))
            conf[sat] = F.interpolate(cs.permute(0, 3, 1, 2), size=(H, W), mode="bilinear",
                                      align_corners=False).permute(0, 2, 3, 1)
            conf = conf[None]
        else:
            conf = m.conf_head([conf_hidden.float()[:, P0:]], (H, W)).reshape(1, S, H, W, -1)
        if isinstance(camera_hidden, tuple):
            camera_poses = torch.empty(S, 4, 4, device=dev)
            camera_poses[amask] = m.camera_head(camera_hidden[0][:, P0:].float(), pH0, pW0)
            camera_poses[sat] = m.camera_head(camera_hidden[1][:, P0:].float(), pH1, pW1)
            camera_poses = camera_poses[None]
        else:
            camera_poses = m.camera_head(camera_hidden.float()[:, P0:], pH0, pW0).reshape(1, S, 4, 4)
        points = torch.einsum("bnij, bnhwj -> bnhwi", camera_poses, homogenize_points(local_points))[..., :3]
    _tick("heads")
    return dict(points=points, local_points=local_points, conf=conf, camera_poses=camera_poses)
