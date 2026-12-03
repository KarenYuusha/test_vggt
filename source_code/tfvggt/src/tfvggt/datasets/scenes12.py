"""Stanford 12-Scenes (Valentin et al., 3DV'16; https://graphics.stanford.edu/projects/reloc/, CC BY-NC-SA 4.0): 4 apartments /
offices, 12 rooms, each room scanned 2-4 times (Structure.io depth + iPad colour); the scans of a room are aligned with a
global bundle adjustment (BundleFusion), frames without an alignment carry -inf poses. Converted to the 7-Scenes layout.

A sequence = one scan of a room (split.txt: "sequenceK [frames=..] [start=a ; end=b]"), spec 12scenes:<scene>/<room>/<K>,
e.g. 12scenes:apt1/kitchen/0. Only the frames we evaluate are fetched: the archives (1.5-6.3 GB) are zips served with HTTP
range support, so the central directory and the selected members are read remotely (helpers shared with nrgbd.py).
NFRAMES frames are spread evenly over the scan's frames with a finite pose; the evaluation then subsamples N <= NFRAMES.

Output per frame: frame-XXXXXX.color.png (colour 1296x968 centre-cropped to 4:3 and resized to 640x480), .depth.png
(uint16 millimetres as recorded, 640x480; a different sensor with the vendor's default intrinsics, so depth metrics
are only approximate), .pose.txt (4x4 camera-to-world as given); intrinsics.txt (colour fx fy cx cy at 640x480);
source_frames.txt; `done`.
"""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from tfvggt.datasets.nrgbd import _HTTPFile

URL = "https://graphics.stanford.edu/projects/reloc/data/{}.zip"
ROOMS = {"apt1": ("kitchen", "living"), "apt2": ("bed", "kitchen", "living", "luke"),
         "office1": ("gates362", "gates381", "lounge", "manolis"), "office2": ("5a", "5b")}
NFRAMES = 200


def _fetch(url, info):
    """One zip member with a single range request (local header + data), decompressed; retried."""
    import struct
    import time
    import urllib.request
    import zlib
    lo = info.header_offset
    hi = lo + 30 + len(info.filename.encode()) + 1024 + info.compress_size
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                buf = r.read()
            break
        except OSError:
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))
    sig, *_ = struct.unpack("<I", buf[:4])
    assert sig == 0x04034B50, "bad local header"
    n, e = struct.unpack("<HH", buf[26:30])
    data = buf[30 + n + e:30 + n + e + info.compress_size]
    assert len(data) == info.compress_size, "short read"
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    assert info.compress_type == zipfile.ZIP_DEFLATED, info.compress_type
    out = zlib.decompressobj(-15).decompress(data)
    assert len(out) == info.file_size, "size mismatch"
    return out


def splits(text):
    """split.txt -> [(start, end)] inclusive frame ranges, one per scan"""
    return [(int(a), int(b)) for a, b in re.findall(r"start=(\d+)\s*;\s*end=(\d+)", text)]


def download(scene, room, k, root, workers=8):
    """Fetch and convert scan k of <scene>/<room> to <root>/12scenes/<scene>-<room>/seq-<k:02d>. Returns that folder."""
    from concurrent.futures import ThreadPoolExecutor
    if room not in ROOMS.get(scene, ()):
        raise ValueError(f"unknown 12-Scenes room {scene}/{room}: one of {ROOMS}")
    out = Path(root) / "12scenes" / f"{scene}-{room}" / f"seq-{int(k):02d}"
    if (out / "done").exists():
        return out
    url = URL.format(scene)
    print(f"[tfvggt] 12scenes:{scene}/{room}/{k}: reading {url} (selected members only)", flush=True)
    zf = zipfile.ZipFile(io.BufferedReader(_HTTPFile(url), buffer_size=1 << 20))
    infos = {}
    for zi in zf.infolist():
        parts = Path(zi.filename).parts
        if ".." in parts or zi.is_dir() or len(parts) < 3 or parts[0] != scene or parts[1] != room:
            continue
        infos["/".join(parts[2:])] = zi
    rng = splits(_fetch(url, infos["split.txt"]).decode())
    a, b = rng[int(k)]
    ids = [i for i in range(a, b + 1) if all(f"data/frame-{i:06d}.{s}" in infos for s in ("color.jpg", "depth.png", "pose.txt"))]

    def num(t):  # unaligned frames are written by MSVC as "-1.#INF" / "1.#QNAN", which float() rejects
        try:
            return float(t)
        except ValueError:
            return float("nan")

    def pose(i):
        P = np.array([num(t) for t in _fetch(url, infos[f"data/frame-{i:06d}.pose.txt"]).decode().split()])
        return P.reshape(4, 4) if P.size == 16 else np.full((4, 4), np.nan)

    with ThreadPoolExecutor(workers) as ex:
        P = dict(zip(ids, ex.map(pose, ids)))
    valid = [i for i in ids if np.isfinite(P[i]).all() and abs(np.linalg.det(P[i][:3, :3]) - 1) < 1e-3]
    pick = [valid[j] for j in np.unique(np.linspace(0, len(valid) - 1, NFRAMES).round().astype(int))]
    out.mkdir(parents=True, exist_ok=True)
    geo = {}

    def one(k_i):
        j, i = k_i
        stem = out / f"frame-{j:06d}"
        img = Image.open(io.BytesIO(_fetch(url, infos[f"data/frame-{i:06d}.color.jpg"]))).convert("RGB")
        W0, H0 = img.size
        w, h = (round(H0 * 4 / 3), H0) if W0 * 3 >= H0 * 4 else (W0, round(W0 * 3 / 4))
        x0, y0 = (W0 - w) // 2, (H0 - h) // 2
        geo[j] = (W0, H0, x0, y0, w, h)
        img.crop((x0, y0, x0 + w, y0 + h)).resize((640, 480), Image.BILINEAR).save(f"{stem}.color.png")
        dep = Image.open(io.BytesIO(_fetch(url, infos[f"data/frame-{i:06d}.depth.png"])))
        if dep.size != (640, 480):
            dep = dep.resize((640, 480), Image.NEAREST)
        Image.fromarray(np.asarray(dep, dtype=np.uint16)).save(f"{stem}.depth.png")
        np.savetxt(f"{stem}.pose.txt", P[i])

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, enumerate(pick)))
    info = _fetch(url, infos["data/info.txt"] if "data/info.txt" in infos else infos["info.txt"]).decode()
    c = [float(v) for v in re.search(r"m_calibrationColorIntrinsic\s*=\s*([^\n]+)", info).group(1).split()]
    fx, cx, fy, cy = c[0], c[2], c[5], c[6]
    W0, H0, x0, y0, w, h = geo[0]
    sx, sy = 640 / w, 480 / h
    (out / "intrinsics.txt").write_text(f"{fx * sx} {fy * sy} {(cx - x0) * sx} {(cy - y0) * sy}")
    (out / "source_frames.txt").write_text(" ".join(map(str, pick)))
    (out / "done").touch()
    print(f"[tfvggt] 12scenes:{scene}/{room}/{k}: {len(pick)} of {len(valid)} frames with a finite pose "
          f"({b - a + 1} in the scan), colour {W0}x{H0} crop {w}x{h}", flush=True)
    return out
