"""Neural RGB-D (Azinovic et al., CVPR'22; synthetic indoor scenes rendered with ground-truth depth and poses), the
benchmark that pi3, CUT3R and FastVGGT use next to 7-Scenes. Converted to the 7-Scenes layout.

Only the frames we evaluate are fetched: the public archive (7.8 GB) is a zip served with HTTP range support, so the
central directory and the selected members are read remotely. A sequence = NFRAMES frames spread evenly over the
frames with a valid ground-truth pose (poses.txt rows with nan are skipped); the evaluation then subsamples N <= NFRAMES
of them evenly, as for every other dataset.

Output per frame: frame-XXXXXX.color.png, .depth.png (uint16 millimetres, 0 = invalid, > 10 m dropped as in the CUT3R
loader), .pose.txt (4x4 camera-to-world, OpenGL -> OpenCV axes); intrinsics.txt (fx fy cx cy for 640x480); `done`.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://kaldir.vc.in.tum.de/neural_rgbd/neural_rgbd_data.zip"
SCENES = ("breakfast_room", "complete_kitchen", "green_room", "grey_white_room", "kitchen", "morning_apartment",
          "staircase", "thin_geometry", "whiteroom")
NFRAMES = 200
FOCAL = 554.2562584220408  # default focal length (640x480, principal point at the centre); focal.txt wins if present


class _HTTPFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests, with a block cache (enough for zipfile)."""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, b):
        if b not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            lo, hi = b * self.block, min(self.size, (b + 1) * self.block) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        data = r.read()
                    if len(data) == hi - lo + 1:
                        break
                except OSError:
                    if attempt == 4:
                        raise
            self.cache[b] = data
        return self.cache[b]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            b, o = divmod(self.pos, self.block)
            chunk = self._block(b)[o:o + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)


def _poses(text):
    rows = [ln.split() for ln in text.splitlines() if ln.strip()]
    poses, valid = [], []
    for i in range(0, len(rows) - 3, 4):
        blk = rows[i:i + 4]
        ok = not any("nan" in x.lower() for r in blk for x in r)
        valid.append(ok)
        poses.append(np.array(blk, dtype=np.float64) if ok else np.eye(4))
    return poses, valid


def _fetch_member(info):
    """One zip member with a single range request (local header + data), decompressed."""
    import struct
    import zlib
    lo = info.header_offset
    hi = lo + 30 + len(info.filename.encode()) + 1024 + info.compress_size  # local extra field is < 1 KB here
    req = urllib.request.Request(URL, headers={"Range": f"bytes={lo}-{hi}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                buf = r.read()
            break
        except OSError:
            if attempt == 5:
                raise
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


def download(scene, root, workers=8):
    """Fetch and convert one scene to <root>/nrgbd/<scene>/seq-01. Returns that folder."""
    from concurrent.futures import ThreadPoolExecutor
    if scene not in SCENES:
        raise ValueError(f"unknown NRGBD scene {scene!r}: one of {', '.join(SCENES)}")
    out = Path(root) / "nrgbd" / scene / "seq-01"
    if (out / "done").exists():
        return out
    print(f"[tfvggt] nrgbd:{scene}: reading {URL} (selected members only)", flush=True)
    zf = zipfile.ZipFile(io.BufferedReader(_HTTPFile(URL), buffer_size=1 << 20))
    infos = {}
    for zi in zf.infolist():
        parts = Path(zi.filename).parts
        if ".." in parts or zi.is_dir():
            continue
        if scene in parts:
            infos["/".join(parts[parts.index(scene) + 1:])] = zi
    poses, valid = _poses(_fetch_member(infos["poses.txt"]).decode())
    ids = [i for i, ok in enumerate(valid) if ok and f"images/img{i}.png" in infos and f"depth/depth{i}.png" in infos]
    pick = [ids[j] for j in np.unique(np.linspace(0, len(ids) - 1, NFRAMES).round().astype(int))]
    out.mkdir(parents=True, exist_ok=True)

    def one(k_i):
        k, i = k_i
        stem = out / f"frame-{k:06d}"
        img = Image.open(io.BytesIO(_fetch_member(infos[f"images/img{i}.png"]))).convert("RGB")
        dep = np.asarray(Image.open(io.BytesIO(_fetch_member(infos[f"depth/depth{i}.png"]))), dtype=np.float32)
        assert img.size == (640, 480) and dep.shape == (480, 640), (img.size, dep.shape)
        dep = np.nan_to_num(dep, nan=0.0)
        dep[(dep > 10000) | (dep < 1)] = 0
        img.save(f"{stem}.color.png")
        Image.fromarray(np.round(dep).astype(np.uint16)).save(f"{stem}.depth.png")
        c2w = poses[i].copy()
        c2w[:3, 1:3] *= -1.0  # OpenGL (y up, z backward) -> OpenCV (y down, z forward) camera axes
        np.savetxt(f"{stem}.pose.txt", c2w)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, enumerate(pick)))
    f = float(_fetch_member(infos["focal.txt"]).decode().split()[0]) if "focal.txt" in infos else FOCAL
    (out / "intrinsics.txt").write_text(f"{f} {f} 320.0 240.0")
    (out / "source_frames.txt").write_text(" ".join(map(str, pick)))
    (out / "done").touch()
    print(f"[tfvggt] nrgbd:{scene}: {len(pick)} of {len(ids)} valid frames ({len(valid)} total)", flush=True)
    return out
