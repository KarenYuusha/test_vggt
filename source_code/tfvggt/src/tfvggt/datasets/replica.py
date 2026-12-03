"""Replica (Straub et al. 2019) as rendered for NICE-SLAM (Zhu et al., CVPR'22; https://github.com/cvg/nice-slam):
8 indoor scenes (room0-2, office0-4), 2000 synthetic RGB-D frames each along a smooth trajectory, 1200x680, exact
camera-to-world poses (traj.txt, one row-major 4x4 per frame, OpenCV axes). Converted to the 7-Scenes layout.
Spec replica:<scene>, e.g. replica:room0.

Ground truth checked without any model: depth reprojected between frames agrees within 5% on 93-99% of the pixels
(room0) with the poses as given, 13-37% with OpenGL axes.

Only the frames we evaluate are fetched (one 12.4 GB zip served with HTTP range support). A sequence = NFRAMES frames
spread evenly over the 2000. Output per frame: frame-XXXXXX.color.png (centre-cropped to 4:3, 907x680, resized to
640x480), .depth.png (uint16 mm, nearest), .pose.txt (4x4 camera-to-world); intrinsics.txt (at 640x480);
source_frames.txt; `done`.
"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from tfvggt.datasets.nrgbd import _HTTPFile
from tfvggt.datasets.scenes12 import _fetch

URL = "https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip"
SCENES = ("room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4")
NFRAMES = 200


def download(scene, root, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    if scene not in SCENES:
        raise ValueError(f"unknown Replica scene {scene!r}: one of {', '.join(SCENES)}")
    out = Path(root) / "replica" / scene / "seq-01"
    if (out / "done").exists():
        return out
    print(f"[tfvggt] replica:{scene}: reading {URL} (selected members only)", flush=True)
    zf = zipfile.ZipFile(io.BufferedReader(_HTTPFile(URL), buffer_size=1 << 20))
    infos = {zi.filename: zi for zi in zf.infolist() if not zi.is_dir() and ".." not in Path(zi.filename).parts}
    cam = json.loads(_fetch(URL, infos["Replica/cam_params.json"]).decode())["camera"]
    vals = [float(x) for x in _fetch(URL, infos[f"Replica/{scene}/traj.txt"]).decode().split()]
    T = np.array(vals).reshape(-1, 4, 4)
    base = f"Replica/{scene}/results/"
    ids = [i for i in range(len(T)) if f"{base}frame{i:06d}.jpg" in infos and f"{base}depth{i:06d}.png" in infos
           and np.isfinite(T[i]).all()]
    pick = [ids[j] for j in np.unique(np.linspace(0, len(ids) - 1, NFRAMES).round().astype(int))]
    W0, H0 = int(cam["w"]), int(cam["h"])
    w, h = (round(H0 * 4 / 3), H0) if W0 * 3 >= H0 * 4 else (W0, round(W0 * 3 / 4))
    x0, y0 = (W0 - w) // 2, (H0 - h) // 2
    box = (x0, y0, x0 + w, y0 + h)
    out.mkdir(parents=True, exist_ok=True)

    def one(k_i):
        k, i = k_i
        stem = out / f"frame-{k:06d}"
        img = Image.open(io.BytesIO(_fetch(URL, infos[f"{base}frame{i:06d}.jpg"]))).convert("RGB")
        assert img.size == (W0, H0), img.size
        img.crop(box).resize((640, 480), Image.BILINEAR).save(f"{stem}.color.png")
        D = np.asarray(Image.open(io.BytesIO(_fetch(URL, infos[f"{base}depth{i:06d}.png"]))), dtype=np.float32)
        D = np.round(D * 1000.0 / float(cam["scale"])).clip(0, 65535).astype(np.uint16)  # -> mm
        Image.fromarray(D).crop(box).resize((640, 480), Image.NEAREST).save(f"{stem}.depth.png")
        np.savetxt(f"{stem}.pose.txt", T[i])

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, enumerate(pick)))
    sx, sy = 640 / w, 480 / h
    (out / "intrinsics.txt").write_text(f"{cam['fx'] * sx} {cam['fy'] * sy} {(cam['cx'] - x0) * sx} {(cam['cy'] - y0) * sy}")
    (out / "source_frames.txt").write_text(" ".join(map(str, pick)))
    (out / "done").touch()
    print(f"[tfvggt] replica:{scene}: {len(pick)} of {len(ids)} frames, {W0}x{H0} crop {w}x{h}", flush=True)
    return out
