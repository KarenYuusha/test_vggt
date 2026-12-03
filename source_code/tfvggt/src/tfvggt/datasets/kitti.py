"""KITTI odometry (Geiger et al., CVPR'12; https://www.cvlibs.net/datasets/kitti/eval_odometry.php): outdoor driving,
sequences 00-10 have ground truth (GPS/INS + loop-closure refined, poses/XX.txt = camera-0 to world, 3x4 row-major per
frame, world = camera 0 of frame 0). We use the left colour camera (image_2) of the rectified rig: camera-to-world =
T_cam0 [I | -t2], t2 = K2^-1 P2[:, 3] (camera 2 sits ~6 cm from camera 0). Converted to the 7-Scenes layout.

Spec kitti:<seq>/<k>, e.g. kitti:00/1: window k of sequence seq. Windows are fixed by rule (no content seen): WINDOW
consecutive frames; a sequence with L >= 600 frames has two windows starting at round(L/3) - 100 and round(2L/3) - 100,
a shorter one (only 04) one window starting at round(L/2) - 100. 11 sequences -> 21 windows.

Depth = the Velodyne scan of the same frame projected into camera 2 (Tr then P2, z-buffer), sparse (~2-3% of the
pixels), in mm (> 65 m dropped). Images 1226-1242 x 370-376 are centre-cropped to 4:3 (~500 x 376, the central
~40% of the width) and resized to 640x480; intrinsics follow.

Only the frames we use are fetched from the official zips (S3, HTTP range support): colour 69 GB, Velodyne 85 GB.
Output per frame: frame-XXXXXX.color.png, .depth.png (uint16 mm), .pose.txt (4x4 camera-to-world); intrinsics.txt;
source_frames.txt; `done`.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from tfvggt.datasets.nrgbd import _HTTPFile
from tfvggt.datasets.scenes12 import _fetch

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
SEQS = tuple(f"{s:02d}" for s in range(11))
WINDOW = 200


def windows(L):
    if L >= 600:
        return [round(L / 3) - 100, round(2 * L / 3) - 100]
    return [round(L / 2) - 100]


def _zip(name):
    url = f"{BASE}data_odometry_{name}.zip"
    zf = zipfile.ZipFile(io.BufferedReader(_HTTPFile(url), buffer_size=1 << 20))
    return url, {zi.filename: zi for zi in zf.infolist() if not zi.is_dir() and ".." not in Path(zi.filename).parts}


def _rows(txt):
    return np.array([[float(x) for x in ln.split()] for ln in txt.splitlines() if ln.strip()])


def calib(txt):
    out = {}
    for ln in txt.splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            out[k.strip()] = np.array([float(x) for x in v.split()]).reshape(3, 4)
    return out


def project(xyz_cam0, P2, box, size=(640, 480), zmax=65.0):
    """camera-0 points [n, 3] -> sparse depth (m) of camera 2 on the cropped, resized grid (z-buffer)"""
    x0, y0, x1, y1 = box
    W, H = size
    h = P2 @ np.c_[xyz_cam0, np.ones(len(xyz_cam0))].T
    z = h[2]
    ok = z > 0.5
    u, v, z = h[0, ok] / z[ok], h[1, ok] / z[ok], z[ok]
    u = np.floor((u - x0) * W / (x1 - x0)).astype(int)
    v = np.floor((v - y0) * H / (y1 - y0)).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z < zmax)
    D = np.full((H, W), np.inf)
    np.minimum.at(D, (v[ok], u[ok]), z[ok])
    D[~np.isfinite(D)] = 0
    return D


def download(seq, k, root, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    seq, k = f"{int(seq):02d}", int(k)
    if seq not in SEQS:
        raise ValueError(f"unknown KITTI odometry sequence {seq!r}: 00-10 have ground truth")
    out = Path(root) / "kitti" / f"seq{seq}" / f"seq-{k:02d}"
    if (out / "done").exists():
        return out
    print(f"[tfvggt] kitti:{seq}/{k}: reading the official zips (selected members only)", flush=True)
    purl, pinf = _zip("poses")
    curl, cinf = _zip("calib")
    T = _rows(_fetch(purl, pinf[f"dataset/poses/{seq}.txt"]).decode()).reshape(-1, 3, 4)
    cal = calib(_fetch(curl, cinf[f"dataset/sequences/{seq}/calib.txt"]).decode())
    P2, Tr = cal["P2"], np.r_[cal["Tr"], [[0, 0, 0, 1]]]
    K2 = P2[:, :3]
    t2 = np.linalg.solve(K2, P2[:, 3])
    off = np.eye(4)
    off[:3, 3] = -t2
    L = len(T)
    ws = windows(L)
    if k >= len(ws):
        raise ValueError(f"kitti:{seq} has {len(ws)} window(s)")
    pick = list(range(ws[k], ws[k] + WINDOW))
    assert 0 <= pick[0] and pick[-1] < L
    iurl, iinf = _zip("color")
    vurl, vinf = _zip("velodyne")
    W0, H0 = Image.open(io.BytesIO(_fetch(iurl, iinf[f"dataset/sequences/{seq}/image_2/{pick[0]:06d}.png"]))).size
    w, h = (round(H0 * 4 / 3), H0) if W0 * 3 >= H0 * 4 else (W0, round(W0 * 3 / 4))
    x0, y0 = (W0 - w) // 2, (H0 - h) // 2
    box = (x0, y0, x0 + w, y0 + h)
    out.mkdir(parents=True, exist_ok=True)

    def one(j_i):
        j, i = j_i
        stem = out / f"frame-{j:06d}"
        img = Image.open(io.BytesIO(_fetch(iurl, iinf[f"dataset/sequences/{seq}/image_2/{i:06d}.png"]))).convert("RGB")
        assert img.size == (W0, H0), img.size
        img.crop(box).resize((640, 480), Image.BILINEAR).save(f"{stem}.color.png")
        pts = np.frombuffer(_fetch(vurl, vinf[f"dataset/sequences/{seq}/velodyne/{i:06d}.bin"]), np.float32)
        xyz = (Tr @ np.c_[pts.reshape(-1, 4)[:, :3], np.ones(len(pts) // 4)].T).T[:, :3]
        D = np.round(project(xyz, P2, box) * 1000).clip(0, 65535).astype(np.uint16)
        Image.fromarray(D).save(f"{stem}.depth.png")
        np.savetxt(f"{stem}.pose.txt", np.r_[T[i], [[0, 0, 0, 1]]] @ off)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, enumerate(pick)))
    sx, sy = 640 / w, 480 / h
    (out / "intrinsics.txt").write_text(f"{K2[0, 0] * sx} {K2[1, 1] * sy} {(K2[0, 2] - x0) * sx} {(K2[1, 2] - y0) * sy}")
    (out / "source_frames.txt").write_text(" ".join(map(str, pick)))
    (out / "done").touch()
    print(f"[tfvggt] kitti:{seq}/{k}: frames {pick[0]}-{pick[-1]} of {L}, {W0}x{H0} crop {w}x{h}", flush=True)
    return out
