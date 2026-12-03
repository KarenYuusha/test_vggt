"""Bonn RGB-D Dynamic (Palazzolo et al., IROS'19; https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/): 24 sequences
with moving people / objects and 2 static ones, Kinect v2 at 640x480, TUM RGB-D format, Optitrack ground truth.
Converted to the 7-Scenes layout. Spec bonn:<name> with the name after "rgbd_bonn_", e.g. bonn:balloon.

Ground-truth frame: groundtruth.txt holds the pose of the motion-capture markers in a frame the authors' ROS node
mangled. Per the dataset page, the camera pose is T_ROS^-1 T_file T_ROS T_m (T_m = sensor -> markers, published as a
rotation scaled by 1.059; its rotation part is used). Checked without any model: depth reprojected between frames
agrees within 5% on 92-99% of the pixels of rgbd_bonn_static with this convention, and on 6-66% with the file poses as
they are.

Only the frames we evaluate are fetched (zips served with HTTP range support). A sequence = NFRAMES rgb frames spread
evenly over the frames with a depth image within 20 ms and ground truth bracketing it (samples <= 50 ms apart; pose
lerp / slerp to the rgb timestamp). Output per frame: frame-XXXXXX.color.png, .depth.png (uint16 mm, depth/5000 m),
.pose.txt (4x4 camera-to-world); intrinsics.txt (published RGB intrinsics; no undistortion); source_frames.txt; `done`.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from tfvggt.datasets.nrgbd import _HTTPFile
from tfvggt.datasets.scenes12 import _fetch
from tfvggt.datasets.tum import quat_to_c2w

URL = "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_{}.zip"
SEQS = ("balloon", "balloon2", "balloon_tracking", "balloon_tracking2", "crowd", "crowd2", "crowd3", "kidnapping_box",
        "kidnapping_box2", "moving_nonobstructing_box", "moving_nonobstructing_box2", "moving_obstructing_box",
        "moving_obstructing_box2", "person_tracking", "person_tracking2", "placing_nonobstructing_box",
        "placing_nonobstructing_box2", "placing_nonobstructing_box3", "placing_obstructing_box",
        "removing_nonobstructing_box", "removing_nonobstructing_box2", "removing_obstructing_box", "synchronous",
        "synchronous2", "static", "static_close_far")
NFRAMES = 200
INTR = (542.822841, 542.576870, 315.593520, 237.756098)
T_ROS = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
T_M = np.array([[1.0157, 0.1828, -0.2389, 0.0113], [0.0009, -0.8431, -0.6413, -0.0098],
                [-0.3009, 0.6147, -0.8085, 0.0111], [0, 0, 0, 1.0]])


def _rows(text):
    return [ln.split() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def camera_from_file(T):
    """file pose (markers, ROS frame) -> camera-to-world"""
    U, _, Vt = np.linalg.svd(T_M[:3, :3])
    tm = T_M.copy()
    tm[:3, :3] = U @ Vt
    return np.linalg.inv(T_ROS) @ T @ T_ROS @ tm


def download(name, root, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    if name not in SEQS:
        raise ValueError(f"unknown Bonn sequence {name!r}: one of {', '.join(SEQS)}")
    out = Path(root) / "bonn" / name / "seq-01"
    if (out / "done").exists():
        return out
    url = URL.format(name)
    print(f"[tfvggt] bonn:{name}: reading {url} (selected members only)", flush=True)
    zf = zipfile.ZipFile(io.BufferedReader(_HTTPFile(url), buffer_size=1 << 20))
    infos = {}
    for zi in zf.infolist():
        parts = Path(zi.filename).parts
        if ".." in parts or zi.is_dir():
            continue
        infos["/".join(parts[1:]) if len(parts) > 1 else parts[0]] = zi
    rgb = _rows(_fetch(url, infos["rgb.txt"]).decode())
    dep = _rows(_fetch(url, infos["depth.txt"]).decode())
    g = np.array([[float(x) for x in r[:8]] for r in _rows(_fetch(url, infos["groundtruth.txt"]).decode())])
    dts = np.array([float(r[0]) for r in dep])
    frames = []
    for ts, f in rgb:
        t = float(ts)
        k = int(np.argmin(np.abs(dts - t)))
        if abs(dts[k] - t) > 0.02 or f not in infos or dep[k][1] not in infos:
            continue
        i = int(np.searchsorted(g[:, 0], t))
        if i == 0 or i >= len(g) or g[i, 0] - g[i - 1, 0] > 0.05:
            continue
        a = (t - g[i - 1, 0]) / (g[i, 0] - g[i - 1, 0])
        q0, q1 = g[i - 1, 4:8], g[i, 4:8].copy()
        if q0 @ q1 < 0:
            q1 = -q1
        om = np.arccos(np.clip(q0 @ q1, -1, 1))
        q = q0 if om < 1e-8 else (np.sin((1 - a) * om) * q0 + np.sin(a * om) * q1) / np.sin(om)
        c2w = camera_from_file(quat_to_c2w((1 - a) * g[i - 1, 1:4] + a * g[i, 1:4], q / np.linalg.norm(q)))
        frames.append((ts, f, dep[k][1], c2w))
    pick = [frames[j] for j in np.unique(np.linspace(0, len(frames) - 1, NFRAMES).round().astype(int))]
    out.mkdir(parents=True, exist_ok=True)

    def one(k_f):
        k, (ts, f, d, c2w) = k_f
        stem = out / f"frame-{k:06d}"
        img = Image.open(io.BytesIO(_fetch(url, infos[f]))).convert("RGB")
        assert img.size == (640, 480), img.size
        img.save(f"{stem}.color.png")
        D = np.asarray(Image.open(io.BytesIO(_fetch(url, infos[d]))), dtype=np.float32) / 5.0  # 1/5000 m -> mm
        Image.fromarray(np.round(D).astype(np.uint16)).save(f"{stem}.depth.png")
        np.savetxt(f"{stem}.pose.txt", c2w)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, enumerate(pick)))
    (out / "intrinsics.txt").write_text(" ".join(map(str, INTR)))
    (out / "source_frames.txt").write_text(" ".join(ts for ts, *_ in pick))
    (out / "done").touch()
    print(f"[tfvggt] bonn:{name}: {len(pick)} of {len(frames)} frames with depth and ground truth ({len(rgb)} rgb)",
          flush=True)
    return out
