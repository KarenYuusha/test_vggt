"""ETH3D SLAM benchmark (Schops et al., CVPR'19), RGB-D training sequences (real video, Vicon ground truth), converted to
the 7-Scenes layout. Archive: https://www.eth3d.net/data/slam/datasets/<name>_rgbd.zip (TUM RGB-D format; images
undistorted; depth 16-bit PNG, metres = value / 5000; groundtruth.txt = timestamp tx ty tz qx qy qz qw at ~100 Hz, camera-to-world;
interpolated to the image timestamps).

A sequence = NFRAMES frames spread evenly over the frames that have a ground-truth pose and a depth image. The pipeline
expects 640x480 inputs, so every frame is centre-cropped to 4:3 and resized to 640x480 (uniform scale; intrinsics
adjusted accordingly; depth resized with nearest neighbour).
Output per frame: frame-XXXXXX.color.png, .depth.png (uint16 millimetres, 0 = invalid), .pose.txt (4x4 c2w);
intrinsics.txt (fx fy cx cy at 640x480); source_frames.txt; `done`.
"""
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from tfvggt.datasets.tum import quat_to_c2w

URL = "https://www.eth3d.net/data/slam/datasets/{name}_{part}.zip"  # part: mono (rgb, calibration, gt), rgbd (depth)
NFRAMES = 200


def _lines(text):
    return [ln.split() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def download(name, root):
    out = Path(root) / "eth3d" / name / "seq-01"
    if (out / "done").exists():
        return out
    raw = Path(root) / "eth3d_raw"
    raw.mkdir(parents=True, exist_ok=True)
    members, zfs = {}, []
    for part in ("mono", "rgbd"):
        zpath = raw / f"{name}_{part}.zip"
        if not zpath.exists():
            url = URL.format(name=name, part=part)
            print(f"[tfvggt] eth3d:{name}: downloading {url}", flush=True)
            with urllib.request.urlopen(url, timeout=120) as r, open(zpath.with_suffix(".part"), "wb") as o:
                shutil.copyfileobj(r, o, 1 << 20)
            zpath.with_suffix(".part").rename(zpath)
        zf = zipfile.ZipFile(zpath)
        zfs.append((zf, zpath))
        for n in zf.namelist():
            parts = Path(n).parts
            if ".." in parts or n.endswith("/") or name not in parts:
                continue
            members["/".join(parts[parts.index(name) + 1:])] = (zf, n)
    read = (lambda rel: members[rel][0].read(members[rel][1]))
    fx, fy, cx, cy = map(float, read("calibration.txt").decode().split()[:4])
    rgb = _lines(read("rgb.txt").decode())                       # timestamp rgb/<ts>.png
    g = np.array([[float(x) for x in r[:8]] for r in _lines(read("groundtruth.txt").decode())])  # ~100 Hz Vicon
    gt = {}
    for ts, f in rgb:  # pose at the image timestamp: lerp / slerp between the bracketing samples (gap <= 20 ms)
        t = float(ts)
        i = int(np.searchsorted(g[:, 0], t))
        if i == 0 or i >= len(g) or g[i, 0] - g[i - 1, 0] > 0.02:
            continue
        a = (t - g[i - 1, 0]) / (g[i, 0] - g[i - 1, 0])
        q0, q1 = g[i - 1, 4:8], g[i, 4:8].copy()
        if q0 @ q1 < 0:
            q1 = -q1
        om = np.arccos(np.clip(q0 @ q1, -1, 1))
        q = q0 if om < 1e-8 else (np.sin((1 - a) * om) * q0 + np.sin(a * om) * q1) / np.sin(om)
        gt[ts] = list((1 - a) * g[i - 1, 1:4] + a * g[i, 1:4]) + list(q / np.linalg.norm(q))
    frames = [(ts, f) for ts, f in rgb if ts in gt and f.replace("rgb/", "depth/") in members and f in members]
    pick = [frames[j] for j in np.unique(np.linspace(0, len(frames) - 1, NFRAMES).round().astype(int))]
    out.mkdir(parents=True, exist_ok=True)
    crop = None
    for k, (ts, f) in enumerate(pick):
        img = Image.open(io.BytesIO(read(f))).convert("RGB")
        dep = Image.open(io.BytesIO(read(f.replace("rgb/", "depth/"))))
        W0, H0 = img.size
        assert dep.size == (W0, H0), (dep.size, img.size)
        if crop is None:  # centre crop to 4:3
            if W0 * 3 >= H0 * 4:
                w, h = round(H0 * 4 / 3), H0
            else:
                w, h = W0, round(W0 * 3 / 4)
            x0, y0 = (W0 - w) // 2, (H0 - h) // 2
            crop = (x0, y0, x0 + w, y0 + h)
            sx, sy = 640 / w, 480 / h
            intr = (fx * sx, fy * sy, (cx - x0) * sx, (cy - y0) * sy)
        img = img.crop(crop).resize((640, 480), Image.BILINEAR)
        d = np.asarray(dep.crop(crop).resize((640, 480), Image.NEAREST), dtype=np.float32) / 5.0  # 1/5000 m -> mm
        stem = out / f"frame-{k:06d}"
        img.save(f"{stem}.color.png")
        Image.fromarray(np.round(d).astype(np.uint16)).save(f"{stem}.depth.png")
        pq = gt[ts]
        np.savetxt(f"{stem}.pose.txt", quat_to_c2w(pq[:3], pq[3:7]))
    (out / "intrinsics.txt").write_text(" ".join(f"{v}" for v in intr))
    (out / "source_frames.txt").write_text(" ".join(ts for ts, _ in pick))
    (out / "done").touch()
    for zf, zpath in zfs:
        zf.close()
        zpath.unlink()
    print(f"[tfvggt] eth3d:{name}: {len(pick)} of {len(frames)} frames with ground truth ({len(rgb)} total), "
          f"crop {crop} of {W0}x{H0}", flush=True)
    return out
