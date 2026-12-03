"""Argoverse 2 Sensor (Wilson et al., NeurIPS'21 Datasets & Benchmarks; https://www.argoverse.org/av2.html; public S3
bucket `argoverse`, CC BY-NC-SA 4.0): outdoor driving in six US cities, ~16 s logs. We use the forward-facing colour
camera ring_front_center (20 Hz, portrait 1550 x 2048, radial distortion k1, k2, k3).

Spec av2:<k>, k in 0..NLOGS-1: the k-th log of a rule-fixed subset of the validation split (no content seen): the
sorted validation log ids, index floor(k * n / NLOGS).

GT camera-to-world = city_SE3_egovehicle (map-based localisation; translation interpolated linearly, rotation by slerp
to the image timestamp) @ egovehicle_SE3_sensor, re-expressed relative to the first used frame (rigid; metrics are
invariant). Every 2nd image (10 Hz) of the whole log is kept. Images are undistorted onto the same pinhole K, the central
4:3 band (1550 x 1162) is cut out and resized to 640x480; intrinsics follow.

Depth = the LiDAR sweep nearest in time (ego frame at the sweep timestamp), moved through the city frame into the camera
at the image timestamp, projected with the pinhole K (z-buffer), sparse, in mm (> 80 m dropped).

Output per frame: frame-XXXXXX.color.png, .depth.png (uint16 mm), .pose.txt (4x4 camera-to-world); intrinsics.txt;
source_frames.txt (image timestamps); log_id.txt; `done`.
"""
import io
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

BASE = "https://s3.amazonaws.com/argoverse/"
SPLIT = "datasets/av2/sensor/val/"
CAM = "ring_front_center"
NLOGS = 24
HDR = {"User-Agent": "Mozilla/5.0"}
_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def _get(url, tries=6):
    req = urllib.request.Request(url, headers=HDR)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def _list(prefix, delimiter=None):
    """(keys, common prefixes) under prefix, all pages"""
    keys, prefs, token = [], [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if delimiter:
            q["delimiter"] = delimiter
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(_get(BASE + "?" + urllib.parse.urlencode(q)))
        keys += [e.findtext(f"{_NS}Key") for e in root.iter(f"{_NS}Contents")]
        prefs += [e.findtext(f"{_NS}Prefix") for e in root.iter(f"{_NS}CommonPrefixes")]
        if root.findtext(f"{_NS}IsTruncated") != "true":
            return keys, prefs
        token = root.findtext(f"{_NS}NextContinuationToken")


def logs():
    _, prefs = _list(SPLIT, "/")
    ids = sorted(p[len(SPLIT):].strip("/") for p in prefs)
    assert len(ids) >= NLOGS and all(len(i) == 36 for i in ids), len(ids)
    return ids


def pick(k, ids):
    return ids[int(k) * len(ids) // NLOGS]


def _feather(key):
    import pyarrow.feather as pf
    return pf.read_table(io.BytesIO(_get(BASE + key))).to_pandas()


def quat2rot(q):
    """[n, 4] scalar-first unit quaternions -> [n, 3, 3]"""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def _se3(q, t):
    T = np.tile(np.eye(4), (len(q), 1, 1))
    T[:, :3, :3] = quat2rot(q)
    T[:, :3, 3] = t
    return T


def interp_pose(ts, q, t, tq):
    """city_SE3_egovehicle at the query times tq: linear translation, slerp rotation (sign-aligned quaternions)"""
    i = np.clip(np.searchsorted(ts, tq) - 1, 0, len(ts) - 2)
    a = np.clip((tq - ts[i]) / (ts[i + 1] - ts[i]), 0, 1)
    q0, q1 = q[i], q[i + 1].copy()
    q1[(q0 * q1).sum(1) < 0] *= -1
    d = np.clip((q0 * q1).sum(1), -1, 1)
    th = np.arccos(d)
    s = np.sin(th)
    small = s < 1e-8
    w0 = np.where(small, 1 - a, np.sin((1 - a) * th) / np.where(small, 1, s))
    w1 = np.where(small, a, np.sin(a * th) / np.where(small, 1, s))
    return _se3(w0[:, None] * q0 + w1[:, None] * q1, (1 - a)[:, None] * t[i] + a[:, None] * t[i + 1])


def project(xyz_cam, K, box, size=(640, 480), zmax=80.0):
    """camera points [n, 3] -> sparse depth (m) on the cropped, resized grid (z-buffer)"""
    x0, y0, x1, y1 = box
    W, H = size
    z = xyz_cam[:, 2]
    ok = z > 0.5
    p = xyz_cam[ok] @ K.T
    z = z[ok]
    u = np.floor((p[:, 0] / z - x0) * W / (x1 - x0)).astype(int)
    v = np.floor((p[:, 1] / z - y0) * H / (y1 - y0)).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z < zmax)
    D = np.full((H, W), np.inf)
    np.minimum.at(D, (v[ok], u[ok]), z[ok])
    D[~np.isfinite(D)] = 0
    return D


def download(k, root, workers=8):
    k = int(k)
    if not 0 <= k < NLOGS:
        raise ValueError(f"av2:<k> needs 0 <= k < {NLOGS}")
    out = Path(root) / "av2" / f"log{k:02d}" / "seq-01"
    if (out / "done").exists():
        return out
    return prepare(pick(k, logs()), out, f"av2:{k}", workers)


def prepare(lid, out, tag, workers=8):
    """one validation log (by id) -> out in the 7-Scenes layout"""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    out = Path(out)
    pre = f"{SPLIT}{lid}/"
    print(f"[tfvggt] {tag}: log {lid}: reading the public bucket (selected files only)", flush=True)
    cal = _feather(pre + "calibration/intrinsics.feather").set_index("sensor_name").loc[CAM]
    ext = _feather(pre + "calibration/egovehicle_SE3_sensor.feather").set_index("sensor_name").loc[CAM]
    ego = _feather(pre + "city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    ets = ego["timestamp_ns"].values.astype(np.int64)
    eq, et = ego[["qw", "qx", "qy", "qz"]].values, ego[["tx_m", "ty_m", "tz_m"]].values
    ego_cam = _se3(ext[["qw", "qx", "qy", "qz"]].values[None].astype(float), ext[["tx_m", "ty_m", "tz_m"]].values[None])[0]
    imgs, _ = _list(pre + f"sensors/cameras/{CAM}/")
    imgs = sorted(imgs, key=lambda s: int(Path(s).stem))[::2]
    its = np.array([int(Path(s).stem) for s in imgs], np.int64)
    keep = (its >= ets[0]) & (its <= ets[-1])
    imgs, its = [s for s, o in zip(imgs, keep) if o], its[keep]
    lids, _ = _list(pre + "sensors/lidar/")
    lts = np.array(sorted(int(Path(s).stem) for s in lids), np.int64)
    Wc, Hc = int(cal["width_px"]), int(cal["height_px"])
    K = np.array([[cal["fx_px"], 0, cal["cx_px"]], [0, cal["fy_px"], cal["cy_px"]], [0, 0, 1]], float)
    dist = np.array([cal["k1"], cal["k2"], 0, 0, cal["k3"]], float)
    w, h = (round(Hc * 4 / 3), Hc) if Wc * 3 >= Hc * 4 else (Wc, round(Wc * 3 / 4))
    x0, y0 = (Wc - w) // 2, (Hc - h) // 2
    box = (x0, y0, x0 + w, y0 + h)
    city_ego = interp_pose(ets, eq, et, its)
    c2w_city = city_ego @ ego_cam
    ref = np.linalg.inv(c2w_city[0])
    out.mkdir(parents=True, exist_ok=True)

    def one(j):
        stem = out / f"frame-{j:06d}"
        img = cv2.imdecode(np.frombuffer(_get(BASE + imgs[j]), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[:2] == (Hc, Wc), img.shape
        und = cv2.undistort(img, K, dist)[y0:y0 + h, x0:x0 + w]
        Image.fromarray(cv2.cvtColor(und, cv2.COLOR_BGR2RGB)).resize((640, 480), Image.BILINEAR).save(f"{stem}.color.png")
        li = int(np.argmin(np.abs(lts - its[j])))
        D = np.zeros((480, 640))
        if abs(int(lts[li]) - int(its[j])) <= 60_000_000:
            pts = _feather(pre + f"sensors/lidar/{lts[li]}.feather")[["x", "y", "z"]].values.astype(float)
            city_ego_l = interp_pose(ets, eq, et, lts[li:li + 1])[0]
            T = np.linalg.inv(c2w_city[j]) @ city_ego_l
            D = project(pts @ T[:3, :3].T + T[:3, 3], K, box)
        Image.fromarray(np.round(D * 1000).clip(0, 65535).astype(np.uint16)).save(f"{stem}.depth.png")
        np.savetxt(f"{stem}.pose.txt", ref @ c2w_city[j])

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(len(imgs))))
    sx, sy = 640 / w, 480 / h
    (out / "intrinsics.txt").write_text(f"{K[0, 0] * sx} {K[1, 1] * sy} {(K[0, 2] - x0) * sx} {(K[1, 2] - y0) * sy}")
    (out / "source_frames.txt").write_text(" ".join(map(str, its)))
    (out / "log_id.txt").write_text(lid)
    (out / "done").touch()
    path = np.linalg.norm(np.diff(c2w_city[:, :3, 3], axis=0), axis=1).sum()
    print(f"[tfvggt] {tag}: {len(imgs)} frames (10 Hz), path {path:.0f} m, {Wc}x{Hc} undistorted, crop {w}x{h}",
          flush=True)
    return out
