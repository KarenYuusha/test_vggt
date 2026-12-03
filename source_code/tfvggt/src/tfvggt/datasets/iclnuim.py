"""ICL-NUIM (Handa et al., ICRA'14; https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html): synthetic RGB-D sequences
along hand-held-like trajectories in two scenes, living room (kt0-kt3) and office (kt0-kt3), 640x480, TUM-compatible
release (*_frei_png.tar.gz; depth / 5000 m) with ground truth in TUM format (*.gt.freiburg: "i tx ty tz qx qy qz qw").
Converted to the 7-Scenes layout. Spec icl:<living|office><k>, e.g. icl:living0, icl:office3.

Ground-truth frame: the scenes were rendered with a y-up camera (published fy = -480), so the TUM-format poses are
conjugated by F = diag(1, -1, 1): camera-to-world = F T F, image i <-> ground-truth row with timestamp i (image 0
has none). Checked without any model: depth reprojected between frames agrees within 5% on 99.0-100% of the pixels
(office kt3, living room kt1) with this convention, 55-99% with the file poses as they are; timestamp i + 1 is
slightly worse (99.0-99.7%).

The archives are tar.gz (0.36-0.71 GB), so each is streamed once and only the selected frames are kept. A sequence =
NFRAMES frames spread evenly over the frames with ground truth. Output per frame: frame-XXXXXX.color.png, .depth.png
(uint16 mm), .pose.txt (4x4 camera-to-world); intrinsics.txt (481.2 480 319.5 239.5); source_frames.txt; `done`.
"""
import io
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from tfvggt.datasets.tum import quat_to_c2w

BASE = "https://www.doc.ic.ac.uk/~ahanda/"
SEQS = tuple(f"{s}{k}" for s in ("living", "office") for k in range(4))
NFRAMES = 200
INTR = (481.20, 480.0, 319.5, 239.5)
F = np.diag([1.0, -1, 1, 1])
HDR = {"User-Agent": "Mozilla/5.0"}


def _urls(name):
    k = int(name[-1])
    if name.startswith("living"):
        return f"{BASE}living_room_traj{k}_frei_png.tar.gz", f"{BASE}VaFRIC/livingRoom{k}.gt.freiburg"
    return f"{BASE}traj{k}_frei_png.tar.gz", f"{BASE}VaFRIC/traj{k}.gt.freiburg"


def _get(url, timeout=120):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=timeout) as r:
                return r.read()
        except OSError:
            if attempt == 5:
                raise
            time.sleep(min(30 * 2 ** attempt, 600))


def download(name, root):
    if name not in SEQS:
        raise ValueError(f"unknown ICL-NUIM sequence {name!r}: one of {', '.join(SEQS)}")
    out = Path(root) / "icl" / name / "seq-01"
    if (out / "done").exists():
        return out
    url, gurl = _urls(name)
    g = np.array([[float(x) for x in ln.split()] for ln in _get(gurl).decode().splitlines() if ln.strip()])
    pose = {int(round(r[0])): F @ quat_to_c2w(r[1:4], r[4:8]) @ F for r in g}
    ids = sorted(pose)
    pick = [ids[j] for j in np.unique(np.linspace(0, len(ids) - 1, NFRAMES).round().astype(int))]
    slot = {i: k for k, i in enumerate(pick)}
    out.mkdir(parents=True, exist_ok=True)
    print(f"[tfvggt] icl:{name}: streaming {url} ({len(pick)} of {len(ids)} frames with ground truth)", flush=True)
    for attempt in range(5):
        got = set()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=300) as r:
                tf = tarfile.open(fileobj=r, mode="r|gz")
                for m in tf:
                    parts = m.name.split("/")
                    if len(parts) < 2 or parts[-2] not in ("rgb", "depth") or not parts[-1].endswith(".png"):
                        continue
                    i = int(parts[-1][:-4])
                    if i not in slot:
                        continue
                    stem = out / f"frame-{slot[i]:06d}"
                    data = tf.extractfile(m).read()
                    if parts[-2] == "rgb":
                        img = Image.open(io.BytesIO(data)).convert("RGB")
                        assert img.size == (640, 480), img.size
                        img.save(f"{stem}.color.png")
                    else:
                        D = np.asarray(Image.open(io.BytesIO(data)), dtype=np.float32) / 5.0  # 1/5000 m -> mm
                        Image.fromarray(np.round(D).clip(0, 65535).astype(np.uint16)).save(f"{stem}.depth.png")
                    got.add((parts[-2], i))
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(min(30 * 2 ** attempt, 600))
    miss = [i for i in pick if ("rgb", i) not in got or ("depth", i) not in got]
    assert not miss, f"icl:{name}: frames missing from the archive: {miss[:10]}"
    for i, k in slot.items():
        np.savetxt(out / f"frame-{k:06d}.pose.txt", pose[i])
    (out / "intrinsics.txt").write_text(" ".join(map(str, INTR)))
    (out / "source_frames.txt").write_text(" ".join(map(str, pick)))
    (out / "done").touch()
    print(f"[tfvggt] icl:{name}: {len(pick)} of {len(ids)} frames with ground truth", flush=True)
    return out
