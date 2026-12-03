"""Dataset specs -> sequence folders in the 7-Scenes layout (<root>/<scene>/<seq>/ with a `done` marker).

  tum:<name>             a TUM RGB-D sequence, e.g. tum:fr3_sitting_xyz or tum:fr2_pioneer_slam3
  7scenes:<scene>/<seq>  a 7-Scenes sequence, e.g. 7scenes:office/seq-06
  7scenes:<scene>        the scene's first test sequence
  nrgbd:<scene>          a Neural RGB-D scene (200 frames spread over the valid-pose frames), e.g. nrgbd:kitchen
  eth3d:<name>           an ETH3D SLAM RGB-D training sequence (200 frames with ground truth), e.g. eth3d:sofa_3
  12scenes:<scene>/<room>/<k>  scan k of a Stanford 12-Scenes room (200 frames with a pose), e.g. 12scenes:apt1/kitchen/0
  bonn:<name>            a Bonn RGB-D Dynamic sequence (200 frames with depth and ground truth), e.g. bonn:balloon
  replica:<scene>        a Replica scene as rendered for NICE-SLAM (200 of 2000 frames), e.g. replica:room0
  icl:<living|office><k> an ICL-NUIM sequence (200 frames with ground truth), e.g. icl:living0, icl:office3
  kitti:<seq>/<k>        window k (200 consecutive frames) of a KITTI odometry sequence 00-10, e.g. kitti:00/1
  av2:<k>                log k (0-23) of a rule-fixed subset of the Argoverse 2 Sensor validation split
A sequence that already exists under an attached read-only input (Kaggle datasets in /kaggle/input) or in the data
folder is used as is; otherwise it is downloaded into the data folder.
"""
from pathlib import Path

from tfvggt.paths import data_dir, input_roots


def _find_prepared(scene, seq):
    for base in input_roots():
        for done in base.glob(f"**/{scene}/{seq}/done"):
            return done.parent
    return None


def resolve(spec, root=None):
    """One dataset spec -> the sequence folder (downloading it if needed)."""
    root = Path(root) if root else data_dir()
    kind, _, name = spec.partition(":")
    if kind == "tum":
        from tfvggt.datasets import tum
        tum.lookup(name)  # validate before searching
        return _find_prepared(name, "seq-01") or tum.download(name, root)
    if kind == "7scenes":
        from tfvggt.datasets import sevenscenes
        scene, _, seq = name.partition("/")
        if seq:
            return _find_prepared(scene, seq) or sevenscenes.download(scene, seq, root)
        return sevenscenes.download(scene, 0, root)
    if kind == "nrgbd":
        from tfvggt.datasets import nrgbd
        return _find_prepared(name, "seq-01") or nrgbd.download(name, root)
    if kind == "eth3d":
        from tfvggt.datasets import eth3d
        return _find_prepared(name, "seq-01") or eth3d.download(name, root)
    if kind == "12scenes":
        from tfvggt.datasets import scenes12
        scene, room, k = name.split("/")
        return _find_prepared(f"{scene}-{room}", f"seq-{int(k):02d}") or scenes12.download(scene, room, k, root)
    if kind == "bonn":
        from tfvggt.datasets import bonn
        return _find_prepared(name, "seq-01") or bonn.download(name, root)
    if kind == "replica":
        from tfvggt.datasets import replica
        return _find_prepared(name, "seq-01") or replica.download(name, root)
    if kind == "icl":
        from tfvggt.datasets import iclnuim
        return _find_prepared(name, "seq-01") or iclnuim.download(name, root)
    if kind == "kitti":
        from tfvggt.datasets import kitti
        sq, _, k = name.partition("/")
        return _find_prepared(f"seq{int(sq):02d}", f"seq-{int(k):02d}") or kitti.download(sq, k, root)
    if kind == "av2":
        from tfvggt.datasets import av2
        return _find_prepared(f"log{int(name):02d}", "seq-01") or av2.download(name, root)
    raise ValueError(f"unknown dataset spec {spec!r}: expected tum:, 7scenes:, nrgbd:, eth3d:, 12scenes:, bonn:, "
                     "replica:, icl:, kitti: or av2:")


def sequences_in(folder, scenes=None):
    """Every prepared sequence under a folder laid out as <folder>/<scene>/<seq>/done."""
    seqs = sorted(p.parent for p in Path(folder).resolve().glob("*/*/done"))
    return [s for s in seqs if not scenes or s.parent.name in scenes]
