"""Expand the WHU three-view training split using the full train/train metadata.

    python tools/build_whu_large.py --whu-root datasets/WHU_OMVS_full --out data_splits/new_split

One fixed triplet per nadir target. Source ranking uses only camera geometry.
The published depth intervals are used separately for a conservative spatial
buffer around the existing calibration split. No images are decoded or copied.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import safe_relative
from bev.paths import PROJECT, SPLITS, WHU_ROOT


AREAS = ("area1", "area4", "area5", "area6")
HEIGHT, WIDTH = 384, 768
PLANE, GAP = 750., 20.
MIN_VIEW, MIN_UNION = .25, .75


def rows(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            yield line.split()


def catalog(root):
    """Camera indices follow image ID order, making ties deterministic."""
    intrinsics = {}
    for row in rows(root / "info/camera_info.txt"):
        if tuple(map(int, row[1:3])) != (WIDTH, HEIGHT):
            raise ValueError(f"Expected {WIDTH}x{HEIGHT} cameras in {root}")
        fx, fy, cx, cy = map(float, row[4:8])
        intrinsics[int(row[0])] = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    data = sorted(rows(root / "info/image_info.txt"), key=lambda row: int(row[0]))
    records = [dict(id=int(r[0]), camera_id=int(r[1]), name=safe_relative(r[16]).as_posix())
               for r in data]
    if (not records or len({r["id"] for r in records}) != len(records)
            or len({r["name"].casefold() for r in records}) != len(records)):
        raise ValueError(f"Missing or duplicate image IDs/names in {root}")
    k = np.array([intrinsics[r["camera_id"]] for r in records])
    pose = np.array([r[2:16] for r in data], dtype=np.float64)
    rotation = pose[:, :9].reshape(-1, 3, 3) @ np.diag([1., -1., -1.])
    if (not np.isfinite(pose).all() or not np.allclose(rotation.transpose(0, 2, 1) @ rotation,
                                                       np.eye(3), atol=2e-3)
            or (pose[:, 12] <= 0).any() or (pose[:, 12] > pose[:, 13]).any()):
        raise ValueError(f"Invalid camera or depth interval in {root}")
    return records, pose[:, 9:12], rotation @ np.linalg.inv(k), pose[:, 12:14]


def boxes(points):
    xy = points[:, :2]
    return np.concatenate([xy.min(2), xy.max(2)], axis=1)


def gap_to_holdout(bounds, held):
    """Minimum distance to any held-out source footprint in the same area."""
    a, b = bounds[:, None], bounds[None, held]
    delta = np.maximum(np.maximum(a[..., :2] - b[..., 2:], b[..., :2] - a[..., 2:]), 0)
    return np.linalg.norm(delta, axis=-1).min(1)


def footprints(centers, rays, intervals):
    corners = np.array([[0, WIDTH-1, 0, WIDTH-1], [0, 0, HEIGHT-1, HEIGHT-1], [1]*4])
    directions = rays @ corners
    origin = centers[:, :, None]
    scale = (PLANE - origin[:, 2:3]) / directions[:, 2:3]
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("A camera does not face the reference plane")
    # Project all eight frustum corners. The depth margin covers rounding of
    # MINDEPTH and MAXDEPTH in image_info.txt. The plane is used only for ranking.
    lo, hi = (intervals + [-.001, .001]).T
    extent = np.concatenate([directions * z[:, None, None] for z in (lo, hi)], axis=2)
    return boxes(origin + directions * scale), boxes(origin + extent)


def choose(target, candidates, points, centers, projection, camera_ids):
    """Greedy 13x7 pose-plane coverage, matching the original WHU selection rule."""
    origins = centers[candidates]
    q = projection[candidates] @ (points - origins[:, :, None])
    x, y, z = q.transpose(1, 0, 2)
    visible = (z > 1e-8) & (x >= 0) & (x < WIDTH * z) & (y >= 0) & (y < HEIGHT * z)
    coverage = visible.mean(1)
    eligible = (coverage >= MIN_VIEW) & (np.linalg.norm(origins - centers[target], axis=1) >= 1.)
    picked, scores, used = [], [], set()
    union = np.zeros(points.shape[1], dtype=bool)
    for _ in range(3):
        if not eligible.any():
            break
        diversity = np.array([cid not in used for cid in camera_ids[candidates]])
        score = (visible & ~union).mean(1) + .25 * coverage + .02 * diversity
        j = np.argmax(np.where(eligible, score, -np.inf))
        picked.append(candidates[j])
        scores.append(float(coverage[j]))
        used.add(camera_ids[candidates[j]])
        union |= visible[j]
        eligible &= np.linalg.norm(origins - origins[j], axis=1) >= 1.
    return picked, scores, float(union.mean())


def build_area(root, previous, calibration):
    records, centers, rays, intervals = catalog(root)
    projection = np.linalg.inv(rays)
    index = {r["id"]: i for i, r in enumerate(records)}
    camera_ids = np.array([r["camera_id"] for r in records])
    plane, bounds = footprints(centers, rays, intervals)
    for sample in previous + calibration:
        for r in [sample["target"], *sample["sources"]]:
            if records[index[r["id"]]] != r:
                raise ValueError(f"Frame disagrees with old {sample['sample_id']} manifest")
    reserved = {index[r["id"]] for s in calibration for r in [s["target"], *s["sources"]]}
    held = [index[r["id"]] for s in calibration for r in s["sources"]]
    gap = gap_to_holdout(bounds, held)
    original = {s["target"]["id"]: s for s in previous}
    sources = (camera_ids != 3)
    targets = np.flatnonzero(camera_ids == 3)
    x, y = np.meshgrid(np.linspace(0, WIDTH-1, 13), np.linspace(0, HEIGHT-1, 7))
    pixels = np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    samples, gaps, unions, dropped = [], [], [], Counter()
    for t in targets:
        if t in reserved:
            dropped["holdout_target"] += 1
            continue
        low_x, low_y, high_x, high_y = plane[t]
        candidates = np.flatnonzero(sources & (plane[:, 0] <= high_x) & (plane[:, 2] >= low_x)
                                    & (plane[:, 1] <= high_y) & (plane[:, 3] >= low_y))
        target = records[t]
        old = original.get(target["id"])
        if old:
            candidates = np.array([index[r["id"]] for r in old["sources"]])
        direction = rays[t] @ pixels
        points = centers[t, :, None] + direction * ((PLANE - centers[t, 2]) / direction[2])
        picked, scores, union = choose(t, candidates, points, centers, projection, camera_ids)
        if len(picked) != 3 or union < MIN_UNION:
            dropped["insufficient_coverage"] += 1
            continue
        if reserved.intersection(picked) or gap[picked].min() < GAP:
            dropped["calibration_buffer"] += 1
            continue
        samples.append(old or dict(sample_id=f"{root.name}_{target['id']}", area=root.name,
                                   target=target, target_hw=[HEIGHT, WIDTH],
                                   sources=[records[j] for j in picked], source_plane_coverage=scores))
        gaps.append(float(gap[picked].min()))
        unions.append(union)
    if not samples or not set(original).issubset(s["target"]["id"] for s in samples):
        raise ValueError(f"Failed to preserve the original training samples in {root.name}")
    check_frame_files(root, samples, calibration)
    return samples, dict(candidates=len(targets), train=len(samples), preserved=len(previous),
                         dropped=dict(dropped), min_source_gap=min(gaps), min_union=min(unions),
                         mean_union=float(np.mean(unions)))


def check_frame_files(root, samples, calibration):
    """All four training views need a depth mask. Calibration keeps its EXR labels."""
    training = {r["name"] for s in samples for r in [s["target"], *s["sources"]]}
    all_frames = training | {r["name"] for s in calibration for r in [s["target"], *s["sources"]]}
    for folder, suffix in (("images", ".png"), ("depths", ".exr"), ("cams", ".txt"),
                           ("masks", ".png")):
        required = training if folder == "masks" else all_frames
        directory = root / folder
        present = {p.relative_to(directory).as_posix() for p in directory.glob("*/*" + suffix)
                   if p.is_file() and p.stat().st_size}
        missing = {Path(name).with_suffix(suffix).as_posix() for name in required} - present
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing in {directory}, e.g. {min(missing)}")


def build(whu):
    previous, calibration = [json.loads((SPLITS / f"{s}_manifest.json").read_bytes())["samples"]
                             for s in ("train", "holdout")]
    if len(previous) != 48 or len(calibration) != 16:
        raise ValueError("Expected the original 48/16 training and calibration manifests")
    samples, areas = [], {}
    for area in AREAS:
        additions, audit = build_area(whu / "train/train" / area,
                                      [r for r in previous if r["area"] == area],
                                      [r for r in calibration if r["area"] == area])
        print(area, audit, flush=True)
        samples.extend(additions)
        areas[area] = audit

    # Audit both source and target IDs and paths in the actual final lists.
    def frames(group, key):
        return {(s["area"], r[key]) for s in group for r in [s["target"], *s["sources"]]}

    shared = frames(samples, "id") & frames(calibration, "id")
    if shared or frames(samples, "name") & frames(calibration, "name"):
        raise ValueError("Frame shared by the expanded training and calibration sets")
    if len({s["sample_id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate training sample ID")
    policy = dict(method="pose_plane_greedy", plane_height=PLANE, grid=[7, 13],
                  min_view=MIN_VIEW, min_union=MIN_UNION, min_center_distance=1.,
                  source_ranking="camera geometry only", preserved=len(previous),
                  calibration_buffer="XY bounds of source camera frusta from published depth intervals",
                  gap=GAP, gap_units="WHU world units")
    manifest = dict(schema_version=1, split="train", selection=policy, samples=samples)
    report = dict(train=len(samples), calibration=len(calibration), areas=areas, selection=policy,
                  shared_calibration_frames=len(shared),
                  notes=["Calibration frames excluded by ID and verified relative filename.",
                         "Depth bounds used only for offline partitioning, never as model inputs.",
                         "Plane coverage ignores occlusion. The buffer applies to source views only.",
                         "Training samples may share sources. Areas 2 and 3 are excluded."])
    return manifest, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whu-root", type=Path, default=WHU_ROOT, help="Root containing train/train")
    parser.add_argument("--out", type=Path, default=PROJECT / "data_splits/whu_large",
                        help="New output directory, never overwrites an existing split")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    manifest, report = build(args.whu_root.expanduser())
    data = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    report["train_manifest_sha256"] = sha256(data).hexdigest()
    args.out.mkdir(parents=True)
    (args.out / "train_manifest.json").write_bytes(data)
    (args.out / "report.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(f"Created {len(manifest['samples'])} groups in {args.out}")


if __name__ == "__main__":
    main()
