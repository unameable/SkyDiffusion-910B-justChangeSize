"""Prepare a self-contained V6.4 scratch-training folder, without old runs or weights.

    python pack_v64.py --whu-root PATH_TO_WHU_OMVS --out NEW_DIRECTORY
    python pack_v64.py --check

Explicit CLI paths use the current working directory. A relative WHU_ROOT environment
variable is resolved from the inner skydiffusion-main directory, as in training.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parent
PROJECT = Path("skydiffusion-main")
DATA = PROJECT / "datasets/WHU_OMVS"
SPLITS = PROJECT / "data_splits/source_depth_spatial_20261118"
VALIDATION = PROJECT / "data_splits/geometry_validation_20_20261020/manifest.json"
REPLICA = Path("results/gs_pair_rank_20261214/replica/replica2.json")
LARGE = PROJECT / "data_splits/whu_large/train_manifest.json"
sys.path.insert(0, str(ROOT / PROJECT))
from bev.data_options import DEFAULT_SPLIT, validate_training_split


def source_files():
    # Allowlist the entry points and archived Python modules actually used by V6.4.
    for name in ("ASCEND_910B.md", ".env.example", "pack_v64.py", "predict_v64.py",
                 "retrain_heads.py", "train_910b.py"):
        yield Path(name)
    for name in ("LICENSE", "environment-910b.yml", "requirements-910b.txt", "train_v64.py",
                 "configs/v64_scratch.json", "configs/dav2-small/config.json",
                 "configs/dav2-small/preprocessor_config.json", "tools/bev_matching_visibility.py",
                 "tools/check_910b.py", "tools/build_whu_large.py",
                 "tests/test_heads_sampling.py", "tests/test_training_data.py",
                 "tests/test_depth_supervision.py", "tests/test_split_defaults.py",
                 "tests/test_mask_preflight.py",
                 "tests/test_native_matching.py", "tests/test_native_gaussian.py",
                 "tests/test_candidate_geometry.py", "tests/test_depth_candidates.py",
                 "tests/test_npu_geometry.py", "tests/test_npu_parity.py",
                 "tests/test_voxel_index.py", "tests/test_gaussian_composite.py",
                 "tests/test_split_gaussian.py", "tests/test_split_integration.py",
                 "tests/test_native_resolution.py", "tests/test_mv_transformer.py"):
        yield PROJECT / name
    # Keep this list explicit: after a transfer --check must detect missing modules.
    for module in ("__init__", "baseline", "bev_feedback", "bev_proposals", "cost_surface",
                   "dataset", "data_options", "training_data", "depth_feature_inference", "depth_feature_residual", "depth_fusion",
                   "geometry", "guided_voxel_gaussian", "gaussian_composite", "voxel_index",
                   "height", "height_consistency",
                   "local_reliability", "matching_occlusion", "multiview", "output_blend",
                   "output_blend_model", "paths", "resolution", "runtime", "scratch", "source_depth",
                   "mv_transformer", "residual_encoder", "depth_candidates",
                   "source_depth_data", "source_depth_multiscale", "trainable_depth_features"):
        yield PROJECT / "bev" / f"{module}.py"
    for module in ("cost_surface", "feedback", "multiview", "proposals", "scratch"):
        yield PROJECT / "tests" / f"test_bev_{module}.py"
    for module in ("frozen_bev", "geometry", "heads", "labels", "move_features", "predict", "risk_data"):
        yield Path("results/gs_move_design_20261214") / f"{module}.py"
    for module in ("common", "evidence", "guard"):
        yield Path("results/gs_up_refine_20261214") / f"{module}.py"
    yield Path("results/gs_order_learning_20261214/rays.py")
    yield LARGE
    yield LARGE.with_name("report.json")


def frames(manifest, count, train, *, legacy_depth=False):
    spec = json.loads((ROOT / manifest).read_bytes())
    samples = spec["samples"]
    expected_split = "train" if train else "val"
    ids = {s["sample_id"] for s in samples}
    if spec["split"] != expected_split or len(ids) != count or len(samples) != count:
        raise ValueError(f"Expected {count} distinct {expected_split} samples in {manifest}")
    for sample in samples:
        area = sample["area"]
        if area not in (("area1", "area4", "area5", "area6") if train else ("area2",)):
            raise ValueError(f"Unexpected area in {manifest}: {area}")
        base = Path("train/train" if train else "test/test") / area
        if len(sample["sources"]) < 3:
            raise ValueError(f"Missing source view in {manifest}: {sample['sample_id']}")
        for index, frame in enumerate([*sample["sources"][:3], sample["target"]]):
            raw = frame["name"].replace("\\", "/")
            name = Path(raw)
            if name.anchor or ".." in name.parts or ":" in raw or name.suffix != ".png":
                raise ValueError(f"Invalid WHU frame in {manifest}: {raw}")
            yield base / "cams" / name.with_suffix(".txt")
            # Source-only prediction uses the nadir camera, never its image or depth.
            if index < 3 or manifest != REPLICA:
                yield base / "images" / name
            if train:
                yield base / "depths" / name.with_suffix(".exr")
                # Calibration reads the original EXR labels independently.
                if not legacy_depth and manifest != SPLITS / "holdout_manifest.json":
                    yield base / "masks" / name


def inventory(whu, split=DEFAULT_SPLIT, *, legacy_depth=False):
    files = {path: ROOT / path for path in source_files()}
    # Always start with the public template. Never read local .env credentials.
    files[Path(".env")] = ROOT / ".env.example"
    training = LARGE if split == "large" else SPLITS / "train_manifest.json"
    calibration = SPLITS / "holdout_manifest.json"
    rows = json.loads((ROOT / training).read_bytes())["samples"]
    validate_training_split(rows, json.loads((ROOT / calibration).read_bytes())["samples"], split)
    manifests = [(SPLITS / "train_manifest.json", 48, True),
                 (calibration, 16, True), (VALIDATION, 20, False), (REPLICA, 40, False)]
    if split == "large":
        report = json.loads((ROOT / LARGE.with_name("report.json")).read_bytes())
        manifest_bytes = (ROOT / LARGE).read_bytes().replace(b"\r\n", b"\n")
        if sha256(manifest_bytes).hexdigest() != report["train_manifest_sha256"]:
            raise ValueError("Extended training manifest does not match its report.json")
        manifests.append((LARGE, report["train"], True))
    for manifest, count, train in manifests:
        files[manifest] = ROOT / manifest
        for path in frames(manifest, count, train, legacy_depth=legacy_depth):
            files[DATA / path] = whu / path
    missing = [p for p in dict.fromkeys(files.values()) if not p.is_file() or not p.stat().st_size]
    if missing:
        hint = " Set WHU_ROOT to the full WHU_OMVS folder for --split large." if split == "large" else ""
        masks = [p for p in missing if "masks" in p.parts]
        if masks:
            hint += f" Missing or empty training depth masks: {len(masks)} (e.g. {masks[0]})."
        raise ValueError(f"{len(missing)} missing or empty files.{hint} First 10:\n"
                         + "\n".join(map(str, missing[:10])))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--whu-root", type=Path, help="Directory containing train/train and test/test")
    parser.add_argument("--split", choices=("small", "large"), default=DEFAULT_SPLIT,
                        help="Training manifest to check or copy (default: %(default)s)")
    parser.add_argument("--legacy-depth", action="store_true",
                        help="Check an older run that used only EXR depth labels (requires --check)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New folder to create. Existing destinations are refused.")
    action.add_argument("--check", action="store_true", help="Check the files without copying anything")
    args = parser.parse_args()
    if args.legacy_depth and not args.check:
        parser.error("--legacy-depth is only supported with --check")
    try:
        if args.out is not None and args.out.exists():
            raise FileExistsError(f"Choose a new output directory: {args.out}")
        if args.whu_root is None:
            whu = ROOT / PROJECT / Path(os.getenv("WHU_ROOT") or "datasets/WHU_OMVS").expanduser()
        else:
            whu = args.whu_root.expanduser()
        files = inventory(whu, args.split, legacy_depth=args.legacy_depth)
        count = 48 if args.split == "small" else json.loads((ROOT / LARGE.with_name("report.json")).read_bytes())["train"]
        size = sum(p.stat().st_size for p in files.values())
        print(f"Verified inputs for {len(files)} files ({size / 2**20:.1f} MiB): "
              f"{count} train, 16 holdout, 20 validation, 40 prediction groups.")
        if args.check:
            return
        args.out.mkdir(parents=True, exist_ok=False)
        for relative, src in files.items():
            dst = args.out / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.name == ".env.example":
                # Bash treats CR from Windows checkouts as part of each value.
                dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
            else:
                shutil.copy2(src, dst)
        print(f"Prepared {args.out.resolve()}")
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
