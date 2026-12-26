"""Shared launcher and trainer options. Keep launch-time checks independent of torch."""
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
from .resolution import RESOLUTIONS

DEFAULT_BATCH_SIZE = 4
DEFAULT_SPLIT = "large"
DEFAULT_COARSE_DEPTH_WEIGHT = 0.5


def add_data_options(parser):
    parser.add_argument("--resolution", choices=tuple(RESOLUTIONS),
                        help="native: original 768x384 (default), legacy: previous 192x96")
    parser.add_argument("--split", choices=("small", "large"),
                        help=f"WHU training manifest (new runs: {DEFAULT_SPLIT}, resume: saved split). "
                             "Use small for the original 48 groups.")
    parser.add_argument("--whu-root", help="Root containing train/train and test/test, relative to inner project or absolute")
    parser.add_argument("--batch-size", type=int,
                        help=f"Groups per update (new runs: {DEFAULT_BATCH_SIZE}, resume: saved batch size)")
    parser.add_argument("--num-workers", "--workers", type=int, help="CPU workers (0 for synchronous reading)")
    parser.add_argument("--prefetch-factor", type=int, help="Queued batches per worker (native: 1, legacy: 2)")
    parser.add_argument("--head-samples", type=int, help="Correction fit budget (small: 48, large: 128, 0: all)")
    parser.add_argument("--head-points", type=int,
                        help="Representative points per correction training scene (native: 4608, 0: all)")


def resolve_data_options(parser, args, resume_dir):
    """A resume may move data or change worker count, but not silently change the experiment."""
    old = {}
    if resume_dir is not None:
        path = Path(resume_dir) / "config.json"
        if not path.is_file():
            parser.error(f"Missing saved run config: {path}")
        old = json.loads(path.read_bytes())["options"]
        # Keep the original supervision and loss scale of existing runs.
        args.use_depth_masks = old.get("use_depth_masks", False)
        args.coarse_depth_weight = old.get("coarse_depth_weight", 0.0)
        # Runs saved before split selection used the original 48 groups.
        for key, fallback in (("split", "small"), ("resolution", "legacy"),
                              ("batch_size", 1), ("head_samples", None), ("head_points", None)):
            previous = old.get(key, fallback)
            supplied = getattr(args, key)
            if supplied is not None and supplied != previous:
                parser.error(f"Resume requires the original {key}={previous}")
            setattr(args, key, previous)
    else:
        args.use_depth_masks = True
        args.coarse_depth_weight = DEFAULT_COARSE_DEPTH_WEIGHT
        if args.split is None:
            args.split = DEFAULT_SPLIT
    args.resolution = args.resolution or "native"
    native = args.resolution == "native"
    if args.batch_size is None:
        args.batch_size = DEFAULT_BATCH_SIZE
    if args.num_workers is None:
        args.num_workers = old.get("num_workers", (1 if native else 2) if args.split == "large" else 0)
    if args.prefetch_factor is None:
        args.prefetch_factor = old.get("prefetch_factor", 1 if native else 2)
    if args.batch_size < 1 or args.prefetch_factor < 1 or args.num_workers < 0:
        parser.error("batch-size and prefetch-factor must be positive; num-workers must be nonnegative")
    if args.head_samples is not None and args.head_samples < 0:
        parser.error("head-samples must be nonnegative")
    if args.head_points is not None and args.head_points < 0:
        parser.error("head-points must be nonnegative")
    if args.whu_root:
        os.environ["WHU_ROOT"] = args.whu_root
    args.whu_root = os.getenv("WHU_ROOT") or "datasets/WHU_OMVS"


def validate_training_split(train, holdout, split):
    """Validate both ID and path disjointness. Nearby training groups may reuse sources."""
    if split == "small" and len(train) != 48:
        raise ValueError("The original WHU split must contain 48 groups")
    if not train or len(holdout) != 16:
        raise ValueError("Expected a nonempty training set and 16 calibration groups")
    blocked = set()
    for part, samples in (("holdout", holdout), ("train", train)):
        seen = set()
        for rec in samples:
            area = rec["area"]
            sid = rec["sample_id"]
            if (area not in ("area1", "area4", "area5", "area6") or len(rec["sources"]) != 3
                    or sid != f"{area}_{int(rec['target']['id'])}" or sid in seen):
                raise ValueError(f"Invalid or duplicate {part} group: {sid}")
            seen.add(sid)
            for frame in [rec["target"], *rec["sources"]]:
                name = PurePosixPath(frame["name"].replace("\\", "/")).as_posix().casefold()
                keys = {(area, "id", int(frame["id"])), (area, "name", name)}
                if part == "holdout":
                    blocked.update(keys)
                elif blocked.intersection(keys):
                    raise ValueError(f"Frame shared by training and calibration: {sid}, {name}")


def split_digest(train, holdout, validation):
    """Ignore JSON indentation and line endings when moving a run between machines."""
    payload = json.dumps([train, holdout, validation], sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()
