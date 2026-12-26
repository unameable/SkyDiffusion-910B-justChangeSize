"""Retrain V6.4 correction heads on a newly trained front end.

Run from the project root:
    python retrain_heads.py --checkpoint RUN/front.pt --out RUN/heads --from-raw

The six camera / image arrays and ground-truth labels come from the WHU
files (--from-raw) or the original cache. Predictions and correction heads
are recomputed for the supplied front end.
"""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path[:0] = [str(ROOT / "skydiffusion-main"),
                str(RESULTS / "gs_move_design_20261214"),
                str(RESULTS / "gs_up_refine_20261214")]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch
import frozen_bev
import guard
import heads
import labels
import move_features
import predict
import rays
import risk_data
from bev.dataset import WHUOMVSDataset, safe_relative
from bev.resolution import NATIVE_HW, LEGACY_HW, checkpoint_hw
from geometry import D, OLD, SHIFTS, files, render, select


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_frames(records, used):
    frames = set()
    for record in records:
        for frame in [record["target"], *record["sources"]]:
            frames.add((record["area"], "id", frame["id"]))
            frames.add((record["area"], "name", safe_relative(frame["name"])))
    if frames & used:
        raise ValueError("Frame shared by training and calibration")
    used.update(frames)


def splits():
    parts, used = {}, set()
    for name in ("train", "holdout"):
        paths = files(name)
        records = json.loads((OLD / f"{name}_ids.json").read_bytes())
        if sorted(r["sample_id"] for r in records) != [p.stem for p in paths]:
            raise ValueError(f"Input cache disagrees with {name} manifest")
        _check_frames(records, used)
        for p in paths:
            label = p.with_name(p.stem + "_label.npz")
            if not label.is_file():
                raise FileNotFoundError(label)
        parts[name] = paths
    return parts["train"], parts["holdout"]


def training_indices(records, split, head_samples, seed, smoke=False):
    """Choose a deterministic, area-balanced subset only after checking all frames."""
    total = len(records)
    if head_samples is not None and not 0 <= head_samples <= total:
        raise ValueError(f"--head-samples must be between 0 and {total}")
    order = sorted(range(total), key=lambda i: records[i]["sample_id"])
    if smoke:
        if total < 2:
            raise ValueError("A smoke run requires two training scenes")
        # Prefer the original smoke pair if both belong to this training split.
        from bev.paths import train_manifest
        small = json.loads(train_manifest("small").read_bytes())["samples"]
        pair = sorted(r["sample_id"] for r in small)[1:3]
        lookup = {r["sample_id"]: i for i, r in enumerate(records)}
        if len(pair) == 2 and all(sid in lookup for sid in pair):
            return [lookup[sid] for sid in pair]
        return order[:2]

    if head_samples is None:
        head_samples = min(128, total) if split == "large" else total
    if head_samples in (0, total):
        return order
    groups = {}
    for i in order:
        groups.setdefault(records[i]["area"], []).append(i)
    rng = random.Random(seed)
    pools = list(groups.values())
    for pool in pools:
        rng.shuffle(pool)
    rng.shuffle(pools)
    chosen = []
    while len(chosen) < head_samples:
        for pool in pools:
            if pool:
                chosen.append(pool.pop())
            if len(chosen) == head_samples:
                break
    return sorted(chosen, key=lambda i: records[i]["sample_id"])


@dataclass(frozen=True)
class RawScene:
    dataset: WHUOMVSDataset
    index: int

    @property
    def stem(self):
        return self.dataset.samples[self.index]["sample_id"]

    def truth(self, hw):
        from tools.bev_matching_visibility import load_matching_truth
        gt, valid, _ = load_matching_truth(self.dataset, self.index, hw)
        return gt.numpy(), valid.numpy()


def full_truth(path):
    if isinstance(path, RawScene):
        gt, valid = path.truth(path.dataset.image_hw)
        gt = gt.astype(float).ravel()
        return gt, valid.ravel() & (gt >= 700) & (gt <= 850)
    return labels.truth(path)


def raw_splits(smoke=False, *, split="small", head_samples=None, seed=14, image_hw=NATIVE_HW):
    """Keep only references. Read raw pixels and labels for one scene at a time."""
    from bev.paths import SPLITS, WHU_ROOT, train_manifest

    parts, used = {}, set()
    for name, manifest in (("train", train_manifest(split)), ("holdout", SPLITS / "holdout_manifest.json")):
        ds = WHUOMVSDataset(WHU_ROOT / "train/train", manifest,
                            "train", include_supervision=False, image_hw=image_hw, num_views=3)
        _check_frames(ds.samples, used)
        ids = [s["sample_id"] for s in ds.samples]
        count = 16 if name == "holdout" else (48 if split == "small" else len(ds))
        if len(ds) != count or len(set(ids)) != count:
            raise ValueError(f"Expected {count} distinct WHU scenes in {name}")
        for rec in ds.samples:
            if rec["sample_id"] != f"{rec['area']}_{int(rec['target']['id'])}":
                raise ValueError(f"Unexpected WHU scene ID in {name}")
        parts[name] = ds

    chosen = training_indices(parts["train"].samples, split, head_samples, seed, smoke)
    calibration = parts["holdout"].samples
    holdout = sorted(range(len(calibration)), key=lambda i: calibration[i]["sample_id"])
    if smoke:
        holdout = holdout[:1]
    print(f"Correction scenes: {len(chosen)}/{len(parts['train'])} train, {len(holdout)} calibration",
          flush=True)
    return ([RawScene(parts["train"], i) for i in chosen],
            [RawScene(parts["holdout"], i) for i in holdout])


@contextmanager
def input_splits(from_raw, smoke, **options):
    if from_raw:
        yield raw_splits(smoke, **options)
    else:
        train, holdout = splits()
        yield (train[1:3], holdout[:1]) if smoke else (train, holdout)


def regenerate(path, device):
    if isinstance(path, RawScene):
        inputs = path.dataset[path.index]["inputs"]
        return frozen_bev.export_scene(inputs, device, image_hw=path.dataset.image_hw)
    with np.load(path, allow_pickle=False) as source:
        inputs = {key: source[key] for key in frozen_bev.SHAPES}
    return frozen_bev.export_scene(inputs, device)


def collect(d, path, head_points=0, seed=14):
    ids, pix = select(d)
    if not len(ids):
        return None
    if head_points and len(ids) > head_points:
        # Use no ground truth to select candidates. Keep the original ID order.
        chosen = sorted(random.Random(f"{seed}/{path.stem}").sample(range(len(ids)), head_points))
        ids, pix = ids[chosen], pix[chosen]
    raw, valid, x = move_features.extract(d, ids, pix, SHIFTS, paired=True)
    gt, ok = full_truth(path)
    error, count = labels.local_mae(d, ids, gt, ok)
    keep = (count > 0) & valid[:, 1:].any(1)
    best = np.argmin(np.where(valid, error, np.inf), axis=1)
    # Representatives come from 2x2 blocks, one per native height grid cell.
    y, col = np.divmod(pix, d["target_hw"][1])
    q = (y // 2, col // 2)
    if isinstance(path, RawScene):
        low, mask = path.truth(d["h"].shape[-2:])
    else:
        with np.load(path.with_name(path.stem + "_label.npz")) as lab:
            low, mask = lab["gt"], lab["valid"]
    sign = risk_data.real_labels(d["h"][:, q[0], q[1]], low[q], mask[q])
    labeled = sign != 2
    result = dict(x=x[keep], valid=valid[keep],
                  gain=(error[keep, :1] - error[keep]).astype(np.float32),
                  best=np.sign(SHIFTS[best[keep]]), sign=sign[labeled],
                  real=raw[labeled, 0])

    # Match the archived risk_data.build_scene criterion, always recomputing
    # linked shifts for the new Gaussian centers and visibility order.
    extra = risk_data.double_rays(d)
    height = d["centers"][ids, 2].astype(float)
    origin = float(d["target_c2w"][2, 3])
    before_error = abs(height - gt[pix])
    pairs = []
    for direction in (-1, 1):
        ratio = 1 + direction * D / (750 - origin)
        shifted = origin + ratio * (height - origin)
        gap = before_error - abs(shifted - gt[pix])
        exact = before_error - abs(height + direction * D - gt[pix])
        use = ok[pix] & (abs(gap) >= .5) & (gap * exact > 0) & (shifted >= 700) & (shifted <= 850)
        if not use.any():
            continue
        masks = risk_data.linked(d, extra, ids[use], ratio, ray_queries=True)
        shifted_x = rays.features(d, ids[use], pix[use], ratio, masks)
        original = raw[use, 0]
        wins = gap[use] > 0
        pairs.append((np.where(wins[:, None], shifted_x, original),
                      np.where(wins[:, None], original, shifted_x),
                      direction * wins))
    if pairs:
        result.update({key: np.concatenate(group)
                       for key, group in zip(("good", "bad", "action"), zip(*pairs))})
    return result


def training_data(paths, device, scratch=None, *, head_points=0, seed=14):
    rows = []
    layout = {}
    for i, path in enumerate(paths, 1):
        row = collect(regenerate(path, device), path, head_points, seed)
        if row is not None:
            if scratch is None:
                rows.append(row)
            else:
                # Append each scene once. Fit samples rows from the mapped files,
                # without keeping a second full copy of all paired features.
                for key, array in row.items():
                    if not np.isfinite(array).all():
                        raise RuntimeError(f"Nonfinite {key} in {path.stem}")
                    if not len(array):
                        continue
                    spec = (array.dtype, array.shape[1:])
                    if layout.setdefault(key, spec) != spec:
                        raise ValueError(f"Inconsistent {key} shape or dtype for {path.stem}")
                    with (scratch / key).open("ab") as stream:
                        array.tofile(stream)
        print(f"Rebuilt training scene {i}/{len(paths)} {path.stem}", flush=True)
    if scratch is not None:
        if set(layout) != {"x", "valid", "gain", "best", "sign", "real", "action", "good", "bad"}:
            raise RuntimeError("Incomplete correction training data on the rebuilt surfaces")
        return {key: np.memmap(scratch / key, dtype=dt, mode="r+").reshape((-1,) + shape)
                for key, (dt, shape) in layout.items()}
    if not rows or not any("action" in row for row in rows):
        raise RuntimeError("No valid paired training examples on the rebuilt surfaces")
    data = {k: np.concatenate([r[k] for r in rows if k in r])
            for k in set().union(*(r.keys() for r in rows))}
    if any(not len(a) or not np.isfinite(a).all() for a in data.values()):
        raise RuntimeError("Empty or nonfinite inputs for a correction head")
    return data


def _chunked_stats(net, values, mask=None):
    """Merge population moments exactly as Head.stats, with bounded temporary arrays."""
    count = 0
    mean = torch.zeros_like(net.mean, dtype=torch.float64)
    m2 = torch.zeros_like(mean)
    for start in range(0, len(values), 4096):
        block = values[start:start + 4096]
        if mask is not None:
            block = block[mask[start:start + 4096]]
        if not len(block):
            continue
        variance, center = torch.var_mean(block.double(), dim=0, unbiased=False)
        delta = center - mean
        n = count + len(block)
        m2 += variance * len(block) + delta.square() * (count * len(block) / n)
        mean += delta * (len(block) / n)
        count = n
    if not count:
        raise RuntimeError("No valid observations for head normalization")
    net.mean.copy_(mean.float())
    net.std.copy_((m2 / count).sqrt().float().clamp_min(.001))


def fit(data, out, steps):
    torch.manual_seed(heads.SEED)
    rng = np.random.default_rng(heads.SEED)
    risk, move = heads.Head(52), heads.Head(105)
    raw, good, bad, x, valid, gain = (torch.from_numpy(data[k])
                                     for k in ("real", "good", "bad", "x", "valid", "gain"))
    y = torch.from_numpy(data["sign"] != 0).float()
    if isinstance(data["x"], np.memmap):
        _chunked_stats(risk, raw)
        _chunked_stats(move, x[:, 1:], valid[:, 1:])
    else:
        risk.stats(raw)
        move.stats(x[:, 1:][valid[:, 1:]])
    groups = {k: [np.flatnonzero(data[k] == v) for v in (0, 1, -1)]
              for k in ("sign", "action", "best")}

    def draw(key, counts):
        # New surfaces can have no examples of one direction, especially in smoke tests.
        return np.concatenate([rng.choice(pool, n) for pool, n in zip(groups[key], counts) if len(pool)])

    with (out / "loss.csv").open("x", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(("head", "step", "loss"))
        for name, net, nsteps in zip(("risk", "gain"), (risk, move), steps):
            optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
            initial = [p.detach().clone() for p in net.parameters()]
            for step in range(1, nsteps + 1):
                if net is risk:
                    i, j = draw("sign", (64, 32, 32)), draw("action", (32, 16, 16))
                    swap = torch.from_numpy(rng.random(len(j)) < .5)
                    loss = heads.risk_loss(net, raw[i], y[i], good[j], bad[j], swap)
                else:
                    i = draw("best", (64, 64, 64))
                    loss = heads.gain_loss(net, x[i], valid[i], gain[i])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{name} loss diverged")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                writer.writerow((name, step, loss.item()))
            if not all(torch.isfinite(p).all() and not torch.equal(p, old)
                       for p, old in zip(net.parameters(), initial)):
                raise RuntimeError(f"Invalid or unchanged parameter tensor in {name} head")
            print(f"Trained {name} head, {nsteps} updates, last loss {loss.item():.6f}", flush=True)
    # Save in the archived loader's format, never using its default destination.
    model = out / "bidirectional.npz"
    parameters = {f"{prefix}_{k}": v.numpy() for prefix, net in (("risk", risk), ("gain", move))
                  for k, v in net.state_dict().items()}
    with model.open("xb") as f:
        np.savez(f, shifts=SHIFTS, seed=heads.SEED, **parameters)
    bank = heads.load_heads(model)
    np.testing.assert_array_equal(bank[0].predict(raw[:16]), risk.predict(raw[:16]))
    np.testing.assert_array_equal(bank[1].predict(x[:16]), move.predict(x[:16]))
    return bank, {k: list(map(len, g)) for k, g in groups.items()}


def calibrate(paths, bank, device, out):
    grid = [0., .01, .025, .05, .1, .2, .4]
    rows = []
    moved = np.zeros(len(grid), dtype=int)
    for i, path in enumerate(paths, 1):
        d = regenerate(path, device)
        trials = predict.propose(d, bank)
        gt, ok = full_truth(path)
        before = render(d, np.zeros(len(d["z"])))
        ok &= before["ids"].ravel() >= 0
        if not ok.any():
            raise ValueError(f"No valid calibration pixels at {path.stem}")
        def mae(frame):
            return float(np.abs(frame["height"].ravel()[ok] - gt[ok]).mean())
        errors = []
        for j, t in enumerate(grid):
            delta = predict.decide(d, trials, "seven", t)
            moved[j] += np.count_nonzero(delta)
            errors.append(mae(render(d, delta)))
        rows.append(dict(scene=path.stem, stay=mae(before), mae=errors))
        print(f"Calibrated {i}/{len(paths)} {path.stem}", flush=True)
    means = np.mean([r["mae"] for r in rows], axis=0)
    tau = grid[means.argmin()]
    # Check guard and RGB fusion on the last calibration example. Pass every
    # artifact explicitly to avoid the archived default threshold and weights.
    deltas, _ = guard.policies(d, trials, tau)
    corrected = render(d, deltas[3])
    image = frozen_bev.fuse(d, corrected["rgb"], device)
    if image.shape != (3, *d["target_hw"]) or not np.isfinite(image).all():
        raise RuntimeError("Invalid post-correction RGB")
    predict.png(out / "guard.png", image)
    return dict(tau=tau, grid=grid, mean=means.tolist(), moved=moved.tolist(),
                stay=float(np.mean([r["stay"] for r in rows])), scenes=rows,
                preview_scene=rows[-1]["scene"])


def main():
    from bev.runtime import add_device_argument, configure_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    add_device_argument(parser)
    parser.add_argument("--from-raw", action="store_true",
                        help="Read WHU training and calibration scenes directly from the original data")
    parser.add_argument("--split", choices=("small", "large"), default="small")
    parser.add_argument("--head-samples", type=int,
                        help="Area-balanced correction scenes, 0 for all (default: small all, large up to 128)")
    parser.add_argument("--seed", type=int, default=14, help="Seed for selecting correction scenes")
    parser.add_argument("--head-points", type=int, help="Training points per scene (native 4608, 0: all)")
    parser.add_argument("--smoke", action="store_true", help="Use two training scenes and one calibration scene")
    args = parser.parse_args()
    if not args.from_raw and (args.split != "small" or args.head_samples is not None):
        parser.error("--split large and --head-samples require --from-raw")
    if args.head_samples is not None and args.head_samples < 0:
        parser.error("--head-samples must be nonnegative")
    args.image_hw = checkpoint_hw(args.checkpoint)
    if args.image_hw != LEGACY_HW and not args.from_raw:
        parser.error("Use --from-raw for native WHU checkpoints")
    if args.head_points is None:
        args.head_points = 4608 if args.image_hw == NATIVE_HW else 0
    if args.head_points < 0:
        parser.error("--head-points must be nonnegative")
    configure_device(parser, args.device)
    with input_splits(args.from_raw, args.smoke, split=args.split, head_samples=args.head_samples,
                      seed=args.seed, image_hw=args.image_hw) as (train, holdout):
        run(args, train, holdout)


def run(args, train, holdout):
    from train_v64 import load_for_inference
    steps = (2, 2) if args.smoke else (400, 1200)
    digest = sha256(args.checkpoint)
    front = load_for_inference(args.checkpoint, args.device).eval().requires_grad_(False)
    # This CLI runs as its own process. Redirect both frozen bridge loaders so
    # scene export and fusion use exactly the same new checkpoint.
    frozen_bev._front_end = frozen_bev._blend = lambda device: front
    args.out.mkdir(parents=True, exist_ok=False)
    sampling = dict(head_points=args.head_points, seed=args.seed)
    if len(train) > 48 or args.image_hw == NATIVE_HW:
        with TemporaryDirectory(prefix="whu_features_") as tmp:
            data = training_data(train, args.device, Path(tmp), **sampling)
            bank, counts = fit(data, args.out, steps)
            del data
    else:
        bank, counts = fit(training_data(train, args.device, **sampling), args.out, steps)
    stamp = dict(sha256=sha256(args.out / "bidirectional.npz"), front_sha256=digest,
                 smoke=args.smoke, image_hw=args.image_hw)
    info = dict(**stamp, steps=steps, seed=heads.SEED, counts_zero_up_down=counts, from_raw=args.from_raw,
                split=args.split, selection_seed=args.seed, head_samples=len(train), head_points=args.head_points,
                holdout_ids=[p.stem for p in holdout],
                train_ids=[p.stem for p in train], params=[sum(p.numel() for p in net.parameters()) for net in bank])
    (args.out / "fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    policy = calibrate(holdout, bank, args.device, args.out)
    (args.out / "policy.json").write_text(json.dumps(dict(**stamp, **policy), indent=2, allow_nan=False), encoding="utf-8")
    print(f"PASS: correction heads, calibrated tau={policy['tau']}, guard and fusion at {args.out}")


if __name__ == "__main__":
    main()
