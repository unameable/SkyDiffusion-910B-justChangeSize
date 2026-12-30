"""Train the WHU V6.4 front end and fit its matching discrete correction heads."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from bev.data_options import (DEFAULT_COARSE_DEPTH_WEIGHT, add_data_options, resolve_data_options,
                              split_digest, validate_training_split)
from bev.dataset import load_frame, WHUOMVSDataset
from bev.depth_feature_inference import install_depth_feature_residual
from bev.guided_voxel_gaussian import GuidedVoxelGaussian
from bev.height import target_world_height
from bev.local_reliability import signals_from_probabilities, tile_means, _smooth_tiles
from bev.output_blend import _features
from bev.output_blend_model import OutputBlendModel, support_weighted_predictions
from bev.paths import PROJECT as ROOT, SPLITS, VAL_MANIFEST, project_path, train_manifest
from bev.resolution import RESOLUTIONS, state_hw
from bev.runtime import add_device_argument, configure_device, synchronize
from bev.scratch import build_scratch, scratch_config
from bev.source_depth import source_depth_loss
from bev.training_data import JointTrainingDataset, make_loader
from bev.trainable_depth_features import enable_trainable_depth

ARCHIVE = ROOT.parent / "results" / "gs_pair_rank_20261214" / "replica" / "replica_checkpoints.json"


def initial_model(cost_strength=None, power=2):
    refs = json.loads(ARCHIVE.read_bytes())
    paths = {}
    for name in ("blend", "depth", "gauss") if cost_strength is None else ("blend", "gauss"):
        filename, digest = refs[name]
        paths[name] = project_path(filename)
        if sha256(paths[name].read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Archived {name} checkpoint changed")
    model = OutputBlendModel.from_state(torch.load(paths["blend"], map_location="cpu"))
    if cost_strength is None:
        install_depth_feature_residual(model.guided, paths["depth"], paths["blend"])
    else:
        model.guided.use_cost_surface(cost_strength, power)
    state = torch.load(paths["gauss"], map_location="cpu")
    head = GuidedVoxelGaussian(**state["config"])
    head.load_state_dict(state["model"])
    model.with_guided_voxel_gaussian(head)
    if not model.support_weighted:
        raise ValueError("Expected the three-view support-weighted Curve checkpoint")
    return model


class Gate(nn.Module):
    """Train the active affine gate, keeping its feature normalization fixed."""
    def __init__(self, policy):
        super().__init__()
        self.tile = policy["tile_size"]
        fit = policy["blend"]
        for name in ("center", "scale"):
            self.register_buffer(name, torch.tensor(fit[name]).view(1, -1, 1, 1))
        self.coef = nn.Parameter(torch.tensor(fit["coef"]).view(1, -1, 1, 1))
        self.bias = nn.Parameter(torch.tensor(fit["intercept"]))

    def forward(self, features):
        z = (features - self.center) / self.scale
        return (self.bias + (z * self.coef).sum(1, keepdim=True)).clamp(0., 1.)

    def export(self, policy):
        policy["blend"].update(coef=self.coef.detach().flatten().tolist(), intercept=self.bias.item())


class JointFront(nn.Module):
    def __init__(self, cost_strength=None, power=2, config=None):
        super().__init__()
        model = (initial_model(cost_strength, power) if config is None
                 else build_scratch(config, cost_strength, power))
        self.core = model.requires_grad_(True).train()
        if cost_strength is None:
            enable_trainable_depth(self.core.guided)
            self.strength = nn.Parameter(torch.tensor([float(self.core.guided.strength)]))
        self.local = Gate(self.core.local_policy)
        self.output = Gate(self.core.output_policy)

    def forward(self, x, *, return_coarse=False):
        g = self.core.guided
        if not g.cost_surface_enabled:
            g.strength = self.strength[0]
        source = g.source_result(x, return_coarse=return_coarse)
        surface, signals = signals_from_probabilities(
            x, g, source["log_probabilities"].exp(), fine_features=source.get("fine_features"),
            return_surface=True)
        curve = support_weighted_predictions(self.core.single, x)["support_ABC"]
        guided = surface["rgb"]
        maps = _smooth_tiles(tile_means(signals, self.local.tile), self.local.tile, guided.shape[-2:])
        local = torch.lerp(curve, guided, self.local(maps))
        weight = self.output(_features(signals, guided, local, self.output.tile))
        return torch.lerp(guided, local, weight), curve, surface, source, signals

    def export(self):
        self.local.export(self.core.local_policy)
        self.output.export(self.core.output_policy)
        if not self.core.guided.cost_surface_enabled:
            self.core.guided.strength = self.strength.item()
        return self.core


def checkpoint_strength(state):
    if state["kind"] == "whu_v64_cost_surface":
        return float(state["cost_strength"])
    if state["kind"] != "whu_v64_joint":
        raise ValueError("Expected a WHU V6.4 front.pt")
    return None


def load_for_inference(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu")
    model = JointFront(checkpoint_strength(state), state.get("splat_power", 1), state.get("scratch_config"))
    if state.get("bev_feedback"):
        model.core.guided.depth.enable_bev_feedback(model.core.guided.sweep.config)
    model.load_state_dict(state["model"])
    return model.export().requires_grad_(False).eval().to(device)


def initialize_from_v64(net, checkpoint):
    """Transfer the common modules without instantiating the removed DAV2 branch."""
    state = torch.load(checkpoint, map_location="cpu")
    if checkpoint_strength(state) is not None or not net.core.guided.cost_surface_enabled:
        raise ValueError("Expected original V6.4 weights and a cost surface destination")
    weights = state["model"]
    net.load_state_dict({key: weights[key.replace("core.guided.depth.", "core.guided.depth.original.")]
                         for key in net.state_dict()})


def on_device(data, device):
    return {k: v.to(device, non_blocking=device == "cuda") for k, v in data.items()}


def objective(net, x, y, *, coarse_weight=DEFAULT_COARSE_DEPTH_WEIGHT, metrics=None):
    rgb, curve, surface, depth, _ = net(x, return_coarse=coarse_weight > 0)
    target = y["rgb"]
    if any(value.shape != target.shape for value in (rgb, curve, surface["rgb"], x["images"][:, 0])):
        raise ValueError("Source, target and rendered RGB must share the training resolution")
    mse = F.mse_loss(rgb, target)
    aux = F.mse_loss(curve, target) + F.mse_loss(surface["rgb"], target)
    axis = net.core.guided.depth.depth_values
    depth_loss, fine_stats = source_depth_loss(depth, y, axis)
    if metrics is not None:
        metrics["fine_loss"] = depth_loss.detach()
        metrics["fine_mae"] = fine_stats["depth_mae"].detach()
        metrics["fine_valid"] = y["source_depth_valid"].float().mean()
    if coarse_weight > 0:
        coarse_labels = {"source_depth": y["coarse_source_depth"],
                         "source_depth_valid": y["coarse_source_depth_valid"]}
        coarse_loss, coarse_stats = source_depth_loss(depth["coarse"], coarse_labels, axis)
        depth_loss = depth_loss + coarse_weight * coarse_loss
        if metrics is not None:
            metrics["coarse_loss"] = coarse_loss.detach()
            metrics["coarse_mae"] = coarse_stats["depth_mae"].detach()
            metrics["coarse_valid"] = coarse_labels["source_depth_valid"].float().mean()
    label = target_world_height(x, y["target_depth"])
    valid = y["valid"] & torch.isfinite(label)
    if net.core.guided.cost_surface_enabled:
        valid = valid & surface["in_bounds"]
    height_loss = F.l1_loss(surface["height"][valid], label[valid]) if valid.any() else mse * 0
    if metrics is not None:
        metrics["height_mae"] = height_loss.detach()
        metrics["height_valid"] = valid.float().mean()
    # Full-frame RGB is primary. Retain direct supervision on both geometry branches.
    return mse + .1 * aux + .001 * depth_loss + .0002 * height_loss, mse


def parameter_groups(net, args):
    g = net.core.guided
    if g.cost_surface_enabled:
        modules = dict(curve=net.core.single, mvs=g.depth)
    else:
        modules = dict(curve=net.core.single, height=g.sweep, mvs=g.depth.original,
                       dav2=g.depth.extractor, residual=g.depth.head)
    modules.update(gaussian=g.voxel_gaussian, local_gate=net.local, final_gate=net.output)
    groups = {k: [p for p in m.parameters() if p.requires_grad] for k, m in modules.items()}
    if g.cost_surface_enabled and g.depth.feedback_enabled:
        groups["feedback"] = list(g.depth.bev_feedback.parameters())
        extra = {id(p) for p in groups["feedback"]}
        groups["mvs"] = [p for p in groups["mvs"] if id(p) not in extra]
    if not g.cost_surface_enabled:
        groups["strength"] = [net.strength]
    flat = [id(p) for params in groups.values() for p in params]
    if sorted(flat) != sorted(id(p) for p in net.parameters() if p.requires_grad):
        raise RuntimeError("Optimizer does not cover every active parameter exactly once")
    return [dict(name=k, params=v, lr=args.dav_lr if k == "dav2" else args.lr)
            for k, v in groups.items()]


def check_gradients(net, optimizer):
    missing = [k for k, p in net.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        raise RuntimeError(f"Disconnected parameters: {missing}")
    return {g["name"]: sum(p.grad.detach().norm().item() ** 2 for p in g["params"]) ** .5
            for g in optimizer.param_groups}


@torch.no_grad()
def validate(net, ds, device, smoke):
    net.eval()
    rows = {}
    for i in range(1 if smoke else len(ds)):
        rec = ds.samples[i]
        x = on_device(default_collate([ds[i]])["inputs"], device)
        target = load_frame(ds.root / rec["area"], rec["target"], False, ds.image_hw)["rgb"]
        y = torch.tensor(target, device=device).permute(2, 0, 1)[None].float() / 255
        rgb, curve, surface, _, signals = net(x)
        if rgb.shape != y.shape:
            raise ValueError(f"Prediction grid differs from validation target {rec['sample_id']}")
        if smoke:
            # Hold splats fixed: CUDA scatter and depth ties can change between renders.
            restored = net.export().fuse_candidate(curve, surface["rgb"], signals)["rgb"]
            torch.testing.assert_close(rgb, restored, rtol=1e-6, atol=1e-6)
        rows[rec["sample_id"]] = -10 * math.log10(max(F.mse_loss(rgb, y).item(), 1e-12))
    return rows


def save_atomic(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train(args, out):
    torch.manual_seed(args.seed)
    root = project_path(args.whu_root)
    hw = RESOLUTIONS[args.resolution]
    train_ds = JointTrainingDataset(root / "train/train", train_manifest(args.split), "train",
                                    image_hw=hw, use_depth_masks=args.use_depth_masks)
    val_ds = WHUOMVSDataset(root / "test/test", VAL_MANIFEST,
                            "val", False, hw, 3)
    holdout = json.loads((SPLITS / "holdout_manifest.json").read_bytes())["samples"]
    validate_training_split(train_ds.samples, holdout, args.split)
    fingerprint = split_digest(train_ds.samples, holdout, val_ds.samples)
    if len(val_ds) != 20:
        raise ValueError("Expected 20 Area2 validation groups")
    if args.head_samples and args.head_samples > len(train_ds):
        raise ValueError("--head-samples exceeds the training set size")
    if args.batch_size > len(train_ds) or (args.smoke and 2 * args.batch_size > len(train_ds)):
        raise ValueError("Insufficient training groups for the requested batch size (smoke requires two batches)")
    loader = make_loader(train_ds, args)
    print(f"WHU {args.split}: {len(train_ds)} groups, {len(loader.sampler)} used, "
          f"RGB={hw[1]}x{hw[0]}, batch={args.batch_size}, workers={args.num_workers}, "
          f"{len(loader)} updates/epoch", flush=True)
    print(f"Depth supervision: masks={args.use_depth_masks}, "
          f"coarse={args.coarse_depth_weight:g}, fine=1", flush=True)
    cost_strength = args.consistency_strength if args.cost_surface else None
    power = args.splat_power
    feedback = args.bev_feedback
    config = None if args.from_archive or args.init_front else scratch_config()
    if args.resume:
        previous = torch.load(out / "last.pt", map_location="cpu")
        if state_hw(previous) != hw:
            raise ValueError("Checkpoint resolution differs from requested training grid")
        if previous.get("split_sha256") is not None:
            if previous["split_sha256"] != fingerprint or previous["batch_size"] != args.batch_size:
                raise ValueError("Resume requires matching train, calibration and validation data and batch size")
        else:
            # Older, single-sample checkpoints contain only the group IDs in config.json.
            saved = json.loads((out / "config.json").read_bytes())
            if (args.split != "small" or args.batch_size != 1
                    or saved["training"] != [r["sample_id"] for r in train_ds.samples]
                    or saved["validation"] != [r["sample_id"] for r in val_ds.samples]):
                raise ValueError("Legacy checkpoints require their original split and batch size")
        config = previous.get("scratch_config")
        cost_strength = checkpoint_strength(previous)
        power = previous.get("splat_power", 1)
        if args.cost_surface and cost_strength is None:
            raise ValueError("Cannot resume an original checkpoint in cost-surface mode")
        if feedback and not previous.get("bev_feedback"):
            raise ValueError("Cannot add feedback while resuming an older model")
        feedback = previous.get("bev_feedback", False)
    net = JointFront(cost_strength, power, config)
    if args.init_front:
        initialize_from_v64(net, args.init_front)
    if feedback:
        net.core.guided.depth.enable_bev_feedback(net.core.guided.sweep.config)
        pyramid = net.core.guided.depth.view_features
        if pyramid is not None:
            print(f"Shared ResNet + {len(pyramid.transformer.layers)}-layer Multi-view Transformer "
                  "+ coarse/fine geometric matching + BEV Feedback", flush=True)
        else:
            print("Original geometric matching + BEV Feedback (no Transformer)", flush=True)
    if config is not None:
        options = config["depth"]
        bins = options["depth_bins"]
        fine = options.get("fine_depth_bins", bins)
        local = options.get("local_depth_bins", 0)
        print(f"Depth candidates: coarse={bins}, fine={fine} ({fine-local} global + {local} local), "
              f"posterior={bins}", flush=True)
    voxel = net.core.guided.voxel_gaussian
    if voxel.voxel_refiner is not None:
        widths = [3 * voxel.config["hidden_channels"], *voxel.config["refinement_channels"],
                  voxel.config["hidden_channels"]]
        print("Dual-scale voxel refinement:", " -> ".join(map(str, widths)), flush=True)
    if voxel.prediction_head == "split":
        print("Split Gaussian head: geometry (7) + opacity (1) + RGB residual (3)", flush=True)
    net = net.to(args.device)
    groups = parameter_groups(net, args)
    counts = {g["name"]: sum(p.numel() for p in g["params"]) for g in groups}
    print("Active parameters:", counts, flush=True)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.)
    start, best = 0, -math.inf
    if args.resume:
        if previous["smoke"] or previous["seed"] != args.seed:
            raise ValueError("Use a full run and its original seed to resume")
        net.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        start, best = previous["epoch"], previous["best"]
        del previous
    else:
        (out / "config.json").write_text(json.dumps(dict(
            options=vars(args), counts=counts, scratch_config=config, split_sha256=fingerprint, image_hw=hw,
            manifest=train_manifest(args.split).relative_to(ROOT).as_posix(),
            initial="scratch" if config is not None else json.loads(ARCHIVE.read_bytes()),
            training=[rec["sample_id"] for rec in train_ds.samples[:len(loader.sampler)]],
            validation=[rec["sample_id"] for rec in val_ds.samples]),
            indent=2, default=str), encoding="utf-8")
    timed_seconds = 0.
    for epoch in range(start + 1, args.epochs + 1):
        synchronize(args.device)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        loader.sampler.epoch = epoch
        net.train()
        seen = 0
        geometry_totals = {}
        for j, batch in enumerate(loader, 1):
            seen += len(batch["sample_id"])
            optimizer.zero_grad(set_to_none=True)
            metrics = {}
            loss, mse = objective(net, on_device(batch["inputs"], args.device),
                                  on_device(batch["supervision"], args.device),
                                  coarse_weight=args.coarse_depth_weight, metrics=metrics)
            # Weight the last partial batch by its actual size. Keep detached
            # scalars on the device until the epoch report.
            for name, value in metrics.items():
                geometry_totals[name] = geometry_totals.get(name, 0.) + value * len(batch["sample_id"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for {batch['sample_id']}")
            loss.backward()
            if j == 1:
                norms = check_gradients(net, optimizer)
                print("Gradient norms:", norms, flush=True)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if j == 1 or j % 8 == 0 or j == len(loader):
                print(f"Epoch {epoch}/{args.epochs}  {j}/{len(loader)}  samples={seen}  loss={loss.item():.6f}  "
                      f"RGB MSE={mse.item():.6f}", flush=True)
        optimizer.zero_grad(set_to_none=True)
        synchronize(args.device)
        train_end = perf_counter()
        rows = validate(net, val_ds, args.device, args.smoke)
        synchronize(args.device)
        val_end = perf_counter()
        score = sum(rows.values()) / len(rows)
        if not math.isfinite(score):
            raise RuntimeError("Non-finite validation score")
        report = dict(epoch=epoch, front_psnr=score, by_image=rows, gradient_norms=norms,
                      samples=seen, updates=len(loader), batch_size=args.batch_size, image_hw=hw)
        report["train_geometry"] = {key: (total / seen).item() for key, total in geometry_totals.items()}
        print("Training geometry:", report["train_geometry"], flush=True)
        if args.device in ("cuda", "npu"):
            report["peak_mib"] = round(getattr(torch, args.device).max_memory_allocated() / 2 ** 20)
        print(f"Area2 front PSNR ({len(rows)} images, before moves): {score:.4f} dB", flush=True)
        weights = dict(kind="whu_v64_joint", model=net.state_dict(), epoch=epoch,
                       seed=args.seed, smoke=args.smoke, front_psnr=score,
                       split_sha256=fingerprint, batch_size=args.batch_size, split=args.split, image_hw=hw)
        if config is not None:
            weights["scratch_config"] = config
        if cost_strength is not None:
            weights.update(kind="whu_v64_cost_surface", cost_strength=cost_strength, splat_power=power)
            if feedback:
                weights["bev_feedback"] = True
        if score > best:
            best = score
            save_atomic(out / "front.pt", weights)
        save_atomic(out / "last.pt", dict(**weights, optimizer=optimizer.state_dict(), best=best))
        # Include validation and checkpoint I/O in wall time, but not in training throughput.
        elapsed = perf_counter() - started
        report.update(train_seconds=train_end - started, val_seconds=val_end - train_end,
                      epoch_seconds=elapsed, samples_per_second=seen / (train_end - started))
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(report, allow_nan=False) + "\n")
        timing = (f"Epoch {epoch}/{args.epochs}: train {report['train_seconds']:.2f}s "
                  f"({report['samples_per_second']:.2f} samples/s), val {report['val_seconds']:.2f}s, "
                  f"total {elapsed:.2f}s")
        if "peak_mib" in report:
            timing += f", peak {report['peak_mib']} MiB"
        # The first epoch of each invocation includes worker startup and kernel warm-up.
        if epoch > start + 1:
            timed_seconds += elapsed
            timing += f", mean after warm-up {timed_seconds / (epoch - start - 1):.2f}s/epoch"
        print(timing, flush=True)
    return config is not None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_data_options(p)
    p.add_argument("--epochs", type=int, default=5, help="Total front-end epochs")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dav-lr", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--cost-surface", action="store_true",
                   help="Project the MVS posterior directly, omitting DAV2 and the RGB height sweep")
    p.add_argument("--bev-feedback", action="store_true",
                   help="Query coarse PDFs and fine features from BEV before fine regularization. "
                        "Implies --cost-surface and disables the late consistency term")
    p.add_argument("--consistency-strength", type=float,
                   help="Neighbour log evidence in fine matching (cost surface default 1, 0 disables)")
    p.add_argument("--splat-power", type=int, choices=(1, 2),
                   help="Forward splat mass exponent (cost surface default 2, 1 for linear)")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--from-scratch", action="store_true", help="Random initialization (default for new runs)")
    init.add_argument("--from-archive", action="store_true", help="Legacy fine-tuning with archived experts")
    init.add_argument("--init-front", type=Path, help="Legacy transfer from an original V6.4 front.pt")
    add_device_argument(p)
    p.add_argument("--smoke", action="store_true", help="Two updates and a tiny correction-head fit")
    p.add_argument("--front-only", action="store_true", help="Stop after the front-end checkpoints")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--out", type=Path)
    dest.add_argument("--resume", type=Path, help="Resume an interrupted run from its last complete epoch")
    args = p.parse_args()
    resolve_data_options(p, args, args.resume)
    configure_device(p, args.device)
    if (args.from_archive or args.init_front) and args.resolution != "legacy":
        p.error("Archived experts require --resolution legacy. Use --from-scratch for native training.")
    if args.resume and (args.from_scratch or args.from_archive):
        p.error("Resume restores the saved initialization mode")
    if args.bev_feedback:
        args.cost_surface = True
        if args.consistency_strength not in (None, 0.):
            p.error("--bev-feedback replaces late consistency, use strength 0 or omit it")
    if args.init_front or args.consistency_strength is not None or args.splat_power is not None:
        if not args.cost_surface or args.resume:
            p.error("Initialization and consistency overrides require a new --cost-surface run")
    if args.splat_power is None:
        args.splat_power = 2
    if args.consistency_strength is None:
        args.consistency_strength = 0. if args.bev_feedback else 1.
    if not 0 <= args.consistency_strength < math.inf:
        p.error("Consistency strength must be finite and nonnegative")
    if args.epochs < 1 or not all(0 < x < math.inf for x in (args.lr, args.dav_lr)):
        p.error("Epochs and both learning rates must be positive and finite")
    if args.smoke:
        if args.resume:
            p.error("Smoke runs are separate from resumable training")
        args.epochs = 1
    prefix = "smoke_v64_" if args.smoke else "full_v64_"
    out = (args.resume or args.out or ROOT / "training_runs" /
           (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if args.resume:
        if not (out / "last.pt").is_file() or (out / "heads").exists():
            p.error("Expected an interrupted run with last.pt and no completed heads directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
    print("Run:", out, flush=True)
    torch.set_num_threads(1)
    from_raw = train(args, out)
    if args.front_only:
        print("Front-end completed:", out, flush=True)
        return
    if args.device in ("cuda", "npu"):
        getattr(torch, args.device).empty_cache()
    heads = out / ("heads_" + datetime.now().strftime("%H%M%S_%f"))
    command = [sys.executable, "-B", "-X", "utf8", str(ROOT.parent / "retrain_heads.py"),
               "--checkpoint", str(out / "front.pt"), "--out", str(heads), "--device", args.device]
    if from_raw:
        command.extend(["--from-raw", "--split", args.split, "--seed", str(args.seed)])
        if args.head_samples is not None:
            command.extend(["--head-samples", str(args.head_samples)])
        if args.head_points is not None:
            command.extend(["--head-points", str(args.head_points)])
    subprocess.run(command + (["--smoke"] if args.smoke else []), check=True)
    heads.rename(out / "heads")
    print("Completed:", out)


if __name__ == "__main__":
    main()
