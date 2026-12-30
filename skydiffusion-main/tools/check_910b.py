"""Check the active backend, WHU files, EXR decoding and local model definitions."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from bev.data_options import DEFAULT_SPLIT
from bev.dataset import WHUOMVSDataset, load_frame
from bev.paths import PROJECT, SPLITS, VAL_MANIFEST, WHU_ROOT, train_manifest
from bev.runtime import add_device_argument, configure_device, device_name, synchronize
from bev.scratch import build_scratch, scratch_config
from bev.training_data import JointTrainingDataset
from bev.resolution import RESOLUTIONS


def check_backend(device):
    print("Python", platform.python_version(), platform.machine(), "torch", torch.__version__)
    if device == "npu":
        print("torch-npu", version("torch-npu"), "CANN", os.getenv("ASCEND_HOME_PATH", "unknown"))
    print("Device", device, device_name(device))
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"CUDA {torch.version.cuda}, visible device {torch.cuda.current_device()}, "
              f"free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
    x = torch.ones(8, 8, device=device, requires_grad=True)
    (x @ x).sum().backward()
    synchronize(device)
    if x.device.type != device or not torch.allclose(x.grad.cpu(), torch.full((8, 8), 16.)):
        raise RuntimeError("Matrix multiplication or backward failed")
    exr = next((s.strip() for s in cv2.getBuildInformation().splitlines() if "OpenEXR" in s), "")
    print("OpenCV", cv2.__version__, exr or "EXR support unknown")
    if not exr or "NO" in exr.upper():
        raise SystemExit("This OpenCV build cannot read EXR depth. See requirements-910b.txt.")


def check_data(full, split, hw, *, legacy_depth=False):
    print("WHU_ROOT", WHU_ROOT)
    print(f"WHU RGB {hw[1]}x{hw[0]}")
    replica = PROJECT.parent / "results/gs_pair_rank_20261214/replica/replica2.json"
    for name, manifest, count in (
        ("train", train_manifest(split), 48 if split == "small" else None),
        ("holdout", SPLITS / "holdout_manifest.json", 16),
        ("validation", VAL_MANIFEST, 20), ("prediction", replica, 40),
    ):
        supervised = name in ("train", "holdout")
        root = WHU_ROOT / ("train/train" if supervised else "test/test")
        if name == "train":
            ds = JointTrainingDataset(root, manifest, "train", image_hw=hw,
                                      use_depth_masks=not legacy_depth)
        else:
            ds = WHUOMVSDataset(root, manifest, "train" if supervised else "val", supervised, hw, 3)
        if count is not None and len(ds) != count:
            raise ValueError(f"Wrong sample count in {manifest}")
        count = len(ds)
        n = count if full else 1
        for i in range(n):
            if i and i % 250 == 0:
                print(f"{name}: read {i}/{count}", flush=True)
            sample = ds[i]
            if sample["inputs"]["images"].shape != (3, 3, *hw) or tuple(sample["inputs"]["target_hw"]) != hw:
                raise ValueError(f"Unexpected image dimensions in {sample['sample_id']}")
            if supervised:
                labels = sample["supervision"]
                if name == "train":
                    grids = {"rgb": (3, *hw), "target_depth": hw, "valid": hw}
                    for key, stride in (("source_depth", 2), ("coarse_source_depth", 4)):
                        grids[key] = grids[key + "_valid"] = (3, hw[0] // stride, hw[1] // stride)
                    for key, expected in grids.items():
                        if key not in labels or labels[key].shape != expected:
                            raise ValueError(f"{key} grid mismatch in {sample['sample_id']}")
                target_valid = labels["valid" if name == "train" else "target_depth_valid"]
                if not target_valid.any() or not labels["source_depth_valid"].any(axis=(1, 2)).all():
                    raise ValueError(f"No valid depth in at least one view of {sample['sample_id']}")
                if not all(np.isfinite(v).all() for v in [*sample["inputs"].values(), *labels.values()]):
                    raise ValueError(f"Nonfinite data in {sample['sample_id']}")
            if name == "validation":
                rec = ds.samples[i]
                load_frame(root / rec["area"], rec["target"], False, hw)
        print(f"{name}: read {n}/{count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_argument(parser)
    parser.add_argument("--split", choices=("small", "large"), default=DEFAULT_SPLIT)
    parser.add_argument("--legacy-depth", action="store_true",
                        help="Check an older run that used only EXR depth labels")
    parser.add_argument("--resolution", choices=tuple(RESOLUTIONS), default="native")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Decode every group instead of the first of each split")
    mode.add_argument("--backend-only", action="store_true", help="Check device and OpenEXR without data or models")
    args = parser.parse_args()
    configure_device(parser, args.device)
    torch.set_num_threads(1)
    check_backend(args.device)
    if args.backend_only:
        return
    check_data(args.all, args.split, RESOLUTIONS[args.resolution], legacy_depth=args.legacy_depth)
    for strength in (None, 0.):
        model = build_scratch(scratch_config(), strength)
        if strength is not None:
            model.guided.depth.enable_bev_feedback(model.guided.sweep.config)
        print("Built", "V6.4" if strength is None else "BEV Feedback", "without weights")
        del model
    print("PASS. Run train_v64.py --smoke to test model forward, backward and correction.")


if __name__ == "__main__":
    main()
