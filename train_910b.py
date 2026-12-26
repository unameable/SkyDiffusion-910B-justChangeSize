#!/usr/bin/env python3
"""One-command training entry for the SkyDiffusion 910B3 64GB package.

Run this file from the package root. It loads .env, checks the selected backend
and data inventory, then calls the existing train_v64.py entry. No archived
weights are used.

New runs use the large WHU manifest and native 768x384 images by default.
Use --split small for the original 48 groups and --resolution legacy for 192x96.

Examples (after activating the Python/CANN environment):
    python train_910b.py
    python train_910b.py --split small --batch-size 4 --num-workers 1 --epochs 1
    python train_910b.py --branch v64 --epochs 100
    python train_910b.py --resume runs/feedback_...
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "skydiffusion-main"
sys.path.insert(0, str(PROJECT))
from bev.data_options import add_data_options, resolve_data_options
from bev.resolution import RESOLUTIONS

TRAIN_ENTRY = PROJECT / "train_v64.py"
DATA_CHECK = ROOT / "pack_v64.py"
FULL_CHECK = PROJECT / "tools" / "check_910b.py"

# Data options are resolved after parsing so resume uses the saved experiment.
DEFAULT_BRANCH = "feedback"
DEFAULT_EPOCHS = 100
DEFAULT_LR = 1e-4
DEFAULT_DAV_LR = 1e-6
DEFAULT_SEED = 14
BRANCHES = ("feedback", "v64")
BRANCH_FLAGS = {
    "feedback": ("--from-scratch", "--bev-feedback"),
    "v64": ("--from-scratch",),
}


def load_env_file(path: Path) -> None:
    """Load the simple KEY=VALUE file without requiring python-dotenv."""
    if not path.is_file():
        template = ROOT / ".env.example"
        if not template.is_file():
            raise SystemExit(
                f"Missing {path} and {template}. Upload the whole package."
            )
        print(f"Warning: {path} is missing; using {template}.", file=sys.stderr)
        path = template
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            raise SystemExit(f"Invalid line {line_number} in {path.name}: {raw!r}")
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key or not key.replace("_", "a").isalnum():
            raise SystemExit(f"Invalid variable name on line {line_number} of {path.name}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def check_runtime(device: str) -> None:
    import torch

    if device == "npu":
        try:
            import torch_npu  # noqa: F401
        except Exception as exc:  # ImportError, OSError, RuntimeError
            raise SystemExit(
                "Cannot import torch_npu. Source the CANN environment and activate the "
                f"sky910b environment before running this entry ({exc})."
            ) from exc
        if not torch.npu.is_available():
            raise SystemExit(
                "Ascend NPU is unavailable. Check npu-smi info, CANN and the container's "
                "device visibility, or run with --device cpu for a diagnostic check."
            )

    try:
        x = torch.ones(8, 8, device=device, requires_grad=True)
        (x @ x).sum().backward()
        if device != "cpu":
            getattr(torch, device).synchronize()
        if x.device.type != device or not torch.allclose(
            x.grad.cpu(), torch.full((8, 8), 16.0)
        ):
            raise RuntimeError("matrix multiplication or backward failed")
    except Exception as exc:
        raise SystemExit(f"Backend check failed on {device}: {exc}") from exc

    print(f"Python {sys.version.split()[0]}; torch {torch.__version__}; device {device}")
    if device == "npu":
        from importlib.metadata import version

        print(
            f"torch-npu {version('torch-npu')}; CANN {os.getenv('ASCEND_HOME_PATH', 'unknown')}"
        )


def check_openexr() -> None:
    try:
        import cv2
    except Exception as exc:
        raise SystemExit(f"Cannot import cv2: {exc}") from exc
    line = next(
        (item.strip() for item in cv2.getBuildInformation().splitlines() if "OpenEXR" in item),
        "",
    )
    print(f"OpenCV {cv2.__version__}; {line or 'OpenEXR support unknown'}")
    if "OpenEXR" not in line or "NO" in line:
        raise SystemExit(
            "This OpenCV build cannot read EXR depth. Install opencv-python-headless==4.11.0.86 "
            "from requirements-910b.txt."
        )


def resolve_output(args: argparse.Namespace) -> list[tuple[str, Path]]:
    branches = list(BRANCHES) if args.branch == "both" else [args.branch]
    if args.resume and len(branches) != 1:
        raise SystemExit("--resume can only be used with one branch.")

    if args.resume:
        if args.out:
            raise SystemExit("Use either --resume or --out, not both.")
        target = Path(args.resume).expanduser()
        target = (ROOT / target).resolve() if not target.is_absolute() else target.resolve()
        if not (target / "last.pt").is_file():
            raise SystemExit(f"No last.pt in resume directory: {target}")
        return [("resume", target)]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.out:
        base = Path(args.out).expanduser()
        base = (ROOT / base).resolve() if not base.is_absolute() else base.resolve()
        if len(branches) == 1:
            outputs = [(branches[0], base)]
        else:
            if base.is_file():
                raise SystemExit(f"--out must be a directory, not a file: {base}")
            outputs = [(name, base / name) for name in branches]
    elif len(branches) == 1:
        outputs = [(branches[0], ROOT / "runs" / f"{branches[0]}_{stamp}")]
    else:
        outputs = [
            (name, ROOT / "runs" / f"both_{stamp}" / name) for name in branches
        ]

    for _, target in outputs:
        if target.exists():
            raise SystemExit(f"Output directory already exists: {target}")
        if args.smoke and target.parent == ROOT:
            raise SystemExit("Smoke output must not be written directly into the package root.")
    return outputs


def build_command(args: argparse.Namespace, device: str, branch: str, output: Path) -> list[str]:
    command = [
        sys.executable,
        "-B",
        str(TRAIN_ENTRY),
        "--device",
        device,
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--dav-lr",
        str(args.dav_lr),
        "--seed",
        str(args.seed),
        "--split", args.split,
        "--resolution", args.resolution,
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--prefetch-factor", str(args.prefetch_factor),
    ]
    if args.head_samples is not None:
        command += ["--head-samples", str(args.head_samples)]
    if args.head_points is not None:
        command += ["--head-points", str(args.head_points)]
    if args.resume:
        command += ["--resume", str(output)]
    else:
        command += list(BRANCH_FLAGS[branch]) + ["--out", str(output)]
    if args.smoke:
        command.append("--smoke")
    return command


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    load_env_file(ROOT / ".env")
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_data_options(parser)
    parser.add_argument(
        "--branch",
        choices=("feedback", "v64", "both"),
        default=DEFAULT_BRANCH,
        help="feedback = ResNet + multi-view attention + geometric matching + BEV Feedback; "
        "v64 = V6.4 with DAV2; "
        "both = run feedback then v64 (default: %(default)s)",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help="total front-end epochs (default: %(default)s)")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR,
                        help="learning rate for non-DAV2 modules (default: %(default)s)")
    parser.add_argument("--dav-lr", type=float, default=DEFAULT_DAV_LR,
                        help="learning rate for the V6.4 DAV2 branch (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--device",
        choices=("npu", "cpu"),
        default=os.environ.get("SKY_DEVICE", "npu"),
        help="backend (default: SKY_DEVICE from .env)",
    )
    parser.add_argument("--out", type=Path,
                        help="new output directory; with --branch both this is the parent directory")
    parser.add_argument("--resume", type=Path,
                        help="existing training directory with last.pt and no completed heads/")
    parser.add_argument("--smoke", action="store_true",
                        help="short two-update test; not a substitute for training")
    parser.add_argument("--dry-run", action="store_true",
                        help="print commands and output paths without checking or training")
    parser.add_argument("--full-check", action="store_true",
                        help="run the complete data/model self-check before training")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not (args.lr > 0 and args.dav_lr > 0):
        parser.error("--lr and --dav-lr must be positive")
    if args.resume and args.branch == "both":
        parser.error("--resume can only be used with one branch")
    if args.smoke:
        args.epochs = 1

    outputs = resolve_output(args)
    resolve_data_options(parser, args, outputs[0][1] if args.resume else None)
    commands = [
        (branch, output, build_command(args, args.device, branch, output))
        for branch, output in outputs
    ]

    print(f"Package: {ROOT}")
    h, w = RESOLUTIONS[args.resolution]
    print(f"WHU split={args.split}, resolution={args.resolution} {w}x{h}, "
          f"batch={args.batch_size}, workers={args.num_workers}, "
          f"prefetch per worker={args.prefetch_factor if args.num_workers else 0}")
    print(f"Environment: WHU_ROOT={os.getenv('WHU_ROOT', '(unset)')}, "
          f"device={args.device}, branch={args.branch}, epochs={args.epochs}")
    if not args.dry_run:
        print("Checking package inventory...")
        # Older runs retain their original EXR-only supervision when resumed.
        mask_options = [] if args.use_depth_masks else ["--legacy-depth"]
        subprocess.run(
            [sys.executable, "-B", str(DATA_CHECK), "--check", "--split", args.split, *mask_options],
            cwd=ROOT,
            check=True,
        )
        check_openexr()
        check_runtime(args.device)
        if args.full_check:
            print("Running full self-check...")
            subprocess.run(
                [sys.executable, "-B", str(FULL_CHECK), "--device", args.device, "--all",
                 "--split", args.split, "--resolution", args.resolution, *mask_options],
                cwd=ROOT,
                check=True,
            )

    for branch, output, command in commands:
        print(f"\nBranch: {branch}")
        print(f"Output: {output}")
        print("Command:", shlex.join(str(part) for part in command))
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            print(
                f"Training failed with exit code {result.returncode}. "
                "Keep the output directory and the terminal log for diagnosis.",
                file=sys.stderr,
            )
            return result.returncode

    if not args.dry_run:
        print("\nTraining finished.")
        for branch, output, _ in commands:
            print(f"  {branch}: {output}")
        prediction = [
            sys.executable,
            "-B",
            "predict_v64.py",
            "--device",
            args.device,
            "--run",
            str(commands[0][1]),
            "--index",
            "0",
            "--out",
            str(commands[0][1] / "prediction"),
        ]
        print("Prediction example:", shlex.join(prediction))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
