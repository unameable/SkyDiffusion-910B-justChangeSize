"""Data and model locations anchored at the inner project, independent of cwd."""
import os
from pathlib import Path

from .data_options import DEFAULT_SPLIT


PROJECT = Path(__file__).resolve().parents[1]


def project_path(value):
    return PROJECT / Path(value).expanduser()


WHU_ROOT = project_path(os.environ.get("WHU_ROOT") or "datasets/WHU_OMVS")
SPLITS = PROJECT / "data_splits/source_depth_spatial_20261118"
VAL_MANIFEST = PROJECT / "data_splits/geometry_validation_20_20261020/manifest.json"
DAV2_DIR = project_path(os.environ.get("DAV2_MODEL_DIR") or "models/Depth-Anything-V2-Small-hf")


def train_manifest(split=DEFAULT_SPLIT):
    """Keep the original split available for old experiments and small installs."""
    if split == "small":
        return SPLITS / "train_manifest.json"
    if split == "large":
        return PROJECT / "data_splits/whu_large/train_manifest.json"
    raise ValueError(f"Unknown WHU split: {split}")
