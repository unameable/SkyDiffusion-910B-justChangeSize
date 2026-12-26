"""Check WHU training mask inventory without reading any real dataset."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "skydiffusion-main")]
import pack_v64 as pack
from tools.build_whu_large import check_frame_files


def group(stem, area="area1"):
    return dict(area=area, sample_id=stem, target={"name": f"3/{stem}.png"},
                sources=[{"name": f"{cam}/{stem}.png"} for cam in (1, 2, 4)])


class MaskPreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        override = patch.object(pack, "ROOT", self.root)
        override.start()
        self.addCleanup(override.stop)

    def paths(self, manifest, sample, train, **options):
        dest = self.root / manifest
        dest.parent.mkdir(parents=True, exist_ok=True)
        spec = dict(split="train" if train else "val", samples=[sample])
        dest.write_text(json.dumps(spec), encoding="utf8")
        return set(pack.frames(manifest, 1, train, **options))

    def test_masks_only_required_for_joint_training(self):
        train = group("train")
        masks = {Path(f"train/train/area1/masks/{camera}/train.png") for camera in (1, 2, 3, 4)}
        for manifest in (pack.LARGE, pack.SPLITS / "train_manifest.json"):
            current = self.paths(manifest, train, True)
            legacy = self.paths(manifest, train, True, legacy_depth=True)
            self.assertEqual(current - legacy, masks)
            self.assertFalse(any("masks" in p.parts for p in legacy))
        holdout = self.paths(pack.SPLITS / "holdout_manifest.json", group("held"), True)
        self.assertFalse(any("masks" in p.parts for p in holdout))
        for manifest in (pack.VALIDATION, pack.REPLICA):
            paths = self.paths(manifest, group("val", "area2"), False)
            self.assertFalse(any("masks" in p.parts or "depths" in p.parts for p in paths))

    def test_builder_requires_nonempty_source_and_target_masks(self):
        train, held = group("train"), group("held")
        for path in (self.paths(pack.LARGE, train, True) |
                     self.paths(pack.SPLITS / "holdout_manifest.json", held, True)):
            file = self.root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"present")
        area = self.root / "train/train/area1"
        check_frame_files(area, [train], [held])
        for camera in (1, 3):
            mask = area / "masks" / str(camera) / "train.png"
            mask.write_bytes(b"")
            with self.assertRaisesRegex(FileNotFoundError, f"masks.*{camera}/train.png"):
                check_frame_files(area, [train], [held])
            mask.write_bytes(b"present")


if __name__ == "__main__":
    unittest.main()
