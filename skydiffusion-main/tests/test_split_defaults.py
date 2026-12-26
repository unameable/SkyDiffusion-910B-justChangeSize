"""Check split selection without torch, real images or model execution."""
import argparse
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.data_options import add_data_options, resolve_data_options
from bev.paths import PROJECT, SPLITS, train_manifest


class SplitDefaultsTests(unittest.TestCase):
    def options(self, *flags, resume=None):
        parser = argparse.ArgumentParser()
        add_data_options(parser)
        args = parser.parse_args(flags)
        resolve_data_options(parser, args, resume)
        return args

    def test_new_runs_use_large_unless_small_is_requested(self):
        args = self.options()
        self.assertEqual((args.split, args.resolution, args.batch_size, args.num_workers),
                         ("large", "native", 4, 1))
        self.assertEqual(train_manifest(), PROJECT / "data_splits/whu_large/train_manifest.json")
        self.assertEqual(train_manifest(args.split), train_manifest())
        small = self.options("--split", "small")
        self.assertEqual((small.split, small.num_workers), ("small", 0))
        self.assertEqual(train_manifest(small.split), SPLITS / "train_manifest.json")
        for run in (args, small):
            self.assertTrue(run.use_depth_masks)
            self.assertEqual(run.coarse_depth_weight, 0.5)

    def test_resume_preserves_saved_or_legacy_split_and_rejects_switches(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            for saved in ({}, {"split": "small"}, {"split": "large"}):
                with self.subTest(saved=saved):
                    config.write_text(json.dumps({"options": saved}), encoding="utf-8")
                    expected = saved.get("split", "small")
                    args = self.options(resume=directory)
                    self.assertEqual((args.split, args.resolution, args.batch_size),
                                     (expected, "legacy", 1))
                    self.assertFalse(args.use_depth_masks)
                    self.assertEqual(args.coarse_depth_weight, 0.0)
                    other = "small" if expected == "large" else "large"
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                        self.options("--split", other, resume=directory)

    def test_resume_restores_saved_depth_supervision(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            saved = {"split": "large", "resolution": "native", "batch_size": 4,
                     "use_depth_masks": True, "coarse_depth_weight": 0.25}
            config.write_text(json.dumps({"options": saved}), encoding="utf-8")
            args = self.options(resume=directory)
            for key, value in saved.items():
                self.assertEqual(getattr(args, key), value)


if __name__ == "__main__":
    unittest.main()
