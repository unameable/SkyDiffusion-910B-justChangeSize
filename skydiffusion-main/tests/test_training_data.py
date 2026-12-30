"""Regression tests for streaming, split isolation and resume options."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import train_910b
import train_v64
from bev.data_options import add_data_options, resolve_data_options, split_digest, validate_training_split
from bev.paths import SPLITS, WHU_ROOT, train_manifest
from bev.training_data import EpochSampler, JointTrainingDataset, make_loader


class StreamingTests(unittest.TestCase):
    def options(self, *extra, resume=None):
        parser = argparse.ArgumentParser()
        add_data_options(parser)
        args = parser.parse_args(extra)
        resolve_data_options(parser, args, resume)
        args.seed, args.smoke = 14, False
        return args

    def test_shuffle_matches_previous_loop_and_resume(self):
        sampler = EpochSampler(48, 14)
        sampler.epoch = 5
        expected = list(range(48))
        random.Random(19).shuffle(expected)
        self.assertEqual(list(sampler), expected)
        self.assertEqual(list(sampler), expected)
        sampler.epoch += 1
        self.assertNotEqual(list(sampler), expected)

    def test_default_batch_size_and_override(self):
        for split in ("small", "large"):
            for resolution in ("native", "legacy"):
                self.assertEqual(self.options("--split", split, "--resolution", resolution).batch_size, 4)
        self.assertEqual(self.options("--batch-size", "2").batch_size, 2)

    def test_remainder_and_smoke(self):
        opts = self.options("--num-workers", "0")
        dataset = list(range(11))
        batches = list(make_loader(dataset, opts))
        self.assertEqual([len(b) for b in batches], [4, 4, 3])
        self.assertEqual(sorted(torch.cat(batches).tolist()), dataset)
        opts.smoke = True
        self.assertEqual([len(b) for b in make_loader(dataset, opts)], [4, 4])

    def test_only_cuda_pins_loader_memory(self):
        opts = self.options("--num-workers", "0")
        for device in ("cpu", "npu", "cuda"):
            opts.device = device
            self.assertEqual(make_loader(range(5), opts).pin_memory, device == "cuda")

    def test_bundled_samples_stay_on_cpu(self):
        ds = JointTrainingDataset(WHU_ROOT / "train/train", train_manifest("small"), "train")
        batch = next(iter(make_loader(ds, self.options())))
        x, y = batch["inputs"], batch["supervision"]
        self.assertEqual(x["images"].shape, (4, 3, 3, 384, 768))
        self.assertEqual(y["source_depth"].shape, (4, 3, 192, 384))
        self.assertEqual(y["rgb"].shape, (4, 3, 384, 768))
        self.assertTrue(all(t.device.type == "cpu" for t in [*x.values(), *y.values()]))
        self.assertFalse(set(x) & set(y))

    def test_large_manifest_preserves_small_and_excludes_holdout(self):
        small, large, held = [json.loads(p.read_bytes())["samples"] for p in (
            train_manifest("small"), train_manifest("large"), SPLITS / "holdout_manifest.json")]
        validate_training_split(large, held, "large")
        self.assertGreater(len(large), 1000)
        self.assertTrue(all(s in large for s in small))
        self.assertNotEqual(split_digest(small, held, []), split_digest(large, held, []))
        with self.assertRaisesRegex(ValueError, "shared"):
            validate_training_split(large + held[:1], held, "large")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_training_split(large + large[:1], held, "large")

    def test_resume_and_invalid_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(json.dumps({"options": {
                "split": "large", "batch_size": 2, "num_workers": 3, "head_samples": 64}}))
            args = self.options("--num-workers", "0", resume=root)
            self.assertEqual(args.resolution, "legacy")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.options("--resolution", "native", resume=root)
            self.assertEqual((args.split, args.batch_size, args.num_workers, args.head_samples),
                             ("large", 2, 0, 64))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.options("--batch-size", "4", resume=root)
            (root / "config.json").write_text(json.dumps({"options": {}}))
            self.assertEqual(self.options(resume=root).batch_size, 1)
        for flag, value in [("--batch-size", "0"), ("--num-workers", "-1"), ("--prefetch-factor", "0"),
                            ("--head-points", "-1")]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.options(flag, value)

    def test_environment_override(self):
        with patch.dict(os.environ, WHU_ROOT="mounted_data"):
            train_910b.load_env_file(train_910b.ROOT / ".env.example")
            self.assertEqual(self.options().whu_root, "mounted_data")
            self.assertEqual(self.options("--whu-root", "other").whu_root, "other")


class LauncherTests(unittest.TestCase):
    def launch(self, *args):
        output = StringIO()
        with patch.dict(os.environ, SKY_DEVICE="npu"), patch.object(train_910b, "load_env_file"), \
                patch.object(sys, "argv", ["train_910b.py", *args]), \
                patch.object(train_910b.subprocess, "run") as run, redirect_stdout(output):
            run.return_value.returncode = 0
            self.assertEqual(train_910b.main(), 0)
        return [call.args[0] for call in run.call_args_list], output.getvalue()

    def test_cuda_overrides_old_npu_setting_and_skips_heads(self):
        commands, log = self.launch("--device", "cuda", "--epochs", "20", "--front-only")
        inventory, check, train = commands
        self.assertIn("--check", inventory)
        for command in (check, train):
            self.assertEqual(command[command.index("--device") + 1], "cuda")
        self.assertIn("--backend-only", check)
        self.assertEqual(train[train.index("--epochs") + 1], "20")
        self.assertIn("--front-only", train)
        self.assertNotIn("Prediction example", log)

    def test_npu_full_check_and_cpu_dry_run(self):
        commands, log = self.launch("--full-check")
        self.assertIn("--all", commands[1])
        self.assertIn("npu", commands[2])
        self.assertNotIn("--front-only", commands[2])
        self.assertIn("Prediction example", log)
        commands, log = self.launch("--device", "cpu", "--dry-run")
        self.assertFalse(commands)
        self.assertIn("--device cpu", log)

    def test_front_only_returns_before_head_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ["train_v64.py", "--device", "cpu", "--front-only", "--out", str(Path(directory) / "run")]
            with patch.object(sys, "argv", argv), patch.object(train_v64, "train") as train, \
                    patch.object(train_v64.subprocess, "run") as run, redirect_stdout(StringIO()):
                train_v64.main()
            train.assert_called_once()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
