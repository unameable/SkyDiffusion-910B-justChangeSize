"""Selection and memory limits for the separate V6.4 correction-head fit."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import retrain_heads as routine
import numpy as np
import torch
from bev.paths import SPLITS, train_manifest


class HeadSamplingTests(unittest.TestCase):
    def setUp(self):
        self.small = json.loads(train_manifest("small").read_bytes())["samples"]
        self.large = [dict(area=f"area{a}", sample_id=f"area{a}_{j}")
                      for a in (1, 4, 5, 6) for j in range(800)]

    def test_legacy_order_and_smoke(self):
        ids = sorted(r["sample_id"] for r in self.small)
        order = routine.training_indices(self.small, "small", None, 14)
        self.assertEqual([self.small[i]["sample_id"] for i in order], ids)
        sample = self.large + self.small
        order = routine.training_indices(sample, "large", None, 14, smoke=True)
        self.assertEqual([sample[i]["sample_id"] for i in order], ids[1:3])

    def test_balance_and_seed(self):
        def draw(records, seed):
            indices = routine.training_indices(records, "large", None, seed)
            return [records[i]["sample_id"] for i in indices]
        chosen = draw(self.large, 14)
        self.assertEqual(len(set(chosen)), 128)
        self.assertEqual(set(Counter(x.split("_")[0] for x in chosen).values()), {32})
        self.assertEqual(chosen, draw(self.large[::-1], 14))
        self.assertNotEqual(chosen, draw(self.large, 42))

    def test_limit_and_short_area(self):
        subset = self.large[798:840]
        self.assertEqual(len(routine.training_indices(subset, "large", 0, 14)), len(subset))
        chosen = routine.training_indices(subset, "large", 32, 14)
        self.assertEqual(len(set(chosen)), 32)
        self.assertEqual(sum(subset[i]["area"] == "area1" for i in chosen), 2)
        for n in (-1, 43):
            with self.assertRaises(ValueError):
                routine.training_indices(subset, "large", n, 14)

    def test_overlap_detected_before_subsampling(self):
        holdout = json.loads((SPLITS / "holdout_manifest.json").read_bytes())["samples"]
        spec = dict(schema_version=1, split="train", samples=self.small + holdout[:1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            with patch("bev.paths.train_manifest", return_value=path):
                with self.assertRaisesRegex(ValueError, "Frame shared"):
                    routine.raw_splits(split="large", head_samples=2)

    def test_chunked_normalization_matches_original(self):
        rng = torch.Generator().manual_seed(14)
        x = torch.randn(9000, 3, 5, generator=rng)
        x[..., 0] = 2.
        mask = torch.rand(9000, 3, generator=rng) > .5
        mask[4096:8192] = False
        original, actual = routine.heads.Head(5), routine.heads.Head(5)
        original.stats(x[mask])
        routine._chunked_stats(actual, x, mask)
        torch.testing.assert_close(original.mean, actual.mean)
        torch.testing.assert_close(original.std, actual.std)

    def test_mapped_features_match_concatenation(self):
        keys = ("x", "valid", "gain", "best", "sign", "real", "action", "good", "bad")
        rows = [{k: np.full((n, 2, 1), n, dtype=np.float32) for k in keys} for n in (1, 2)]
        del rows[0]["action"], rows[0]["good"], rows[0]["bad"]
        paths = [Path("a.npz"), Path("b.npz")]
        with tempfile.TemporaryDirectory() as tmp, patch.object(routine, "regenerate"), \
                patch.object(routine, "collect", side_effect=rows * 2):
            ref = routine.training_data(paths, "cpu")
            mapped = routine.training_data(paths, "cpu", Path(tmp))
            for key in keys:
                self.assertIsInstance(mapped[key], np.memmap)
                np.testing.assert_array_equal(ref[key], mapped[key])
            del mapped


if __name__ == "__main__":
    unittest.main()
