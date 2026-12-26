"""Small synthetic checks of joint depth supervision. No training data or optimizer."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import load_frame
from bev.scratch import scratch_config
from bev.source_depth import source_depth_loss
from bev.training_data import JointTrainingDataset
from test_bev_multiview import plane_inputs
from train_v64 import JointFront, objective


class MaskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.area = self.root / "area1"
        self.manifest = self.root / "train.json"
        frames = [dict(id=i, camera_id=i, name=f"{i}/a.png") for i in (1, 2, 4, 3)]
        self.target = frames[-1]
        sample = dict(sample_id="area1_3", area="area1", sources=frames[:3],
                      target=self.target, target_hw=[8, 12])
        self.manifest.write_text(json.dumps(dict(schema_version=1, split="train", samples=[sample])))
        self.depth = np.arange(1, 97, dtype=np.float32).reshape(8, 12)
        self.depth[5, 5] = np.nan
        self.depth[6, 10] = -1
        for rec in frames:
            mask = np.full((8, 12), 255, dtype=np.uint8)
            mask[1, 1], mask[1, 3], mask[2, 2] = 127, 128, 0
            for folder, value in (("images", np.full((8, 12, 3), 153, np.uint8)), ("masks", mask)):
                path = self.area / folder / rec["name"]
                path.parent.mkdir(parents=True)
                Image.fromarray(value).save(path)
        for mock in (patch("bev.dataset.read_camera", return_value=(np.eye(3), np.eye(4))),
                     patch("cv2.imread", return_value=self.depth)):
            mock.start()
            self.addCleanup(mock.stop)

    def read(self, hw=(8, 12), **kw):
        return JointTrainingDataset(self.root, self.manifest, "train", image_hw=hw, **kw)[0]

    def test_masks_and_native_centres_for_both_scales_and_height(self):
        sample = self.read()
        x, y = sample["inputs"], sample["supervision"]
        expected = np.where(np.isfinite(self.depth) & (self.depth > 0), self.depth, 0)
        expected[1, 1] = expected[2, 2] = 0
        for key, values in (("source_depth", expected[1::2, 1::2]),
                            ("coarse_source_depth", expected[2::4, 2::4])):
            labels = np.stack([values] * 3)
            np.testing.assert_array_equal(y[key], labels)
            np.testing.assert_array_equal(y[key + "_valid"], labels > 0)
        np.testing.assert_array_equal(y["target_depth"], expected)
        np.testing.assert_array_equal(y["valid"], expected > 0)
        np.testing.assert_array_equal(self.read((4, 6))["supervision"]["valid"], expected[1::2, 1::2] > 0)
        np.testing.assert_allclose(y["rgb"], .6)
        np.testing.assert_allclose(x["images"], .6)
        self.assertFalse(set(x) & set(y))

    def test_bad_masks_fail_only_for_masked_supervision(self):
        path = self.area / "masks" / self.target["name"]
        Image.new("L", (1, 1)).save(path)
        with self.assertRaisesRegex(ValueError, "mask dimensions"):
            self.read()
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "masks"):
            self.read()
        old = self.read(use_depth_masks=False)["supervision"]
        self.assertTrue(old["valid"][1, 1])
        self.assertTrue(old["coarse_source_depth_valid"][0, 0, 0])
        self.assertNotIn("depth", load_frame(self.area, self.target, False, use_depth_mask=True))


class JointDepthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(14)
        config = scratch_config()
        config["depth"].update(depth_min=6., depth_max=9.)
        config["single"].update(depth_min=6., depth_max=9., z_min=0., z_max=6.,
                                curve_plane_z=2., xy_extent=32., grid_size=16, height_layers=4)
        config["sweep"].update(plane_z=2., z_min=0., z_max=6., height_bins=7)
        self.net = JointFront(0., 2, config)
        guided = self.net.core.guided
        self.d = guided.depth
        self.d.enable_bev_feedback(guided.sweep.config)
        self.x = {k: v.expand(4, *v.shape[1:]).clone() for k, v in plane_inputs(h=16, w=24).items()}
        self.x["images"].uniform_()
        self.y = dict(rgb=torch.rand(4, 3, 16, 24), target_depth=torch.full((4, 16, 24), 8.),
                      valid=torch.ones(4, 16, 24, dtype=torch.bool))
        for name, shape in (("source_depth", (4, 3, 8, 12)), ("coarse_source_depth", (4, 3, 4, 6))):
            self.y[name] = torch.full(shape, 8.)
            self.y[name + "_valid"] = torch.ones(shape, dtype=torch.bool)

    def test_batch_four_one_pass_direct_coarse_gradient(self):
        before = [p._version for p in self.net.parameters()]
        coarse, outputs, metrics = [], [], {}
        self.addCleanup(self.d.coarse.register_forward_hook(lambda m, a, out: coarse.append(out)).remove)
        self.addCleanup(self.net.register_forward_hook(lambda m, a, out: outputs.append(out)).remove)
        loss, _ = objective(self.net, self.x, self.y, metrics=metrics)
        self.assertEqual(len(coarse), 1)
        depth = outputs[0][3]
        self.assertIs(depth["coarse"]["log_probabilities"], coarse[0]["log_probabilities"])
        self.assertEqual(depth["coarse"]["depth"].shape, (4, 3, 4, 6))
        labels = {k: self.y["coarse_" + k] for k in ("source_depth", "source_depth_valid")}
        direct, _ = source_depth_loss(depth["coarse"], labels, self.d.depth_values)
        torch.testing.assert_close(direct.detach(), metrics["coarse_loss"])
        grad, = torch.autograd.grad(direct, self.d.coarse.prior.weight, retain_graph=True)
        self.assertGreater(grad.abs().sum().item(), 0.)
        loss.backward()
        for p in (self.d.coarse.prior.weight, self.d.refinement[-1].weight, self.d.bev_feedback.conv.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.)
        self.assertEqual(before, [p._version for p in self.net.parameters()])

    @torch.no_grad()
    def test_empty_masks_keep_rgb_and_legacy_skips_coarse(self):
        for key in ("valid", "source_depth_valid", "coarse_source_depth_valid"):
            self.y[key].zero_()
        metrics = {}
        masked, mse = objective(self.net, self.x, self.y, metrics=metrics)
        self.assertTrue(torch.isfinite(masked) and masked >= mse and mse > 0)
        self.assertTrue(all(float(v) == 0. for v in metrics.values()))
        legacy = {k: v for k, v in self.y.items() if not k.startswith("coarse_")}
        old_loss, _ = objective(self.net, self.x, legacy, coarse_weight=0.)
        torch.testing.assert_close(masked, old_loss)
        self.y["coarse_source_depth_valid"].fill_(True)
        active, _ = objective(self.net, self.x, self.y, metrics=metrics)
        torch.testing.assert_close(active, masked + .0005 * metrics["coarse_loss"])
        self.assertGreater(active.item(), masked.item())


if __name__ == "__main__":
    unittest.main()
