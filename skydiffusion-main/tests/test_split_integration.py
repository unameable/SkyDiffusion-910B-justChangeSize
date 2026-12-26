"""Check descriptor reuse in the joint front end and the frozen scene exporter."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "skydiffusion-main"), str(ROOT / "results/gs_move_design_20261214")]
import frozen_bev
from bev.scratch import scratch_config
from test_bev_multiview import plane_inputs
from train_v64 import JointFront


class SplitIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(49)
        config = scratch_config()
        config["depth"].update(depth_min=6., depth_max=9.)
        config["single"].update(depth_min=6., depth_max=9., depth_bins=4,
                                z_min=0., z_max=6., curve_plane_z=2., height_layers=4,
                                xy_extent=32., grid_size=16)
        config["sweep"].update(plane_z=2., z_min=0., z_max=6., height_bins=7)
        self.net = JointFront(0., 1, config)
        guided = self.net.core.guided
        self.depth = guided.depth
        self.depth.enable_bev_feedback(guided.sweep.config)
        self.renderer = guided.voxel_gaussian
        self.assertEqual(self.renderer.prediction_head, "split")
        self.inputs = plane_inputs(h=16, w=24)
        self.inputs["images"].uniform_()
        self.render_inputs = []
        handle = self.renderer.register_forward_pre_hook(
            lambda m, args, kw: self.render_inputs.append(kw["fine_features"]), with_kwargs=True)
        self.addCleanup(handle.remove)

    def test_joint_forward_reuses_descriptors_and_backpropagates_directly(self):
        # Open the color branch without an optimization step. Detach the posterior
        # to isolate the direct appearance path from matching and height inference.
        with torch.no_grad():
            self.renderer.gaussian_head.color[-1].weight.normal_(std=.02)

        def detach_posterior(module, args, result):
            result["log_probabilities"] = result["log_probabilities"].detach()

        self.addCleanup(self.depth.register_forward_hook(detach_posterior).remove)
        local, residual = [], []
        self.addCleanup(self.depth.detail_encoder.register_forward_hook(
            lambda m, args, out: local.append(out)).remove)
        self.addCleanup(self.depth.view_features.register_forward_hook(
            lambda m, args, out: residual.append(out[1])).remove)
        _, _, surface, source, _ = self.net(self.inputs)
        self.assertEqual((len(local), len(residual), len(self.render_inputs)), (1, 1, 1))
        fine = source["fine_features"]
        self.assertIs(self.render_inputs[0], fine)
        self.assertEqual(fine.shape, (1, 3, 8, 8, 12))
        torch.testing.assert_close(fine, local[0].reshape_as(fine) + residual[0])
        query = self.depth.view_features.transformer.layers[0].cross_attention.query.weight
        for grad in torch.autograd.grad(surface["rgb"].square().mean(), (fine, query)):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_export_uses_final_three_view_features_and_preserves_parameter_layout(self):
        model = self.net.export().eval()
        matched = []
        self.addCleanup(self.depth.register_forward_hook(
            lambda m, args, out: matched.append(out["fine_features"])).remove)
        inputs = {key: value[0].numpy() for key, value in self.inputs.items()}
        # Accept the tiny synthetic grid while retaining camera and RGB checks.
        with patch.object(frozen_bev, "_front_end", return_value=model), \
                patch.object(frozen_bev, "LEGACY_HW", (16, 24)):
            scene = frozen_bev.export_scene(inputs, "cpu")
        self.assertEqual([f.shape[1] for f in matched], [2, 2, 2, 3])
        self.assertEqual(len(self.render_inputs), 1)
        self.assertIs(self.render_inputs[0], matched[-1])
        self.assertGreater(len(scene["centers"]), 0)
        self.assertEqual(scene["params"].shape, (len(scene["centers"]), 11))
        self.assertEqual(scene["orig"].shape, (3, 16, 24))
        self.assertTrue(torch.isfinite(torch.from_numpy(scene["orig"])).all())

    @torch.no_grad()
    def test_batch_four_preserves_per_scene_descriptors(self):
        batch = {key: x.expand(4, *x.shape[1:]).clone() for key, x in self.inputs.items()}
        batch["images"].uniform_()
        self.renderer.gaussian_head.color[-1].weight.normal_(std=.02)
        rgb, _, surface, source, _ = self.net(batch)
        self.assertEqual(rgb.shape, (4, 3, 16, 24))
        self.assertEqual(source["log_probabilities"].shape, (4, 3, 128, 8, 12))
        self.assertTrue(torch.isfinite(rgb).all())
        self.assertEqual(source["fine_features"].shape, (4, 3, 8, 8, 12))
        order = torch.tensor([2, 0, 3, 1])
        shuffled = self.net({key: x[order] for key, x in batch.items()})[2]
        for key in ("voxel_count", "rgb", "gaussian_alpha"):
            torch.testing.assert_close(shuffled[key], surface[key][order])


if __name__ == "__main__":
    unittest.main()
