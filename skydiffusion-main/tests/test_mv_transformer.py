"""Residual pyramid and source-view interaction before geometric matching."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.mv_transformer import MultiViewTransformer
from bev.residual_encoder import SharedResidualEncoder
from bev.source_depth import reference_cost
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from test_bev_multiview import plane_inputs, small_model


class MultiViewTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_pyramid_and_attention_gradients_are_scene_local(self):
        encoder = SharedResidualEncoder()
        transformer = MultiViewTransformer()
        self.assertEqual(len(transformer.layers), 6)
        # 5 x 9 requires padding on both axes and spans two windows.
        images = torch.randn(2, 3, 3, 40, 72, requires_grad=True)
        pyramid = encoder(images)
        self.assertEqual([tuple(level.shape) for level in pyramid],
                         [(2, 3, 64, 20, 36), (2, 3, 96, 10, 18), (2, 3, 128, 5, 9)])
        y = transformer(pyramid[-1])
        self.assertEqual(y.shape, pyramid[-1].shape)
        self.assertTrue(torch.isfinite(y).all())
        # A loss on one output camera should reach both peers but never scene 1.
        y[0, 0, 0].square().mean().backward()
        self.assertTrue((images.grad[0].abs().flatten(1).sum(1) > 0).all())
        self.assertEqual(images.grad[1].count_nonzero().item(), 0)
        for module in (encoder, transformer):
            for name, parameter in module.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

        with torch.no_grad():
            perm = [2, 1, 0]
            shuffled = transformer(encoder(images[:, perm])[-1])
            torch.testing.assert_close(shuffled, y[:, perm], atol=1e-5, rtol=1e-5)

    def test_two_views_without_window_padding(self):
        transformer = MultiViewTransformer(channels=16, layers=1, heads=2, window_size=4)
        x = torch.randn(1, 2, 16, 4, 8, requires_grad=True)
        y = transformer(x)
        self.assertEqual(y.shape, x.shape)
        y[0, 0, 0, 0, 0].backward()
        # A token can use the far side of another view across a window boundary.
        self.assertGreater(x.grad[0, 1, :, -1, -1].abs().sum().item(), 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            SharedResidualEncoder()(torch.zeros(1, 3, 1, 8, 8))
        for options in (dict(layers=0), dict(window_size=0), dict(channels=15, heads=4)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                MultiViewTransformer(**options)
        transformer = MultiViewTransformer(channels=16, layers=1)
        for shape in [(2, 16, 4, 4), (1, 1, 16, 4, 4), (1, 2, 8, 4, 4), (1, 2, 16, 0, 4)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                transformer(torch.zeros(shape))

    def test_both_geometric_costs_use_context_and_preserve_camera_support(self):
        depth = MultiScaleSourceDepthNet(6., 9., 4, channels=8, feedback_features={})
        depth.enable_bev_feedback(small_model().config)
        x = plane_inputs(h=24, w=40)
        x["images"] = torch.rand_like(x["images"])
        pyramid = depth.view_features
        # Both stages must still run the actual calibrated projection per camera.
        with patch("bev.source_depth.reference_cost", wraps=reference_cost) as coarse, \
                patch("bev.source_depth_multiscale.reference_cost", wraps=reference_cost) as fine, \
                patch.object(pyramid, "forward", wraps=pyramid.forward) as encode:
            result = depth(x, return_matching=True)
        self.assertEqual(encode.call_count, 1)
        for calls, hw in ((coarse, (6, 10)), (fine, (12, 20))):
            self.assertEqual(calls.call_count, 3)
            features = calls.call_args.args[0]
            self.assertEqual(features.shape[-2:], hw)
            # Each descriptor must depend on the cross-attention before matching.
            q = pyramid.transformer.layers[0].cross_attention.query.weight
            grad, = torch.autograd.grad(features.square().mean(), q, retain_graph=True)
            self.assertGreater(grad.abs().sum().item(), 0.)
        self.assertTrue(result["has_overlap"].any())
        self.assertGreater(result["matching_cost"].abs().sum().item(), 0.)
        (-result["log_probabilities"][:, :, 2].mean()).backward()
        for parameter in (depth.coarse.prior.weight, depth.refinement[-1].weight,
                          depth.bev_feedback.conv.weight, pyramid.encoder.stages[0][0].weight,
                          *(layer.cross_attention.query.weight for layer in pyramid.transformer.layers)):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)
        with torch.no_grad():
            # Changing only the baseline must remove all projected matches.
            x["c2w"][0, :, 0, 3] = torch.tensor([0., 100., 200.])
            outside = depth(x, return_matching=True)
            self.assertFalse(outside["has_overlap"].any())
            self.assertEqual(outside["matching_cost"].count_nonzero().item(), 0)


if __name__ == '__main__':
    unittest.main()
