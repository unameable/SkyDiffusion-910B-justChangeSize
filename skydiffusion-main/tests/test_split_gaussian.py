"""Verify the split Gaussian head inputs, parameter packing and gradient paths."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev import guided_voxel_gaussian as renderer, runtime
from test_bev_multiview import plane_inputs


class SplitGaussianTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        torch.set_num_threads(1)
        self.model = renderer.GuidedVoxelGaussian(refinement_channels=[128, 64],
                                                  prediction_head='split')

    def test_features_sampled_in_source_camera_z_and_ignore_invalid_views(self):
        # Only the first view contains this plane. Its predicted source Z is
        # 8.75, projected Z is 8, and the depth search spans three units.
        x = plane_inputs((0., 100., 200.))
        height = torch.full((1, 8, 12), 2.)
        pdf = torch.zeros(1, 3, 4, 4, 6)
        pdf[:, :, 2], pdf[:, :, 3] = .25, .75
        fine = torch.full((1, 3, 8, 4, 6), 100.)
        fine[:, 0] = torch.arange(8.)[:, None, None]
        depths = torch.arange(6., 10.)
        features, visible = self.model._gather_views(x, height, pdf, depths, fine)
        self.assertTrue(visible.all())
        self.assertEqual(features.shape, (1, 26, 8, 12))
        expected = torch.tensor([*range(8), .75, .25])
        torch.testing.assert_close(features[0, 16:], expected[:, None, None].expand(-1, 8, 12))
        for incorrect in (None, fine[:, :, :7], fine[..., :3]):
            with self.assertRaisesRegex(ValueError, 'fine_features'):
                self.model._gather_views(x, height, pdf, depths, incorrect)

    def test_voxel_moments_and_branch_layout(self):
        # Two anchors in a negative cell and a singleton in another cell.
        xyz = torch.tensor([[-.75, .5, 4.25], [-.25, .5, 4.50], [1.5, .5, 4.5]])
        evidence = torch.randn(3, 26)
        observed = []
        self.addCleanup(self.model.gaussian_head.register_forward_pre_hook(
            lambda m, args: observed.append(args[0])).remove)
        centers, params, _ = self.model._predict(xyz, evidence)
        torch.testing.assert_close(centers, torch.stack((xyz[:2].mean(0), xyz[2])))
        self.assertEqual(params.shape, (2, 11))
        self.assertEqual(params.count_nonzero().item(), 0)
        packed = observed[0]
        self.assertEqual(packed.shape, (2, 80))
        torch.testing.assert_close(packed[0, 64:74], evidence[:2, 16:].mean(0))
        torch.testing.assert_close(packed[0, 74:], torch.tensor([0., 0., -.125, .0625, 0., .015625]))
        torch.testing.assert_close(packed[1, 74:], torch.zeros(6))
        head = self.model.gaussian_head
        with torch.no_grad():
            head.geometry[-1].bias.copy_(torch.arange(7.))
            head.opacity[-1].bias.fill_(7.)
            head.color[-1].bias.copy_(torch.arange(8., 11.))
        torch.testing.assert_close(head(packed), torch.arange(11.).expand(2, -1))

    def test_tiled_split_head_and_portable_math_match_dense_gradients(self):
        head = self.model.gaussian_head
        with torch.no_grad():
            for branch in (head.geometry, head.opacity, head.color):
                branch[-1].weight.normal_(std=.02)
        x = plane_inputs()
        x['images'].uniform_()
        prob = torch.rand(1, 3, 4, 4, 6).softmax(2).requires_grad_()
        fine = torch.randn(1, 3, 8, 4, 6, requires_grad=True)
        height = (2.1 + .2 * torch.rand(1, 8, 12)).requires_grad_()
        bg = torch.rand(1, 3, 8, 12)

        def run():
            out = self.model(x, height, prob, torch.arange(6., 10.), bg, fine_features=fine)
            loss = out['rgb'].square().mean() + out['alpha'].mean()
            grads = torch.autograd.grad(loss, (fine, prob, height, *self.model.parameters()))
            return out, grads

        expected = run()
        with patch.object(runtime, 'use_npu_ops', lambda _: True), \
                patch.multiple(renderer, _MAX_SPLATS=13, _MAX_DEPTH_VALUES=300):
            actual = run()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-4)
        self.assertGreater(actual[1][0].abs().sum().item(), 0.)

    def test_empty_support_preserves_background_and_connects_all_heads(self):
        x = plane_inputs()
        bg = torch.rand(1, 3, 8, 12)
        height = torch.full((1, 8, 12), 2.)
        out = self.model(x, height, torch.full((1, 3, 4, 4, 6), .25), torch.arange(6., 10.),
                         bg, support=torch.zeros_like(height), fine_features=torch.zeros(1, 3, 8, 4, 6))
        torch.testing.assert_close(out['rgb'], bg)
        self.assertEqual(out['voxel_count'].item(), 0)
        for grad in torch.autograd.grad(out['rgb'].sum(), self.model.parameters()):
            self.assertEqual(grad.count_nonzero().item(), 0)


if __name__ == '__main__':
    unittest.main()
