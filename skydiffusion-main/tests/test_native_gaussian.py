"""Check exact projection, sparse footprint ordering and CPU replay with small tiles."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev import guided_voxel_gaussian as renderer
from test_bev_multiview import plane_inputs


class NativeGaussianTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        self.model = renderer.GuidedVoxelGaussian()
        # Nonzero corrections exercise both feature and geometry gradients.
        with torch.no_grad():
            for layer in (self.model.view_score[-1], self.model.gaussian_head[-1]):
                layer.weight.normal_(std=.01)

    def test_tiled_forward_and_replayed_backward(self):
        x = {k: v.expand(2, *v.shape[1:]).clone() for k, v in plane_inputs().items()}
        x['images'].uniform_().requires_grad_()
        height = (2 + .1 * torch.rand(2, 8, 12)).requires_grad_()
        prob = torch.rand(2, 3, 4, 4, 6).softmax(2).requires_grad_()
        args = (x, height, prob, torch.arange(6., 10.), torch.rand(2, 3, 8, 12))
        params = (height, prob, x['images'], *self.model.parameters())
        def gradients(out):
            return torch.autograd.grad(sum(out[k].square().mean() for k in
                                           ('rgb', 'alpha', 'unordered_rgb')), params)

        reference = self.model(*args, return_unordered=True)
        expected = gradients(reference)
        # Like Ascend's CPU bridge, restore foreign weights before backward.
        # A dtype mismatch catches replay accidentally using those weights.
        other = renderer.GuidedVoxelGaussian().double()
        state = dict(self.model.named_parameters()) | dict(self.model.named_buffers())
        with patch.multiple(renderer, _MAX_DEPTH_VALUES=900, _MAX_SPLATS=17):
            out = torch.func.functional_call(other, state, args, {'return_unordered': True}, strict=True)
        for key in reference:
            torch.testing.assert_close(out[key], reference[key])
        for actual, wanted in zip(gradients(out), expected):
            torch.testing.assert_close(actual, wanted, rtol=1e-4, atol=1e-6)

    @torch.no_grad()
    def test_one_pixel_texture_at_tile_edges(self):
        x = plane_inputs((0., 0., 0.), h=9, w=14)
        rows, cols = torch.arange(9)[:, None], torch.arange(14)
        x['images'][:] = (rows + cols) % 2
        with patch.object(renderer, '_MAX_DEPTH_VALUES', 520):
            features, mask = self.model._gather_views(
                x, torch.full((1, 9, 14), 2.), torch.full((1, 3, 4, 4, 7), .25),
                torch.arange(6., 10.))
        self.assertTrue(mask.all())
        torch.testing.assert_close(features[:, :3], x['images'][:, 0], rtol=0, atol=2e-6)


if __name__ == '__main__':
    unittest.main()
