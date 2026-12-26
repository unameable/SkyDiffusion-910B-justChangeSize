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
        self.model = renderer.GuidedVoxelGaussian(refinement_channels=[128, 64])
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
        # Restore foreign weights before backward under functional_call.
        # A dtype mismatch catches replay accidentally using those weights.
        other = renderer.GuidedVoxelGaussian(**self.model.config).double()
        state = dict(self.model.named_parameters()) | dict(self.model.named_buffers())
        with patch.multiple(renderer, _MAX_DEPTH_VALUES=900, _MAX_SPLATS=17):
            out = torch.func.functional_call(other, state, args, {'return_unordered': True}, strict=True)
        for key in reference:
            torch.testing.assert_close(out[key], reference[key])
        for actual, wanted in zip(gradients(out), expected):
            torch.testing.assert_close(actual, wanted, rtol=1e-4, atol=1e-6)

    @torch.no_grad()
    def test_parent_pooling_uses_world_cells_and_one_vote_per_occupied_voxel(self):
        # The first two samples share a fine cell. Diagonal cells share a
        # parent but not a face. The isolated final cell has no neighbours.
        xyz = torch.tensor([[-1.9, -1.9, -1.9], [-1.2, -1.2, -1.2],
                            [-.5, -.5, -.5], [.5, -.5, -.5], [1.5, -.5, -.5],
                            [4.5, 3.5, 1.5]])
        evidence = torch.randn(len(xyz), 16)
        captured = []
        def capture(module, args):
            captured.append(args[0])
        hook = self.model.voxel_refiner.register_forward_pre_hook(capture)
        self.addCleanup(hook.remove)
        self.model._predict(xyz, evidence)
        own, neighbours, parent = captured[0].chunk(3, dim=1)
        self.assertEqual(own.shape, (5, 32))
        torch.testing.assert_close(neighbours[0], torch.zeros_like(own[0]))
        torch.testing.assert_close(neighbours[2], (own[1] + own[3]) / 2)
        torch.testing.assert_close(parent[:2], own[:2].mean(0).expand(2, -1))
        torch.testing.assert_close(parent[2:4], own[2:4].mean(0).expand(2, -1))
        torch.testing.assert_close(parent[4], own[4])
        # A distant new cell changes the bounding box, not the world grid.
        self.model._predict(torch.cat((xyz, xyz[:1] - 7)), torch.cat((evidence, evidence[:1])))
        torch.testing.assert_close(captured[1][1:], captured[0])

    @torch.no_grad()
    def test_zero_residual_reproduces_original_gaussian_head(self):
        original = renderer.GuidedVoxelGaussian()
        state = {k: v for k, v in self.model.state_dict().items()
                 if not k.startswith("voxel_refiner.")}
        original.load_state_dict(state)
        xyz = torch.randn(64, 3)
        features = torch.randn(64, 16)
        expected = original._predict(xyz, features)
        active = self.model._predict(xyz, features)
        self.assertGreater((active[1] - expected[1]).abs().max().item(), 0.)
        self.model.voxel_refiner[-1].weight.zero_()
        for got, want in zip(self.model._predict(xyz, features), expected):
            torch.testing.assert_close(got, want)

    def test_refiner_updates_after_zero_initialized_gaussian_output(self):
        # At initialization the Gaussian prediction layer is deliberately zero.
        # Its first update opens the gradient path to all three new layers.
        model = renderer.GuidedVoxelGaussian(refinement_channels=[128, 64])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.)
        xyz, evidence = torch.randn(40, 3), torch.randn(40, 16)
        initial = [p.detach().clone() for p in model.voxel_refiner.parameters()]
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            params = model._predict(xyz, evidence)[1]
            (params - 1.).square().mean().backward()
            opt.step()
        for old, p in zip(initial, model.voxel_refiner.parameters()):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.)
            self.assertFalse(torch.equal(old, p))

    def test_refiner_preserves_seeded_initialization_of_shared_layers(self):
        torch.manual_seed(14)
        original = renderer.GuidedVoxelGaussian()
        expected = torch.get_rng_state()
        torch.manual_seed(14)
        enhanced = renderer.GuidedVoxelGaussian(refinement_channels=[128, 64])
        self.assertTrue(torch.equal(torch.get_rng_state(), expected))
        for key, value in original.state_dict().items():
            torch.testing.assert_close(value, enhanced.state_dict()[key], rtol=0, atol=0)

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
